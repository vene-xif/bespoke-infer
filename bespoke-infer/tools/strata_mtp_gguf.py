#!/usr/bin/env python3
"""strata_mtp_gguf.py — Strata's MTP drafter (Strata-data/mtp: mtp-q2_0.gguf + rt/dense.bin) as an MTP GGUF in unsloth's
layout (blk.48.* + nextn.*), so the engine's BESPOKE_GGUF_MTP loader runs Strata's exact drafter weights.

    strata_mtp_gguf.py UNSLOTH_MTP.gguf STRATA_MTP_DIR OUT.gguf

What Strata runs (tools/mtp_rt.py) is what goes in:
  * the large projections (q / k / v / o, shared expert gate / up / down, fc_embedding | fc_hidden as nextn.eh_proj) as
    the Q8_0 bytes of rt/dense.bin;
  * the 512 routed experts as the file's Q2_0 blocks (gate_up_proj split into gate rows 0..639 / up rows 640..1279);
  * every other tensor (hyper-connections, router, shared-expert gate, norms, indexer) exactly from Strata's BF16 / F32,
    stored F32 (indexer projections BF16, as unsloth's).
token_embd / output are copied from the unsloth file. Each tensor is checked against unsloth's own (exact for the
float tensors after the norm convention, correlation for the quantized ones) so a wrong mapping fails the conversion.
"""
import struct, sys
import numpy as np

H, FF, NE = 2560, 640, 512


class Gguf:
    def __init__(self, path):
        self.path = path
        f = open(path, "rb")
        self.f = f
        assert f.read(4) == b"GGUF"
        self.version, nt, nkv = struct.unpack("<IQQ", f.read(20))
        kv0 = f.tell()
        self.align = 32
        for _ in range(nkv):
            k = self._str()
            (t,) = struct.unpack("<I", f.read(4))
            v = self._val(t)
            if k == "general.alignment":
                self.align = v
        self.kv_raw = (nkv, kv0, f.tell())
        self.t = {}
        self.order = []
        for _ in range(nt):
            name = self._str()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            ty, off = struct.unpack("<IQ", f.read(12))
            self.t[name] = (dims, ty, off)
            self.order.append(name)
        p = f.tell()
        self.data0 = (p + self.align - 1) // self.align * self.align

    def _str(self):
        (n,) = struct.unpack("<Q", self.f.read(8))
        return self.f.read(n).decode()

    def _val(self, t):
        sz = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in sz:
            return struct.unpack("<" + sz[t], self.f.read(struct.calcsize(sz[t])))[0]
        if t == 8:
            return self._str()
        if t == 9:
            at, n = struct.unpack("<IQ", self.f.read(12))
            return [self._val(at) for _ in range(n)]
        raise ValueError(t)

    def nbytes(self, name):
        dims, ty, _ = self.t[name]
        n = int(np.prod(dims))
        per = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 42: (64, 18)}[ty]
        return n // per[0] * per[1]

    def raw(self, name):
        dims, ty, off = self.t[name]
        self.f.seek(self.data0 + off)
        return self.f.read(self.nbytes(name))

    def floats(self, name):
        """Values as float32, shape (rows, ne0) for 2-D / (n,) for 1-D (GGUF dims are ne0 first)."""
        dims, ty, _ = self.t[name]
        b = self.raw(name)
        if ty == 0:
            v = np.frombuffer(b, np.float32).copy()
        elif ty in (1,):
            v = np.frombuffer(b, np.float16).astype(np.float32)
        elif ty == 30:
            v = (np.frombuffer(b, np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif ty == 8:
            v = deq_q8(b)
        elif ty == 42:
            v = deq_q2(b)
        else:
            raise ValueError(f"{name}: type {ty}")
        return v.reshape(tuple(reversed(dims))) if len(dims) > 1 else v


def deq_q8(b):
    a = np.frombuffer(b, np.uint8).reshape(-1, 34)
    d = a[:, :2].copy().view(np.float16).astype(np.float32)
    q = a[:, 2:].view(np.int8).astype(np.float32)
    return (q * d).reshape(-1)


def deq_q2(b):
    a = np.frombuffer(b, np.uint8).reshape(-1, 18)
    d = a[:, :2].copy().view(np.float16).astype(np.float32)
    c = a[:, 2:]
    q = np.stack([(c >> (2 * k)) & 3 for k in range(4)], axis=2).reshape(-1, 64).astype(np.float32) - 1.0
    return (q * d).reshape(-1)


def corr(a, b):
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def main():
    us_path, sdir, out_path = sys.argv[1:4]
    us = Gguf(us_path)
    st = Gguf(f"{sdir}/mtp-q2_0.gguf")
    dense = {}
    db = open(f"{sdir}/rt/dense.bin", "rb").read()
    for line in open(f"{sdir}/rt/dense.txt"):
        name, kind, rows, cols, off, n = line.split()
        dense[name] = (kind, int(rows), int(cols), db[int(off):int(off) + int(n)])

    def q8(short):
        kind, rows, cols, b = dense[short]
        assert kind == "q8_0", short
        return rows, cols, b

    S = "mtp.layers.0."
    out = {}  # unsloth name -> (ty, bytes)

    def check(un, vals, exact=False, min_corr=0.999):
        ref = us.floats(un).reshape(-1)
        v = np.asarray(vals, np.float32).reshape(-1)
        assert ref.size == v.size, (un, ref.size, v.size)
        if exact:
            ok = np.array_equal(ref, v)
            assert ok, f"{un}: not exact (max |d| {np.abs(ref - v).max()})"
        else:
            c = corr(ref, v)
            assert c >= min_corr, f"{un}: correlation {c:.4f} < {min_corr}"
            return c

    # Q8_0 projections (Strata's runtime bytes)
    for un, short in [("blk.48.attn_q.weight", "self_attn.q_proj.weight"), ("blk.48.attn_k.weight", "self_attn.k_proj.weight"),
                      ("blk.48.attn_v.weight", "self_attn.v_proj.weight"), ("blk.48.attn_output.weight", "self_attn.o_proj.weight"),
                      ("blk.48.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                      ("blk.48.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight"),
                      ("blk.48.ffn_down_shexp.weight", "mlp.shared_expert.down_proj.weight")]:
        rows, cols, b = q8(short)
        dims = us.t[un][0]
        assert (dims[0], dims[1]) == (cols, rows), (un, dims, rows, cols)
        c = check(un, deq_q8(b))
        out[un] = (8, b)
        print(f"{un:40s} q8_0   corr {c:.5f}")
    # eh_proj: per row [fc_embedding row | fc_hidden row] (the embedding half first: engine/src/gguf.rs load_mtp)
    re_, ce, be = q8("fc_embedding.weight")
    rh, ch, bh = q8("fc_hidden.weight")
    ae = np.frombuffer(be, np.uint8).reshape(re_, ce // 32 * 34)
    ah = np.frombuffer(bh, np.uint8).reshape(rh, ch // 32 * 34)
    eh = np.concatenate([ae, ah], axis=1).tobytes()
    c = check("blk.48.nextn.eh_proj.weight", deq_q8(eh))
    out["blk.48.nextn.eh_proj.weight"] = (8, eh)
    print(f"{'blk.48.nextn.eh_proj.weight':40s} q8_0   corr {c:.5f}")
    # experts: Q2_0
    gu_dims, gu_ty, _ = st.t[S + "mlp.experts.gate_up_proj"]
    assert gu_ty == 42 and gu_dims == (H, 2 * FF, NE), gu_dims
    gu = np.frombuffer(st.raw(S + "mlp.experts.gate_up_proj"), np.uint8).reshape(NE, 2 * FF, H // 64 * 18)
    dn = st.raw(S + "mlp.experts.down_proj")
    g_b, u_b = gu[:, :FF].tobytes(), gu[:, FF:].tobytes()
    for un, b in [("blk.48.ffn_gate_exps.weight", g_b), ("blk.48.ffn_up_exps.weight", u_b), ("blk.48.ffn_down_exps.weight", dn)]:
        # experts 0..7 against unsloth's Q8_0 (2-bit vs 8-bit: correlation, not identity)
        n8 = us.nbytes(un) // NE * 8
        us.f.seek(us.data0 + us.t[un][2])
        ref = deq_q8(us.f.read(n8))
        mine = deq_q2(b[:len(b) // NE * 8])
        c = corr(ref, mine)
        assert c > 0.85, f"{un}: correlation {c:.3f}"
        out[un] = (42, b)
        print(f"{un:40s} q2_0   corr {c:.5f} (experts 0-7)")
    # float tensors: exact from Strata's values (norms: unsloth stores 1 + w when Strata's w + 1 matches)
    fl = [("blk.48.attn_q_norm.weight", S + "self_attn.q_norm.weight"), ("blk.48.attn_k_norm.weight", S + "self_attn.k_norm.weight"),
          ("blk.48.indexer.q_norm.weight", S + "self_attn.indexer.q_layernorm.weight"),
          ("blk.48.indexer.k_norm.weight", S + "self_attn.indexer.k_layernorm.weight"),
          ("blk.48.hc_attn_norm.weight", S + "attn_hyper_connection.hc_norm.weight"),
          ("blk.48.hc_ffn_norm.weight", S + "mlp_hyper_connection.hc_norm.weight"),
          ("blk.48.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight"), ("blk.48.nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight"),
          ("blk.48.nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight"),
          ("blk.48.ffn_gate_inp.weight", S + "mlp.gate.weight"), ("blk.48.ffn_gate_inp_shexp.weight", S + "mlp.shared_expert_gate.weight"),
          ("blk.48.hc_attn_down.weight", S + "attn_hyper_connection.input_mix_weight_down.weight"),
          ("blk.48.hc_attn_up.weight", S + "attn_hyper_connection.input_mix_weight_up.weight"),
          ("blk.48.hc_attn_inject.weight", S + "attn_hyper_connection.block_inject_weight.weight"),
          ("blk.48.hc_ffn_down.weight", S + "mlp_hyper_connection.input_mix_weight_down.weight"),
          ("blk.48.hc_ffn_up.weight", S + "mlp_hyper_connection.input_mix_weight_up.weight"),
          ("blk.48.hc_ffn_inject.weight", S + "mlp_hyper_connection.block_inject_weight.weight"),
          ("blk.48.nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight"),
          ("blk.48.nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight")]
    for un, sn in fl:
        v = st.floats(sn).reshape(-1)
        ref = us.floats(un).reshape(-1)
        assert ref.size == v.size, (un, ref.size, v.size)
        if us.t[un][1] == 0 and "norm" in un:
            # exact: unsloth's F32 norm is Strata's w or 1 + w
            cand = [v, (v + np.float32(1.0)).astype(np.float32)]
            m = [np.array_equal(ref, x) for x in cand]
            assert any(m), f"{un}: neither w nor 1 + w matches (max |d| {min(np.abs(ref - x).max() for x in cand)})"
            v = cand[m.index(True)]
            note = "exact" + (" (1 + w)" if m.index(True) == 1 else "")
        elif us.t[un][1] == 0:
            assert np.array_equal(ref, v), f"{un}: not exact"
            note = "exact"
        else:
            c = corr(ref, v)
            assert c > 0.999, f"{un}: correlation {c:.4f}"
            note = f"corr {c:.5f}"
        out[un] = (0, v.astype(np.float32).tobytes())
        print(f"{un:40s} f32    {note}")
    # indexer projections: Strata's index_qk_proj [q 512 | k 128] rows, BF16 as unsloth's
    qk = st.floats(S + "self_attn.indexer.index_qk_proj.weight")
    assert qk.shape == (640, H), qk.shape
    raw = np.frombuffer(st.raw(S + "self_attn.indexer.index_qk_proj.weight"), np.uint16).reshape(640, H)
    for un, rows in [("blk.48.indexer.q_proj.weight", raw[:512]), ("blk.48.indexer.k_proj.weight", raw[512:])]:
        assert us.t[un][1] == 30
        mine = (rows.astype(np.uint32) << 16).view(np.float32)
        ref = us.floats(un)
        assert np.array_equal(ref.reshape(-1), mine.reshape(-1)), f"{un}: not exact"
        out[un] = (30, rows.tobytes())
        print(f"{un:40s} bf16   exact")
    for un in ["token_embd.weight", "output.weight"]:
        out[un] = (us.t[un][1], us.raw(un))
    missing = [n for n in us.order if n not in out]
    assert not missing, missing

    # write: unsloth's KV section verbatim, then the tensors in unsloth's order
    nkv, k0, k1 = us.kv_raw
    us.f.seek(k0)
    kv = us.f.read(k1 - k0)
    al = us.align
    infos, off, blobs = b"", 0, []
    for n in us.order:
        ty, b = out[n]
        dims = us.t[n][0]
        nb = n.encode()
        infos += struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(dims)) + struct.pack("<" + "Q" * len(dims), *dims)
        infos += struct.pack("<IQ", ty, off)
        blobs.append((off, b))
        off = (off + len(b) + al - 1) // al * al
    with open(out_path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", us.version, len(us.order), nkv) + kv + infos)
        p = f.tell()
        f.write(b"\0" * ((p + al - 1) // al * al - p))
        d0 = f.tell()
        for o, b in blobs:
            f.write(b"\0" * (d0 + o - f.tell()))
            f.write(b)
    print(f"wrote {out_path}: {len(us.order)} tensors")


if __name__ == "__main__":
    main()
