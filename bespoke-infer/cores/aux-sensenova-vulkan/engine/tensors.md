# Tensor inventory: /mnt/off/bespoke/models/sensenova/SenseNova-Loop-9B-8GB-v3.gguf

- **File:** `/mnt/off/bespoke/models/sensenova/SenseNova-Loop-9B-8GB-v3.gguf`
- **File size:** 6194171072 bytes (5.77 GiB)
- **Tensors:** 538
- **Architecture:** `sensenova_loop`
- **Tokenizer model:** `gpt2`
- **Chat template length:** 7756 chars (template text omitted)

## Metadata

| Key | Value |
|---|---|
| `general.architecture` | "sensenova_loop" |
| `sensenova_loop.attention.head_count` | U64(16) |
| `sensenova_loop.attention.head_count_kv` | U64(4) |
| `sensenova_loop.attention.key_length` | U64(256) |
| `sensenova_loop.attention.layer_norm_rms_epsilon` | F64(9.999999974752427e-7) |
| `sensenova_loop.attention.recurrent_layers` | array[57]: Bool(true), Bool(true), Bool(true), Bool(false), Bool(true), Bool(true), Bool(true), Bool(false), … |
| `sensenova_loop.attention.value_length` | U64(256) |
| `sensenova_loop.block_count` | U64(57) |
| `sensenova_loop.context_length` | U64(524288) |
| `sensenova_loop.embedding_length` | U64(4096) |
| `sensenova_loop.feed_forward_length` | U64(12288) |
| `sensenova_loop.full_attention_interval` | U64(4) |
| `sensenova_loop.mhc.layer_kinds` | array[57]: I64(0), I64(0), I64(0), I64(0), I64(1), I64(4), I64(4), I64(4), … |
| `sensenova_loop.mhc.streams` | U64(2) |
| `sensenova_loop.nextn_predict_layers` | U64(1) |
| `sensenova_loop.rope.dimension_count` | U64(64) |
| `sensenova_loop.rope.dimension_sections` | array[4]: I64(11), I64(11), I64(10), I64(0) |
| `sensenova_loop.rope.freq_base` | F64(10000000.0) |
| `sensenova_loop.rope.scaling.factor` | F64(2.0) |
| `sensenova_loop.rope.scaling.original_context_length` | U64(262144) |
| `sensenova_loop.rope.scaling.type` | "yarn" |
| `sensenova_loop.ssm.conv_kernel` | U64(4) |
| `sensenova_loop.ssm.group_count` | U64(16) |
| `sensenova_loop.ssm.inner_size` | U64(4096) |
| `sensenova_loop.ssm.state_size` | U64(128) |
| `sensenova_loop.ssm.time_step_rank` | U64(32) |

## Totals per ggml type

| Type | Count | Bytes | GiB |
|---|---:|---:|---:|
| F32 | 280 | 16913920 | 0.016 |
| IQ4_XS | 32 | 855638016 | 0.797 |
| Q4_K | 68 | 1954676736 | 1.820 |
| Q5_K | 78 | 1764753408 | 1.644 |
| Q6_K | 4 | 165150720 | 0.154 |
| Q8_0 | 76 | 1426063360 | 1.328 |
| **total** | **538** | **6183196160** | **5.759** |

## Tensors by block

### Non-block tensors

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `output.weight` | 4096×248320 | Q4_K | 572129280 |
| `output_norm.weight` | 4096 | F32 | 16384 |
| `token_embd.weight` | 4096×248320 | Q8_0 | 1080688640 |

### blk.0

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.0.attn_gate.weight` | 4096×4096 | Q8_0 | 17825792 |
| `blk.0.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.0.attn_qkv.weight` | 4096×8192 | Q8_0 | 35651584 |
| `blk.0.ffn_down.weight` | 12288×4096 | Q6_K | 41287680 |
| `blk.0.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.0.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.0.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.0.ssm_a` | 32 | F32 | 128 |
| `blk.0.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.0.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.0.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.0.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.0.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.0.ssm_out.weight` | 4096×4096 | Q8_0 | 17825792 |

### blk.1

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.1.attn_gate.weight` | 4096×4096 | Q8_0 | 17825792 |
| `blk.1.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.1.attn_qkv.weight` | 4096×8192 | Q8_0 | 35651584 |
| `blk.1.ffn_down.weight` | 12288×4096 | Q6_K | 41287680 |
| `blk.1.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.1.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.1.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.1.ssm_a` | 32 | F32 | 128 |
| `blk.1.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.1.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.1.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.1.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.1.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.1.ssm_out.weight` | 4096×4096 | Q8_0 | 17825792 |

### blk.2

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.2.attn_gate.weight` | 4096×4096 | Q8_0 | 17825792 |
| `blk.2.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.2.attn_qkv.weight` | 4096×8192 | Q8_0 | 35651584 |
| `blk.2.ffn_down.weight` | 12288×4096 | Q6_K | 41287680 |
| `blk.2.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.2.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.2.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.2.ssm_a` | 32 | F32 | 128 |
| `blk.2.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.2.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.2.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.2.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.2.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.2.ssm_out.weight` | 4096×4096 | Q8_0 | 17825792 |

### blk.3

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.3.attn_k.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.3.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.3.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.3.attn_output.weight` | 4096×4096 | Q8_0 | 17825792 |
| `blk.3.attn_q.weight` | 4096×8192 | Q8_0 | 35651584 |
| `blk.3.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.3.attn_v.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.3.ffn_down.weight` | 12288×4096 | Q6_K | 41287680 |
| `blk.3.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.3.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.3.post_attention_norm.weight` | 4096 | F32 | 16384 |

### blk.4

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.4.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.4.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.4.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.4.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.4.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.4.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.4.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.4.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.4.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.4.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.4.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.4.ssm_a` | 32 | F32 | 128 |
| `blk.4.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.4.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.4.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.4.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.4.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.4.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.5

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.5.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.5.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.5.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.5.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.5.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.5.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.5.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.5.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.5.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.5.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.5.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.5.ssm_a` | 32 | F32 | 128 |
| `blk.5.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.5.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.5.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.5.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.5.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.5.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.6

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.6.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.6.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.6.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.6.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.6.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.6.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.6.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.6.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.6.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.6.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.6.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.6.ssm_a` | 32 | F32 | 128 |
| `blk.6.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.6.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.6.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.6.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.6.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.6.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.7

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.7.attn_k.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.7.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.7.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.7.attn_output.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.7.attn_q.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.7.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.7.attn_v.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.7.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.7.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.7.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.7.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.7.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.7.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.7.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.7.post_attention_norm.weight` | 4096 | F32 | 16384 |

### blk.8

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.8.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.8.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.8.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.8.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.8.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.8.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.8.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.8.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.8.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.8.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.8.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.8.ssm_a` | 32 | F32 | 128 |
| `blk.8.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.8.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.8.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.8.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.8.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.8.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.9

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.9.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.9.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.9.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.9.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.9.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.9.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.9.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.9.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.9.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.9.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.9.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.9.ssm_a` | 32 | F32 | 128 |
| `blk.9.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.9.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.9.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.9.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.9.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.9.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.10

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.10.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.10.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.10.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.10.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.10.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.10.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.10.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.10.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.10.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.10.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.10.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.10.ssm_a` | 32 | F32 | 128 |
| `blk.10.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.10.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.10.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.10.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.10.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.10.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.11

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.11.attn_k.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.11.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.11.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.11.attn_output.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.11.attn_q.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.11.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.11.attn_v.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.11.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.11.ffn_gate.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.11.ffn_up.weight` | 4096×12288 | Q5_K | 34603008 |
| `blk.11.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.11.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.11.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.11.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.11.post_attention_norm.weight` | 4096 | F32 | 16384 |

### blk.12

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.12.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.12.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.12.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.12.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.12.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.12.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.12.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.12.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.12.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.12.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.12.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.12.ssm_a` | 32 | F32 | 128 |
| `blk.12.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.12.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.12.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.12.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.12.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.12.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.13

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.13.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.13.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.13.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.13.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.13.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.13.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.13.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.13.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.13.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.13.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.13.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.13.ssm_a` | 32 | F32 | 128 |
| `blk.13.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.13.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.13.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.13.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.13.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.13.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.14

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.14.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.14.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.14.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.14.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.14.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.14.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.14.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.14.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.14.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.14.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.14.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.14.ssm_a` | 32 | F32 | 128 |
| `blk.14.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.14.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.14.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.14.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.14.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.14.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.15

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.15.attn_k.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.15.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.15.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.15.attn_output.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.15.attn_q.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.15.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.15.attn_v.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.15.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.15.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.15.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.15.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.15.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.15.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.15.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.15.post_attention_norm.weight` | 4096 | F32 | 16384 |

### blk.16

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.16.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.16.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.16.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.16.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.16.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.16.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.16.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.16.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.16.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.16.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.16.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.16.ssm_a` | 32 | F32 | 128 |
| `blk.16.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.16.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.16.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.16.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.16.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.16.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.17

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.17.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.17.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.17.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.17.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.17.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.17.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.17.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.17.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.17.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.17.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.17.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.17.ssm_a` | 32 | F32 | 128 |
| `blk.17.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.17.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.17.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.17.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.17.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.17.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.18

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.18.attn_gate.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.18.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.18.attn_qkv.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.18.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.18.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.18.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.18.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.18.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.18.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.18.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.18.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.18.ssm_a` | 32 | F32 | 128 |
| `blk.18.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.18.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.18.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.18.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.18.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.18.ssm_out.weight` | 4096×4096 | Q5_K | 11534336 |

### blk.19

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.19.attn_k.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.19.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.19.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.19.attn_output.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.19.attn_q.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.19.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.19.attn_v.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.19.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.19.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.19.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.19.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.19.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.19.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.19.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.19.post_attention_norm.weight` | 4096 | F32 | 16384 |

### blk.20

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.20.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.20.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.20.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.20.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.20.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.20.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.20.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.20.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.20.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.20.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.20.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.20.ssm_a` | 32 | F32 | 128 |
| `blk.20.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.20.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.20.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.20.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.20.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.20.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.21

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.21.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.21.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.21.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.21.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.21.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.21.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.21.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.21.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.21.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.21.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.21.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.21.ssm_a` | 32 | F32 | 128 |
| `blk.21.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.21.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.21.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.21.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.21.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.21.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.22

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.22.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.22.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.22.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.22.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.22.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.22.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.22.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.22.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.22.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.22.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.22.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.22.ssm_a` | 32 | F32 | 128 |
| `blk.22.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.22.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.22.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.22.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.22.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.22.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.23

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.23.attn_k.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.23.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.23.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.23.attn_output.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.23.attn_q.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.23.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.23.attn_v.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.23.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.23.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.23.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.23.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.23.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.23.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.23.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.23.post_attention_norm.weight` | 4096 | F32 | 16384 |

### blk.24

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.24.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.24.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.24.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.24.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.24.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.24.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.24.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.24.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.24.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.24.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.24.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.24.ssm_a` | 32 | F32 | 128 |
| `blk.24.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.24.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.24.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.24.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.24.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.24.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.25

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.25.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.25.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.25.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.25.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.25.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.25.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.25.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.25.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.25.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.25.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.25.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.25.ssm_a` | 32 | F32 | 128 |
| `blk.25.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.25.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.25.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.25.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.25.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.25.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.26

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.26.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.26.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.26.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.26.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.26.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.26.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.26.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.26.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.26.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.26.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.26.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.26.ssm_a` | 32 | F32 | 128 |
| `blk.26.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.26.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.26.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.26.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.26.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.26.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.27

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.27.attn_k.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.27.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.27.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.27.attn_output.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.27.attn_q.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.27.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.27.attn_v.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.27.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.27.ffn_gate.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.27.ffn_up.weight` | 4096×12288 | IQ4_XS | 26738688 |
| `blk.27.mhc_attn.bias` | 8 | F32 | 32 |
| `blk.27.mhc_attn.weight` | 8192×8 | F32 | 262144 |
| `blk.27.mhc_ffn.bias` | 8 | F32 | 32 |
| `blk.27.mhc_ffn.weight` | 8192×8 | F32 | 262144 |
| `blk.27.post_attention_norm.weight` | 4096 | F32 | 16384 |

### blk.52

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.52.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.52.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.52.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.52.ffn_down.weight` | 12288×4096 | Q5_K | 34603008 |
| `blk.52.ffn_gate.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.52.ffn_up.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.52.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.52.ssm_a` | 32 | F32 | 128 |
| `blk.52.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.52.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.52.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.52.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.52.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.52.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.53

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.53.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.53.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.53.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.53.ffn_down.weight` | 12288×4096 | Q5_K | 34603008 |
| `blk.53.ffn_gate.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.53.ffn_up.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.53.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.53.ssm_a` | 32 | F32 | 128 |
| `blk.53.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.53.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.53.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.53.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.53.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.53.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.54

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.54.attn_gate.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.54.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.54.attn_qkv.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.54.ffn_down.weight` | 12288×4096 | Q5_K | 34603008 |
| `blk.54.ffn_gate.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.54.ffn_up.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.54.post_attention_norm.weight` | 4096 | F32 | 16384 |
| `blk.54.ssm_a` | 32 | F32 | 128 |
| `blk.54.ssm_alpha.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.54.ssm_beta.weight` | 4096×32 | Q8_0 | 139264 |
| `blk.54.ssm_conv1d.weight` | 4×8192 | F32 | 131072 |
| `blk.54.ssm_dt.bias` | 32 | F32 | 128 |
| `blk.54.ssm_norm.weight` | 128 | F32 | 512 |
| `blk.54.ssm_out.weight` | 4096×4096 | Q4_K | 9437184 |

### blk.55

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.55.attn_k.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.55.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.55.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.55.attn_output.weight` | 4096×4096 | Q5_K | 11534336 |
| `blk.55.attn_q.weight` | 4096×8192 | Q5_K | 23068672 |
| `blk.55.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.55.attn_v.weight` | 4096×1024 | Q8_0 | 4456448 |
| `blk.55.ffn_down.weight` | 12288×4096 | Q5_K | 34603008 |
| `blk.55.ffn_gate.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.55.ffn_up.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.55.post_attention_norm.weight` | 4096 | F32 | 16384 |

### blk.56

| Name | Shape | Type | Bytes |
|---|---|---|---:|
| `blk.56.attn_k.weight` | 4096×1024 | Q4_K | 2359296 |
| `blk.56.attn_k_norm.weight` | 256 | F32 | 1024 |
| `blk.56.attn_norm.weight` | 4096 | F32 | 16384 |
| `blk.56.attn_output.weight` | 4096×4096 | Q4_K | 9437184 |
| `blk.56.attn_q.weight` | 4096×8192 | Q4_K | 18874368 |
| `blk.56.attn_q_norm.weight` | 256 | F32 | 1024 |
| `blk.56.attn_v.weight` | 4096×1024 | Q4_K | 2359296 |
| `blk.56.ffn_down.weight` | 12288×4096 | Q4_K | 28311552 |
| `blk.56.ffn_gate.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.56.ffn_up.weight` | 4096×12288 | Q4_K | 28311552 |
| `blk.56.nextn.eh_proj.weight` | 8192×4096 | Q4_K | 18874368 |
| `blk.56.nextn.enorm.weight` | 4096 | F32 | 16384 |
| `blk.56.nextn.hnorm.weight` | 4096 | F32 | 16384 |
| `blk.56.nextn.shared_head_norm.weight` | 4096 | F32 | 16384 |
| `blk.56.post_attention_norm.weight` | 4096 | F32 | 16384 |

## Answers

### Q1 — Are looped layers stored once or twice?

- Blocks stored in file: 33 (blk.0-27, blk.52-56)
- Logical blocks from `sensenova_loop.block_count`: 57 (blk.0-56)
- Blocks beyond blk.31 present in the file: 5 (blk.52-56)
- Logical blocks absent from the file: 24 (blk.28-51)
- Expected loop revisit (P0 plan): blk.28-51 is the second visit of blk.4-27; no tensor data for it exists in the GGUF.
- A second stored copy of the revisit blocks would have cost 3150769152 bytes (2.934 GiB); it is not in the file.
- Offset check on stored blocks: no block's tensors share data offsets with an earlier block.
- Blocks with identical earlier data: 0 (none)
- Blocks beyond blk.31 without an identical earlier block: blk.52-56
- **Bytes stored twice (loading each loop tensor once saves this): 0 (0.000 GiB)**
- **Conclusion: looped layers are stored once** — second visits are runtime reuses of the same weights, not duplicate file data.

| Block | Tensors | Identical tensors vs best earlier block | Alias | Bytes |
|---|---:|---|---|---:|
| blk.52 | 14 | 0/14 vs blk.27 | — | 129417984 |
| blk.53 | 14 | 0/14 vs blk.52 | — | 129417984 |
| blk.54 | 14 | 0/14 vs blk.53 | — | 129417984 |
| blk.55 | 11 | 0/11 vs blk.54 | — | 134776832 |
| blk.56 | 15 | 0/15 vs blk.55 | — | 136923136 |

### Q2 — Bytes to put on the GPU

- Total tensor bytes 6183196160 − token_embd.weight 1080688640 (`token_embd.weight`) − duplicate bytes 0 = **5102507520 bytes (4.752 GiB)**

### Q3 — Quant types present

- `F32`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`
- Expected set: `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `F32`
- **No unexpected types.**

### Byte accounting check

sum of tensor bytes (6183196160) − overlap/alias adjustment (0) = distinct tensor bytes (6183196160); header/alignment (10974912) + distinct (6183196160) + inter-tensor padding (0) + tail padding (0) = 6194171072; file size = 6194171072 → **OK**
