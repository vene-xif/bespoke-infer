# Pass 3 Red-Team: CHERRY_ATTN_PF_F16=2 changes

Verdict: GO for running the GPU ABBA / KL / spec-check gate.

Checks:
1. attn_pf.comp FP16==2 QK arm: pre-scale q16=f16vec4(qv*0.015625); score f16vec4 d4 FMA chain fma(q16[e],Ks16[...],d4) then (sum)*64.0; FP16==1 (dot4) and FP32 paths untouched; causal guard kpos>=lo && kpos<=pos unchanged; future/out-of-range keys staged as zeros. All 110 shaders compile+validate.
2. engine.rs: strict parse_attn_pf_f16 (trim, only 1/2); LazyLock; attn_pf_f16_eff_word clamps spec==2 to arm.min(1); unit tests pass. ARM_ATTN_PF_PKFMA=1<<23 outside TIER2_ARMS; replay condition pf_visit(k)&&k.spec!=2&&attn_pf_f16()==2. Visit wiring uses attn_pf_f16_eff(k.spec). 2/2 unit tests pass.
3. gpu.rs: gate accepts trimmed "1" or "2" for CHERRY_ATTN_PF_F16; GEMM2 stays "1". Hard-error retained.
4. selftest.rs: pf_run uses wave32 when supports_w32(); pf_case clamps to arm1; pf_pkfma_case (arm2 vs arm1 + arm2 vs CPU, bias-degeneracy guard, non-finite check) and overflow (kfix=4096) wired at fmt(1,1) and KVarN nf==16. Builds clean.

Findings:
BLOCKER: none.
MAJOR: none.
MINOR:
- pf_case comment "always 1" but eff(0).min(1) yields 0 under env=0 (benign).
- pf_pkfma_case returns raw count into fails vs pf_case bool coercion (cosmetic).
- pf_run wave32 not conditioned on arm!=0 (plan says whenever available).
- kernel-kb index/records still call bit 23 free (historical LOWREG).
- Overflow threshold scaled by |m|/|l|, mainly enforces finiteness (as intended).

Verification: cargo test attn_pf_f16 2 passed; full suite 38 passed; cargo build ok; all shaders pass. No GPU run (service kept running).
