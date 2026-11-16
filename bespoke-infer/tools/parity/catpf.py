import sqlite3,collections,json,re,sys
# catpf.py SQLITE POINTS.json POINT: prefill kernel time by function category (both engines), plus idle
db,pj,pt=sys.argv[1],sys.argv[2],sys.argv[3]
ms=json.load(open(pj))[pt]["prompt_ms"]
c=sqlite3.connect(db); names=dict(c.execute("SELECT id,value FROM StringIds"))
k=c.execute("SELECT start,end,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
t1=max(r[1] for r in k); t0=t1-ms*1e6
cats=[("attn",r"attn|qsa|block_topk|block_scores|kv_|rope|gate_attn|rms_rope"),("hc",r"hc_|gr_|dense_gemm3|dense_reduce|upmix"),
 ("gdn",r"gdn|conv"),("experts",r"moe_gemm|mul_mat_q|quantize_mmq|swiglu|copy16_group|combine|gg_perm|moe_add|gemmh"),
 ("dense",r"hgemm|Kernel2|s16816gemm|s1688gemm|gemm|f32_to_f16|deq_f16|exl3"),("route",r"route|topk"),("norm/other",r".")]
agg=collections.Counter(); ex=collections.defaultdict(collections.Counter)
for a,b,n in k:
  if a<t0: continue
  nm=names[n]
  for cn,rx in cats:
    if re.search(rx,nm): agg[cn]+=(b-a)/1e6; ex[cn][nm]+=(b-a)/1e6; break
tot=sum(agg.values())
print("window %.0f ms, kernels %.0f, idle %.0f"%(ms,tot,ms-tot))
for cn,_ in cats: print("  %-10s %7.0f  %s"%(cn,agg[cn],[(n[:18],round(v)) for n,v in ex[cn].most_common(3)]))
