import sqlite3,collections,json,re,sys
# catprof.py DIR POINTFILE: per-round decode kernel time by function category (kernel names of both engines)
d,pf,pt=sys.argv[1],sys.argv[2],(sys.argv[3] if len(sys.argv)>3 else "dec8k")
x=json.load(open(d+"/"+pf))[pt]; ms=x["predicted_ms"]; rounds=x["predicted_n"]-x.get("draft_n_accepted",0)
c=sqlite3.connect(d+"/"+pt+".sqlite"); names=dict(c.execute("SELECT id,value FROM StringIds"))
k=c.execute("SELECT start,end,shortName FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall()
t1=max(r[1] for r in k); t0=t1-ms*1e6
cats=[("hc",r"hc_|gr_"),("staging",r"stage|fetch_blobs|copy_rows_from_mapped|moe_stage"),("cpu_wait",r"cpu_gather|wait_flag|cpu_post|doorbell"),
 ("experts",r"gq_moe|native_gu_swiglu|native_down|gu_grouped|down_grouped|moe_dn|guq|native_mmvq_il|gq_quant|quantize_q8|swiglu"),
 ("route",r"route|uplan|plan|topk2|group_resident"),("attn",r"attn|qsa|kv_|block_topk|block_scores|rope"),
 ("gdn",r"gdn|conv"),("dense",r"gemv|mmvq|mmvf|gemm|batch_gemv|rot_"),("draft/head",r"topk32|gemv_q4|argmax|q4_rows")]
agg=collections.Counter(); other=collections.Counter()
for a,b,n in k:
  if a<t0: continue
  nm=names[n]; t=(b-a)/1e6/rounds
  for cn,rx in cats:
    if re.search(rx,nm): agg[cn]+=t; break
  else: agg["other"]+=t; other[nm]+=t
print("%s: %d rounds, %.1f ms/round"%(d.split("/")[-1],rounds,ms/rounds))
for cn,_ in cats+[("other","")]: print("  %-10s %6.2f"%(cn,agg[cn]))
print("  total      %6.2f"%sum(agg.values())); print("  other top:",[(n[:24],round(v,2)) for n,v in other.most_common(6)])
