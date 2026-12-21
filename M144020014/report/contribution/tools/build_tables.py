import csv, math, json
def wilson(k,n,z=1.959964):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return round(100*(c-h),1), round(100*(c+h),1)
def mcnemar(b,c):
    n=b+c
    if n==0: return 1.0
    k=min(b,c); t=sum(math.comb(n,i) for i in range(k+1))/2**n
    return min(1.0,2*t)
# id, stage, question, seed, N, baseline, base_k, candidate, cand_k, both, cand_only, base_only, neither, decision, source
rows=[
("P4","formal","Do zero-overshoot demonstrations (V7.8-C2) beat V5?",20261217,50,"V5 056170",18,"V7.8-C2 056170",17,6,11,12,21,"Keep V5","report/report_draft.md Table 8b; experiment_records/p4/"),
("P4-ref","formal","Reference: V5 vs V3 (different trajectories and budgets)",20261217,50,"V3 058630",8,"V5 056170",18,None,12,2,None,"V5 becomes baseline","report/report_draft.md §4.4"),
("P1-B","development","Is checkpoint 044936 better than the final 056170?",20261219,30,"V5 056170",12,"V5 044936",8,5,3,7,15,"Keep final 056170","report/report_draft.md Table 7b"),
("P5-A","formal","Does the V7.8-C2 carry inside V5 (Hybrid R1) help?",20261221,50,"V5 056170",20,"Hybrid R1 056170",14,7,7,13,23,"Keep V5","experiment_records/p5/A6.md"),
("P5-W","formal","Does reweighting grasp-phase samples fix Hybrid's grasp loss?",20261224,50,"Hybrid R1 056170",14,"Weighted Hybrid 056170",12,5,7,9,29,"Close branch","experiment_records/p5/weighted/RESULTS.md"),
("P5-T","formal","Does training longer (T10, ~10 passes) help?",20261226,50,"V5 056170",24,"T10 112340",26,17,9,7,17,"Keep V5","experiment_records/p5/continuation/RESULTS.md"),
("C5","formal","Do forward-recovery demonstrations (C1) help?",20261223,50,"V5 056170",21,"C1 056170",20,14,6,7,23,"Keep V5","experiment_records/p5/c5/README.md"),
("P6-T15","formal","Exploratory: same 50 demos, ~3x updates (T15)",20261230,50,"V5 056170",25,"T15 168510",34,19,15,6,10,"Exploratory; p>0.05","experiment_records/p6/eval/README.md"),
("P6-main","formal","Primary: 150 demos (V5-150) vs V5",20261230,50,"V5 056170",25,"V5-150 168510",45,23,22,2,3,"Replace V5 with V5-150","experiment_records/p6/eval-v150/README.md"),
("P6-V150-T15","formal","Exploratory: 150 vs 50 demos at equal updates (V5-150 vs T15)",20261230,50,"T15 168510",34,"V5-150 168510",45,29,16,5,0,"Exploratory; supports data quantity","experiment_records/p6/eval-v150/README.md"),
('S42-widepos', 'cross-team supplement', 'V5-150 vs tera0406 widepos', 42, 50, 'widepos', 47, 'V5-150 168510', 39, 38, 1, 9, 2, 'Exploratory matched comparison', 'experiment_records/p6/seed42-tera/README.md'),
('S42-widepos-aug', 'cross-team supplement', 'V5-150 vs tera0406 widepos-aug', 42, 50, 'widepos-aug', 49, 'V5-150 168510', 39, 38, 1, 11, 0, 'Exploratory matched comparison', 'experiment_records/p6/seed42-tera/README.md'),
]
out=[]
for r in rows:
    (i,st,q,seed,n,bn,bk,cn,ck,both,co,bo,nei,dec,src)=r
    d=dict(id=i,stage=st,question=q,eval_seed=seed,n_pairs=n,baseline=bn,baseline_success=bk,
      baseline_wilson95=("%s–%s%%"%wilson(bk,n)) if bk is not None else "",
      candidate=cn,candidate_success=ck if ck is not None else "",
      candidate_wilson95=("%s–%s%%"%wilson(ck,n)) if ck is not None else "",
      both_success=both if both is not None else "",candidate_only=co if co is not None else "",
      baseline_only=bo if bo is not None else "",neither=nei if nei is not None else "",
      diff_pp=round(100*(ck-bk)/n) if ck is not None else "",
      mcnemar_p=(("%.3f"%mcnemar(co,bo)) if mcnemar(co,bo)>=0.001 else ("%.1e"%mcnemar(co,bo))) if co is not None else "",
      decision=dec,source=src)
    if both is not None:
        assert both+co==ck and both+bo==bk and both+co+bo+nei==n, i
    out.append(d)
with open("experiments.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
for d in out: print(d["id"],d["baseline_success"],d["candidate_success"],d["diff_pp"],d["mcnemar_p"],d["baseline_wilson95"],d["candidate_wilson95"])
