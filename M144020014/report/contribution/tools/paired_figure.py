import csv, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
def wilson(k,n,z=1.959964):
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return 100*(c-h),100*(c+h)
rows=[r for r in csv.DictReader(open("experiments.csv")) if r["id"]!="P4-ref" and r["stage"]!="cross-team supplement"]
B,C,TXT,SEC="#257de0","#f47230","#191919","#666666"
fig,ax=plt.subplots(figsize=(9,4.8),dpi=200)
labels=[]
for i,r in enumerate(rows):
    y=len(rows)-1-i; n=int(r["n_pairs"])
    labels.append(f'{r["id"]}  (seed {r["eval_seed"]}, N={n})\n{r["candidate"]} vs {r["baseline"]}')
    for key,col,dy in (("baseline",B,0.13),("candidate",C,-0.13)):
        k=r[key+"_success"]
        if k=="": continue
        k=int(k); lo,hi=wilson(k,n); p=100*k/n
        ax.plot([lo,hi],[y+dy,y+dy],color=col,lw=2,solid_capstyle="round")
        ax.plot(p,y+dy,"o",ms=8,color=col,mec="white",mew=2,zorder=3)
    if r["mcnemar_p"]:
        ax.text(101,y,f'{int(r["diff_pp"]):+d} pp, p={r["mcnemar_p"]}',va="center",fontsize=8.5,color=TXT)
    else:
        ax.text(101,y-0.13,"pending",va="center",fontsize=8.5,color=SEC,style="italic")
ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels[::-1],fontsize=7.5,color=TXT)
ax.set_xlim(0,100); ax.set_xlabel("Official success rate (%), dot = estimate, bar = Wilson 95% CI",fontsize=8.5,color=SEC)
ax.axvline(50,color="#dddddd",lw=1,zorder=0)
ax.grid(axis="x",color="#eeeeee",lw=0.8); ax.set_axisbelow(True)
for s in ("top","right","left"): ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(axis="x",colors=SEC,labelsize=8); ax.tick_params(axis="y",length=0)
ax.plot([],[],"o",color=B,label="baseline"); ax.plot([],[],"o",color=C,label="candidate")
ax.legend(loc="lower center",bbox_to_anchor=(0.5,1.0),ncol=2,frameon=False,fontsize=8.5)
ax.set_title("Paired evaluations of ACT policies (same scenes per pair; two-sided exact McNemar)",fontsize=10,color=TXT,pad=22)
fig.subplots_adjust(left=0.36,right=0.84,top=0.86,bottom=0.12)
fig.savefig("figures/paired_evaluations.png"); print("ok")
