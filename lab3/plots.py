"""Five comparison charts, based exclusively on verified experiment outputs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from audit import obj, rows, R, BASE
import csv

target=BASE.parent/"docs/lab3"
target.mkdir(exist_ok=True)
data=obj(R/"summary.json")
with (R/"skew.csv").open() as f:
    skew=[float(r["TVD"]) for r in csv.DictReader(f) if r["node"]=="0"]
colors={"C":"#224B80","L0":"#BD5119","F":"#008273"}
labels={"C":"Централізована","L0":"Локальна на платі","F":"Федеративна"}
plt.rcParams.update({"font.size":11,"axes.spines.right":False,"axes.spines.top":False,
    "axes.spines.left":False,"axes.edgecolor":"#94A7B7","axes.labelcolor":"#19384A",
    "text.color":"#19384A","xtick.color":"#19384A","ytick.color":"#19384A"})

def begin(ylabel="Точність, %"):
    fig,ax=plt.subplots(figsize=(9.4,4.65),layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#D9E4EA",lw=.85)
    ax.set_ylabel(ylabel)
    return fig,ax

def save(n,fig,ax,xlabel,legend=True):
    ax.set_xlabel(xlabel,labelpad=8)
    if legend:ax.legend(frameon=False,loc="lower center",bbox_to_anchor=(.5,1.01),ncol=3)
    fig.savefig(target/f"{n}.png",dpi=185)
    plt.close(fig)

fig,ax=begin()
for name in colors:
    seq=rows(R/"K3"/name/("rounds.jsonl" if name=="F" else "metrics.jsonl"))
    ax.plot([v.get("epoch",i*3) for i,v in enumerate(seq)],[100*v["acc"] for v in seq],
            color=colors[name],label=labels[name],lw=2.4,marker="o",ms=4)
ax.set(xticks=range(0,31,3),ylim=(0,101))
save(1,fig,ax,"Кількість епох на приклад у K3",True)
fig,ax=begin()
for name in colors:
    ax.plot(range(4),[100*a["final"][name]["acc"] for a in data[:4]],
            marker="o",lw=2.5,color=colors[name],label=labels[name])
ax.set_xticks(range(4),[f"K{i+1}   ({v:.3f})".replace(".",",") for i,v in enumerate(skew)])
ax.set_ylim(40,101)
save(2,fig,ax,"Конфігурація та відстань TVD для вузла 0")
fig,ax=begin()
for j,name in enumerate(colors):
    ax.bar(np.arange(10)+(j-1)*.26,np.array(data[2]["final"][name]["classes"])*100,
           width=.25,color=colors[name],label=labels[name])
ax.set(xticks=range(10),ylim=(0,103))
save(3,fig,ax,"Цифра у спільній тестовій вибірці K3")
fig,ax=begin()
pts=sorted((a["f_bytes"]/1000,100*a["final"]["F"]["acc"],a["k"]) for a in data[3:])
ax.plot([v[0] for v in pts],[v[1] for v in pts],color=colors["F"],lw=2,marker="o",ms=9)
pts.append((data[3]["c_bytes"][0]/1000,100*data[3]["final"]["C"]["acc"],"Ц"))
ax.scatter(*pts[-1][:2],marker="D",s=75,color=colors["C"])
for x,y,k in pts:
    ax.annotate(f"{k}   {y:.2f}%".replace(".",","),(x,y),xytext=(9 if x<200 else -9,-19 if k in ("K6","K4") else 11),
                textcoords="offset points",ha="left" if x<200 else "right",fontweight="bold",
                color=colors["C" if k=="Ц" else "F"])
ax.set_xlim(0,310)
ax.set_ylim(min(y for _,y,_ in pts)-2,101)
ax.set_xticks([0,30,60,90,120,150,180,210,240,270,300])
save(4,fig,ax,"Обмін вузла 0 в обидва боки, кБ (1 кБ = 1 000 Б)",False)
fig,ax=begin("Різниця, відсоткові пункти")
for offset,values,label,color in [(-.19,[a["gain_pp"][0] for a in data[:4]],"Ф − Л (плата)",colors["F"]),
                                  (.19,[a["gap_pp"] for a in data[:4]],"Ц − Ф",colors["C"])]:
    bars=ax.bar(np.arange(4)+offset,values,width=.36,label=label,color=color)
    ax.bar_label(bars,labels=[f"{v:.2f}".replace(".",",") for v in values],padding=4)
ax.set_xticks(range(4),["K1","K2","K3","K4"])
ax.margins(y=.16)
save(5,fig,ax,"Розбиття навчальних даних")
