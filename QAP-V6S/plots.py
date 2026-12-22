"""Publication figures generated only from the exported numeric tables."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

NAVY,TEAL,RUST,GOLD = "#224e78","#007d73","#ba482a","#a06a00"
SERIES = (("v6","clean",2,NAVY,"o"),("v6","clean",3,TEAL,"s"),
          ("shift","reg05",2,RUST,"^"),("shift","reg05",3,GOLD,"D"))

def grid(titles,tag):
    fig,axes = plt.subplots(2,2,figsize=(8.0,5.9))
    fig.subplots_adjust(left=.115,right=.98,top=.88,bottom=.12,wspace=.38,hspace=.59)
    for i,(ax,title) in enumerate(zip(axes.flat,titles)):
        ax.set_title(" "+chr(65+i)+"    "+title,weight="bold",loc="left",pad=10)
        ax.grid(axis="y",lw=.55,color="#dce2e5")
        ax.set_axisbelow(True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(length=3,pad=4)
    if tag in ("smoke","pilot"):
        fig.text(.54,.005,tag.upper()+"   /   pipeline check only",ha="center",
                 va="top",color="#687888",size=8)
    return fig,axes.ravel()

def save(fig,folder,stem):
    paths = []
    for suffix in ("pdf","svg","png"):
        path = folder/f"{stem}.{suffix}"
        fig.savefig(path,dpi=600,bbox_inches="tight",pad_inches=.1,facecolor="white")
        paths.append(path)
    plt.close(fig)
    return paths

def figures(out,tables,cfg):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.titlesize":9.5,
                         "axes.spines.right":False,"axes.spines.top":False,
                         "axes.edgecolor":"#697986","text.color":"#172f47",
                         "pdf.fonttype":42,"svg.fonttype":"none","legend.frameon":False})
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    T = cfg["T"]
    pop = tables["population"]
    fig,axes = grid(["Fee 4, per-round upper bound","Fee 4, total upper bound",
                    "Variable fees, blind optimum","Variable fees, budget policy"],cfg["preset"])
    for ax,price,col,ylabel in zip(axes,("equal","equal","variable","variable"),
            ("cap_pp","cap_correct_per_episode","blind_pp","witness_minus_ceiling_pp"),
            ("Gain (pp)","Extra correct per episode","Gain (pp)","Policy minus classical ceiling (pp)")):
        for d,n,b,color,m in SERIES:
            a = pop[(pop.dist==d)&(pop.noise==n)&(pop.price==price)&(pop.beta==b)].sort_values("T")
            name = "V6, 0%" if d=="v6" else "Shift, 5%"
            ax.plot(np.arange(len(a)),a[col],color=color,marker=m,ms=4,lw=1.5,
                    ls="-" if b==3 else "--",label=name+f", β={b}")
        ax.set_xticks(np.arange(len(a)),a["T"])
        ax.set_xlabel("Horizon (rounds)")
        ax.set_ylabel(ylabel)
        if col.startswith("witness"):
            ax.axhline(0,lw=.9,color="#65778a")
        else:
            ax.set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=4,
               bbox_to_anchor=(.54,.993),columnspacing=1.8)
    paths = save(fig,folder,"horizon")
    fig,axes = grid(["Bayes vs classical, fee 4","Bayes vs classical, variable fees",
                    "Calibration effect, variable fees","Price control, V6 preview"],cfg["preset"])
    primary = tables["primary"]
    for ax,f in zip(axes[:2],("equal","variable")):
        ax.axhline(0,lw=.8,color="#65778a")
        for j,(d,n,b,color,m) in enumerate(SERIES):
            a = primary[(primary.dist==d)&(primary.price==f)&(primary.beta==b)].iloc[0]
            if "ci_low" in a:
                ax.vlines(j,a.ci_low,a.ci_high,lw=2,color=color)
                ax.plot([j,j],[a.ci_low,a.ci_high],"_",color=color,ms=8)
            ax.plot(j,a.delta_pp,marker=m,ms=5,color=color)
        ax.set_xticks(range(4),["V6, 0%\nβ=2","V6, 0%\nβ=3","Shift, 5%\nβ=2","Shift, 5%\nβ=3"])
        ax.set_xlim(-.5,3.5)
        ax.set_ylabel("Gain (pp)")
    ax = axes[2]
    ex = tables["exploratory"]
    for j,(d,n,b,color,m) in enumerate(SERIES):
        a = ex[(ex.dist==d)&(ex.price=="variable")&(ex.beta==b)&
               (ex.lhs=="bayes")&(ex.rhs=="ignore_noise")].set_index("noise").loc[["clean","reg05","reg10"]]
        x = np.arange(3)+.05*(j-1.5)
        ax.plot(x,a.delta_pp,color=color,marker=m,ms=4,ls="-" if b==3 else "--",
                label=("V6" if d=="v6" else "Shift")+f", β={b}")
        if "ci_low" in a:
            ax.vlines(x,a.ci_low,a.ci_high,color=color,lw=1)
    ax.axhline(0,lw=.8,color="#65778a")
    ax.set_xticks(range(3),["0%","5%","10%"])
    ax.set_xlabel("Dephasing per query")
    ax.set_ylabel("Calibrated minus unaware (pp)")
    fig.legend(*ax.get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.54,.993),
               ncol=4,columnspacing=2.5)
    ax = axes[3]
    a = pop[(pop["T"]==T)&(pop.dist=="v6")&(pop.noise=="clean")&(pop.beta==3)]
    a = a.set_index("price").loc[["variable","same_mean","equal","no2"]]
    x = np.arange(len(a))
    ax.bar(x-.175,a.blind_pp,width=.35,color=TEAL,label="Blind")
    ax.bar(x+.175,a.cap_pp,width=.35,color="#aac6dc",label="Revealed")
    ax.set_xticks(x,["2/4/6","3/4/6","4","4/6"])
    ax.set_xlabel(f"Q2 price menu (T={T}, β=3)")
    ax.set_ylabel("Gain (pp)")
    ax.legend(loc="upper right",fontsize=8)
    paths.extend(save(fig,folder,"contrasts"))
    return paths
