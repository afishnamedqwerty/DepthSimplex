"""Plot exact source maps, acquisition fidelity, and blend detection."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    q = json.loads((args.out/"summary.json").read_text())
    fig,(a,b,c) = plt.subplots(1,3,figsize=(13,4.3),layout="constrained")
    groups = ("single","minority","split","triple")
    x = np.arange(len(groups))
    for i,(method,label,color) in enumerate((
        ("one_source","Pooled","#8f9ca7"),("local","Independent","#a4764e"),("partition","Shared source set","#176c6a"),
    )):
        values = [q["maps"]["fixed6"][g][method] for g in groups]
        a.bar(x+(i-1)*.23,[d["map_exact"]/d["windows"] for d in values],width=.22,color=color,label=label)
    a.set(title="Exact reader-to-source maps",ylabel="Fraction of windows",xticks=x,
          xticklabels=("Single","Minority","Split","Triple"),ylim=(0,1.05))
    a.legend(frameon=False,fontsize=8,loc="lower left",bbox_to_anchor=(0,-.37))
    fixed = ("fixed3","fixed4","fixed5","all")
    def accuracy(m):
        r=q["outcomes"][m]["all"]["0.005"]["composition"]
        return r["numerical"]/r["eligible"]
    b.plot([q["means"][m+"/all"] for m in fixed],[accuracy(m) for m in fixed],"-o",
           label="Fixed budgets",color="#889aaa")
    for m,label,color in (("presence","Presence rule","#a4764e"),("effect_point","0.5-point forecast","#176c6a"),
                          ("effect_screen","1-point forecast","#98485d")):
        b.scatter(q["means"][m+"/all"],accuracy(m),s=42,color=color,label=label,zorder=3)
    b.set(title="Causal replay by read budget",xlabel="Mean readers per update",ylabel="Fraction of eligible paths",
          xlim=(2.9,6.15),ylim=(0,1.05))
    b.legend(frameon=False,fontsize=8,loc="lower left",bbox_to_anchor=(0,-.43))
    x = np.arange(2)
    for i,(table,label,color) in enumerate(((q["blend"],"In-sample cutoff","#889aaa"),
            (q["crossfit_blend"]["blend"],"Leave-one-prefix-out cutoff","#176c6a"))):
        c.bar(x+(i-.5)*.28,[table[k]["flagged"]/table[k]["sites"] for k in ("pure","blend")],width=.26,
              color=color,label=label)
    c.set(title="Within-reader mixtures flagged",ylabel="Fraction of readers",xticks=x,
          xticklabels=("Pure values","Blended values"),ylim=(0,1.05))
    c.legend(frameon=False,fontsize=8,loc="lower left",bbox_to_anchor=(0,-.36))
    for ax in (a,b,c):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.17)
        ax.set_axisbelow(True)
    fig.savefig(args.out.parent/"findings.png",dpi=210,bbox_inches="tight",pad_inches=.12)


if __name__=="__main__":
    main()
