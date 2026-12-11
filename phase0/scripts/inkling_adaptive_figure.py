"""Plot replay fidelity, early-stop risk, and source decisions."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    data = json.loads((args.out/"summary.json").read_text())
    sensors = data["sensor_windows"]
    replay = data["counterfactuals"]
    fixed = ("fixed3", "fixed4", "fixed5", "all")
    adaptive = ("adaptive_05", "adaptive_15")
    names = ("5% policy", "15% policy")
    hues = ("#176c6a", "#a96b38")
    fig,(a,b,c) = plt.subplots(1,3,figsize=(12.2,4.3),layout="constrained")
    def reads(key):
        z = sensors[key]["replay_windows"]
        return z["reads"]/z["windows"]
    def fidelity(key):
        z = replay[key]["all"]["0.005"]["completion"]
        return z["numerical"]/z["eligible"]
    a.plot([reads(x) for x in fixed],[fidelity(x) for x in fixed],"-o",color="#657685",label="Fixed budget")
    a.plot([3,6],[fidelity("fixed3"),fidelity("all")],"--",color="#8996a1",label="Random mix of 3 and 6")
    for key,name,h in zip(adaptive,names,hues,strict=True):
        a.scatter(reads(key),fidelity(key),color=h,s=52,label=name,zorder=3)
    a.set(title="Counterfactual replay", xlabel="Reads per replay window",ylabel="Fraction of qualified paths passed",
          xlim=(2.9,6.12),ylim=(0,1.07))
    a.legend(frameon=False,loc="lower right",fontsize=8)
    x = np.arange(len(adaptive))
    observed = [sensors[k]["all"]["early_omission"]/sensors[k]["all"]["early"] for k in adaptive]
    predicted = [data["mean_predicted_early_risk"][f"{k}/all"] for k in adaptive]
    coherent = [sensors[k]["coherent"]["early_omission"]/sensors[k]["coherent"]["early"] for k in adaptive]
    b.bar(x-.22,predicted,width=.20,color="#889aaa",label="Training estimate")
    b.bar(x,observed,width=.20,color="#176c6a",label="All test windows")
    b.bar(x+.22,coherent,width=.20,color="#a96b38",label="Edited test windows")
    b.set(title="Risk when stopping early",ylabel="Fraction of early stops",xticks=x,xticklabels=names,
          ylim=(0,max(.20,max(coherent)*1.25)))
    b.legend(frameon=False,fontsize=8)
    groups = ("coherent","striped","minority","blend")
    true = sensors["all"]
    x = np.arange(len(groups))
    c.bar(x-.22,[true[g]["coherence_accept"]/true[g]["windows"] for g in groups],width=.20,
          color="#889aaa",label="Coherence only")
    c.bar(x,[true[g]["joint_accept"]/true[g]["windows"] for g in groups],width=.20,
          color=hues[0],label="Both gates")
    c.bar(x+.22,[true[g]["unanimous_accept"]/true[g]["windows"] for g in groups],width=.20,
          color="#b07a42",label="Both and unanimous")
    c.set(title="Accept one coherent history",ylabel="Fraction of windows accepted",xticks=x,
          xticklabels=("Coherent","Striped","Minority","Blend"),ylim=(0,1))
    c.legend(frameon=False,fontsize=8)
    for ax in (a,b,c):
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.16)
        ax.set_axisbelow(True)
    fig.savefig(args.out.parent/"findings.png",dpi=210,bbox_inches="tight",pad_inches=.12)


if __name__ == "__main__":
    main()
