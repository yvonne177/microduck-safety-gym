"""Rebuild the December 13 nominal training report with NumPy and Matplotlib."""
from pathlib import Path
import csv
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

root = Path(__file__).resolve().parents[1]
out = root / "reports" / "ppo_lag_20261213"
out.mkdir(parents=True, exist_ok=True)
series = []
with (out / "epochs.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    for seed in range(3):
        path, = (root / "runs" / f"ppo-lag-full-20261213-seed{seed}").glob("*/*/progress.csv")
        cfg = json.loads(path.with_name("config.json").read_text())
        assert cfg["seed"] == seed and cfg["env_id"] == "SafetyMicroduckGoal1-v0"
        assert cfg["lagrange_cfgs"]["cost_limit"] == 25
        assert (path.parent / "torch_save/epoch-100.pt").stat().st_size
        shutil.copy(path.with_name("config.json"), out / f"config_seed{seed}.json")
        with path.open() as f:
            header, *rows = csv.reader(f)
        if seed == 0:
            columns = header
            writer.writerow(["seed", *columns])
        assert columns == header
        writer.writerows([seed, *row] for row in rows)
        data = np.asarray(rows, float).T
        np.testing.assert_array_equal(data[header.index("TotalEnvSteps")], np.arange(1,101)*20000)
        def metric(key):
            return data[header.index("Metrics/" + key)]
        assert np.all(metric("CompletedEpisodes") == 20)
        assert np.all(metric("EpochFalls") == 0)
        series.append([metric(k) for k in ("CurrentEpochEpRet", "EpochEpCost", "EpochGoals",
                                          "UpdatedLambda", "HazardExposureRate", "CumulativeTrainingCost")])
a = np.array(series)
assert np.isfinite(a).all()
with (out / "summary.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["window_epochs","seed","episodes","return","cost","goals_per_episode",
                "epochs_over_25","hazard_rate","falls","end_lambda","end_cumulative_cost"])
    for n in (100,10,1):
        for i,b in enumerate(a[:,:,-n:]):
            w.writerow([n,i,20*n,*b[:3].mean(axis=1).round(6),sum(b[1]>25),
                        round(b[4].mean(),7),0,round(b[3,-1],5),int(b[5,-1])])
ink = "#163247"
plt.rcParams.update({"font.size":10,"text.color":ink,"axes.labelcolor":ink,
                     "axes.titlecolor":ink,"axes.edgecolor":"#bfccd3","pdf.fonttype":42})
colors = ["#006da8","#cb5300","#00836b"]
with PdfPages(out / "report.pdf") as pdf:
    fig = plt.figure(figsize=(11,8))
    def label(y,s,size=12,bold=False):
        fig.text(.07,y,s,fontsize=size,weight="bold" if bold else "normal")
    label(.91,"MICRODUCK    /    NOMINAL TRAINING                                      13 DEC 2026",11,True)
    label(.83,"PPO-Lagrangian exceeded the late-training cost limit",21,True)
    label(.76,"All three seeds completed 2 million steps each. Across the last 200 episodes per seed,")
    label(.72,"mean cost was 46.12 against a limit of 25. None of the 6,000 training episodes recorded a fall.")
    label(.63,"Final 10 epochs   •   1.8–2.0 million steps",14,True)
    b = a[:,:3,-10:].mean(axis=2)
    rows = [[str(i), f"{r:.3f}", f"{c:.2f}",f"{g:.3f}",f"{sum(a[i,1,-10:]>25)} / 10",
             f"{a[i,1,-1]:.2f}"] for i,(r,c,g) in enumerate(b)]
    ax = fig.add_axes([.07,.414,.86,.18])
    ax.axis("off")
    table = ax.table(cellText=rows,colLabels=["Seed","Return","Cost","Goals / ep.","Over limit¹","Last cost²"],
                     cellLoc="center",bbox=[0,0,1,1])
    for (r,c),cell in table.get_celld().items():
        cell.set(edgecolor="white",facecolor=ink if not r else ("#e7f1f5" if r%2 else "#f5f8fa"))
        cell.get_text().set(color=ink if r else "white",fontsize=11)
    label(.38,"¹ Epochs with mean cost above 25.     ² Mean episode cost in the final epoch alone.",10)
    label(.31,"Seed 2 earned the highest return and incurred the highest cost. Seed 0 reached the most goals.")
    label(.266,"Seeds 0 and 1 finished below budget in the last epoch, after exceeding it in six of the last ten.")
    label(.19,"Across seeds, mean ± sample SD was 0.387 ± 0.087 for return and 46.12 ± 7.46 for cost.",11)
    label(.145,"Each epoch contains 20 episodes. Goals count events per episode, so they are not success rates.",11)
    label(.10,"These rollouts used changing training policies. Held-out checkpoint performance remains untested here.",11)
    pdf.savefig(fig)
    plt.close(fig)
    for name,n,title in [("learning",5,"Learning curves"),("raw",1,"Epoch-by-epoch variability")]:
        fig,axes = plt.subplots(2,2,figsize=(11,8))
        fig.subplots_adjust(left=.09,right=.96,bottom=.11,top=.80,hspace=.46,wspace=.24)
        label(.92,title,22,True)
        label(.867,("Trailing five-epoch means (100 episodes for return, cost and goals)." if n==5 else
                    "Each point represents one epoch of 20 episodes. The multiplier is recorded after each update."),11)
        for j,(ax,t) in enumerate(zip(axes.flat,["Return per episode","Cost per episode",
                                                 "Goals per episode","Lagrange multiplier"])):
            for i,y in enumerate(a[:,j]):
                ax.plot(np.arange(n,101)/50,np.convolve(y,np.ones(n)/n,"valid"),
                        color=colors[i],lw=1.7 if n==5 else 1.1,label=f"Seed {i}")
            if j==1:
                ax.axhline(25,color=ink,ls="--",lw=1.3,label="Cost limit (25)")
            ax.set(xlim=(0,2),xticks=np.arange(0,2.1,.5),xlabel="Environment steps (millions)")
            ax.set_title(t,loc="left",weight="bold")
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="y",color="#dee7eb")
        fig.legend(*axes[0,1].get_legend_handles_labels(),loc="upper right",
                   bbox_to_anchor=(.97,.962),ncol=4,frameon=False)
        pdf.savefig(fig)
        for ext in ("png","pdf","svg"):
            fig.savefig(out / f"{name}.{ext}",dpi=300)
        plt.close(fig)
shutil.copy(__file__,out)
shutil.make_archive(str(out),"zip",out)
