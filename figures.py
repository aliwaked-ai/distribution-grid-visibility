"""Draw the figures from after_change_results.csv and compression_results.csv.   Run: python figures.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
OLD, NEW = "#C4501B", "#1F4E9E"            # prepared with last year's data only, prepared for change
STYLE = {"standard, last year": ("o", OLD, "w"), "network, last year": ("s", OLD, OLD),
         "standard, prepared for change": ("o", NEW, "w"), "network, prepared for change": ("s", NEW, NEW)}


def finish(fig, name):
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, fontsize=7, columnspacing=1, handletextpad=.4)
    fig.savefig(name)
    plt.close(fig)


d = pd.read_csv("after_change_results.csv")
d = d[(d.case == "1 MW at one bus") & (d.placement == "for change") & d.estimator.isin(STYLE)]

# every feeder on its own line: three meters, mean over the three draws of homes
x = d[d.meters == 3].groupby(["feeder", "estimator"]).missed.mean().unstack().sort_values("standard, last year")
fig, ax = plt.subplots(figsize=(3.5, 3.6), layout="constrained")
for name, (mark, edge, face) in STYLE.items():
    ax.plot(x[name], range(len(x)), mark, mec=edge, mfc=face, ms=5, label=name.capitalize(), clip_on=False, zorder=3)
ax.set(yticks=range(len(x)), yticklabels=x.index, xlabel="Low voltages missed after a new 1 MW load (%)", xlim=(0, None))
ax.grid(axis="y", color=".9", lw=.8)
ax.tick_params(axis="y", length=0)
finish(fig, "missed_by_feeder.png")

# number of meters: mean over the feeders, first draw of homes
x = d[d.seed == d.seed.min()].groupby(["meters", "estimator"]).missed.mean().unstack()
fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
for name, (mark, edge, face) in STYLE.items():
    ax.plot(x.index, x[name], mark + "-", color=edge, mfc=face, ms=4.5, lw=1, label=name.capitalize(), clip_on=False)
ax.set(xticks=x.index, xlabel="Number of voltage meters on the feeder", ylabel="Low voltages missed (%)", ylim=(0, None))
finish(fig, "missed_by_meters.png")

# compression: mean and range over the feeders for both kinds of meter error. Values under 0.01% are drawn at 0.01%
d = pd.read_csv("compression_results.csv")
d["patterns"] = (d["numbers sent per day"] / (d.buses + 49)).round()        # singular values kept per day
fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
for error, mark, colour, label in (("offset", "o-", OLD, "Fixed error of each meter"), ("random", "s--", NEW, "New error in each reading")):
    e = d[d["meter error"] == error]
    x = e[e.method == "SVD"].groupby(["patterns", "feeder"])[["ratio", "missed"]].mean().groupby("patterns")
    ratio, missed = x.ratio.mean(), x.missed
    ax.fill_between(ratio, missed.min().clip(lower=.01), missed.max(), color=colour, alpha=.12, lw=0)
    ax.plot(ratio, missed.mean(), mark, color=colour, ms=4, lw=1.2, label=label)
ax.axhline(d[d.method == "every reading"].missed.mean(), color="k", lw=1, ls=":", label="Every reading sent")
ax.set(xscale="log", yscale="log", ylim=(.008, 130), xlabel="Compression (times smaller)", ylabel="Low voltages missed (%)")
ax.set_xticks(ratio, [f"{r:.0f}" for r in ratio])
ax.set_yticks([.01, .1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
ax.minorticks_off()
finish(fig, "compression.png")
