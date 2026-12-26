"""Draw the two figures of the note from after_change_results.csv.   Run: python figures.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300})
OLD, NEW = "#C4501B", "#1F4E9E"            # trained or tuned on last year's data, prepared for change
STYLE = {"standard, last year": ("o", OLD, "w"), "network, last year": ("s", OLD, OLD), "standard, prepared for change": ("o", NEW, "w"), "network, prepared for change": ("s", NEW, NEW)}
d = pd.read_csv("after_change_results.csv"); d = d[(d.case == "1 MW at one bus") & d.estimator.isin(STYLE)]

# Figure 1: every feeder on its own line, three meters, mean over the three draws of homes
x = d[(d.placement == "for change") & (d.meters == 3)].groupby(["feeder", "estimator"]).missed.mean().unstack(); x = x.sort_values("standard, last year")
fig, ax = plt.subplots(figsize=(3.5, 3.6), layout="constrained")
for name, (mark, edge, face) in STYLE.items(): ax.plot(x[name], range(len(x)), mark, mec=edge, mfc=face, ms=5, label=name.capitalize(), clip_on=False, zorder=3)
ax.set(yticks=range(len(x)), yticklabels=x.index, xlabel="Low voltages missed after a new 1 MW load (%)", xlim=(0, None)); ax.grid(axis="y", color=".9", lw=.8); ax.tick_params(axis="y", length=0)
fig.legend(loc="outside lower center", ncols=2, fontsize=7, columnspacing=1, handletextpad=.3); fig.savefig("missed_by_feeder.png"); plt.close(fig)

# Figure 2: number of meters, mean over the eleven feeders, first draw of homes
y = d[(d.placement == "for change") & (d.seed == d.seed.min())].groupby(["meters", "feeder", "estimator"]).missed.mean().groupby(["meters", "estimator"]).mean().unstack()
fig, ax = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
for name, (mark, edge, face) in STYLE.items(): ax.plot(y.index, y[name], mark + "-", color=edge, mfc=face, ms=4.5, lw=1, label=name.capitalize(), clip_on=False)
ax.set(xticks=y.index, xlabel="Number of voltage meters on the feeder", ylabel="Low voltages missed (%)", ylim=(0, None))
fig.legend(loc="outside lower center", ncols=2, fontsize=7, columnspacing=1, handletextpad=.3); fig.savefig("missed_by_meters.png"); plt.close(fig)
