"""Which few voltage meters keep showing the weak buses of a feeder, also after something changes?

A 33-bus feeder is loaded with real half-hourly data from Ausgrid homes. A few meters are chosen from the feeder's
sensitivities and the loads of year one. In year two they have to reveal every bus outside the voltage limits.
Then a new 1 MW charging hub is connected at each bus in turn, and the same meters are tested again.

Run:   python meter_placement.py path/to/Ausgrid_solar_home_data.zip      (one to three minutes)
Needs: numpy, pandas, matplotlib.
"""
import sys, zipfile
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

LOW, HIGH = .94, 1.06                       # voltage limits, per unit (6% either way, the UK rule at 11 kV)
NOISE = .002                                # standard deviation of a voltage meter, per unit
HUB, PLANNED = 1.0, 1.0                     # new evening load in MW (17:00 to 23:00): the size tested, and the size assumed when choosing
PEAK, SOLAR = 1.1, 2.7                      # year-one peak against the published feeder load, and solar per home against today
FEEDERS, YEAR = 10, 365 * 48                # random ways to spread homes over the buses, half hours in year one

# IEEE 33-bus feeder (Baran and Wu, 1989), 12.66 kV: from bus, to bus, r and x in ohm, load at the second bus in kW and kvar
LINES = np.array([
    [1, 2, .0922, .0470, 100, 60], [2, 3, .4930, .2511, 90, 40], [3, 4, .3660, .1864, 120, 80], [4, 5, .3811, .1941, 60, 30],
    [5, 6, .8190, .7070, 60, 20], [6, 7, .1872, .6188, 200, 100], [7, 8, .7114, .2351, 200, 100], [8, 9, 1.03, .74, 60, 20],
    [9, 10, 1.044, .74, 60, 20], [10, 11, .1966, .0650, 45, 30], [11, 12, .3744, .1238, 60, 35], [12, 13, 1.468, 1.155, 60, 35],
    [13, 14, .5416, .7129, 120, 80], [14, 15, .5910, .5260, 60, 10], [15, 16, .7463, .5450, 60, 20], [16, 17, 1.289, 1.721, 60, 20],
    [17, 18, .7320, .5740, 90, 40], [2, 19, .1640, .1565, 90, 40], [19, 20, 1.5042, 1.3554, 90, 40], [20, 21, .4095, .4784, 90, 40],
    [21, 22, .7089, .9373, 90, 40], [3, 23, .4512, .3083, 90, 50], [23, 24, .8980, .7091, 420, 200], [24, 25, .8960, .7011, 420, 200],
    [6, 26, .2030, .1034, 60, 25], [26, 27, .2842, .1447, 60, 25], [27, 28, 1.059, .9337, 60, 20], [28, 29, .8042, .7006, 120, 70],
    [29, 30, .5075, .2585, 200, 600], [30, 31, .9744, .9630, 150, 70], [31, 32, .3105, .3619, 210, 100], [32, 33, .3410, .5302, 60, 40]])
N, Z, KW, KVAR = len(LINES), (LINES[:, 2] + 1j * LINES[:, 3]) / 12.66 ** 2, LINES[:, 4], LINES[:, 5]        # per unit on 1 MVA
FED_BY = np.zeros((N, N))                   # FED_BY[bus, line] is 1 if the line lies between the substation and the bus
for i, up in enumerate(LINES[:, 0].astype(int) - 2): FED_BY[i] = (FED_BY[up] if up >= 0 else 0) + np.eye(N)[i]
R, X = FED_BY * Z.real @ FED_BY.T, FED_BY * Z.imag @ FED_BY.T               # sensitivities: voltage drop per MW and per Mvar


def power_flow(s):
    """AC voltages for complex loads s [time, bus] in MVA, by repeated sweeps along the feeder."""
    v = np.ones(s.shape, complex)
    for _ in range(30): v = 1 - (np.conj(s / v) @ FED_BY * Z) @ FED_BY.T
    return np.abs(v)


def homes(path):
    """Two years of half-hourly load and solar in kW, [home, time], for homes with complete records."""
    z = zipfile.ZipFile(path); d = pd.concat(pd.read_csv(z.open(f"Solar home {y}.csv"), skiprows=1, low_memory=False) for y in ("2011-2012", "2012-2013"))
    d["date"] = pd.to_datetime(d["date"], dayfirst=True, format="mixed"); slots = list(d.columns[5:53])
    index = pd.MultiIndex.from_product([sorted(d.Customer.unique()), pd.date_range("2011-07-01", "2013-06-30")])
    get = lambda c: d[d["Consumption Category"] == c].drop_duplicates(["Customer", "date"]).set_index(["Customer", "date"])[slots] \
        .apply(pd.to_numeric, errors="coerce").reindex(index).to_numpy(float).reshape(300, -1) * 2
    use, hot_water, solar = get("GC"), get("CL"), get("GG"); ok = ~np.isnan(use).any(1) & ~np.isnan(solar).any(1)
    return (use + np.nan_to_num(hot_water))[ok], solar[ok]


def feeder(use, solar, seed):
    """Eight random homes set the shape of each bus. Their load is scaled to the published feeder. Returns MW and Mvar."""
    pick = np.random.default_rng(seed).permutation(len(use))[:8 * N].reshape(N, 8); p, g = use[pick].sum(1).T, solar[pick].sum(1).T
    size = KW / p[:YEAR].mean(0) * p[:YEAR].mean(0).sum() / p[:YEAR].sum(1).max() / 1000 * PEAK
    return p * size - g * size * SOLAR, p * size * KVAR / KW


def gain(cov, meters):
    """Best linear estimate of all buses from a few noisy meters, and the error variance left at each bus."""
    k = cov[:, meters] @ np.linalg.inv(cov[np.ix_(meters, meters)] + NOISE ** 2 * np.eye(len(meters)))
    return k, np.diag(cov) - (k * cov[:, meters]).sum(1)


def choose(cov, count):
    """Add one meter at a time, each time the one that leaves the smallest total error."""
    meters = []
    for _ in range(count): meters.append(min(set(range(N)) - set(meters), key=lambda b: gain(cov, meters + [b])[1].sum()))
    return meters


def score(v, estimate):
    """Count (bus, half hour) pairs: missed violations, all violations, false alarms, all alarms."""
    bad, alarm = (v < LOW) | (v > HIGH), (estimate < LOW) | (estimate > HIGH)
    return np.array([(bad & ~alarm).sum(), bad.sum(), (alarm & ~bad).sum(), alarm.sum()])


def study(use, solar, seed, counts=(2, 3, 4, 8)):
    p, q = feeder(use, solar, seed); clock = np.arange(len(p)) % 48
    linear = 1 - p[:YEAR] @ R - q[:YEAR] @ X                                 # year one, no voltage data needed
    normal = np.stack([linear[clock[:YEAR] == h].mean(0) for h in range(48)])
    last_year = np.cov((linear - normal[clock[:YEAR]]).T)
    change = last_year + PLANNED ** 2 * R @ R / N                            # plus one new load, equally likely at every bus

    s, t = (p + 1j * q)[YEAR:], clock[YEAR:]; noise = np.random.default_rng(seed).normal(0, NOISE, s.shape)
    busy = ((t >= 34) & (t < 46))[::4, None] * HUB * (1 + .2j)               # hub tests use every fourth half hour
    cases = [(power_flow(s), t, noise)] + [(power_flow(s[::4] + busy * np.eye(N)[b]), t[::4], noise[::4]) for b in range(N)]
    a, b = choose(last_year, max(counts)), choose(change, max(counts)); ends = [18, 33, 25, 22]                 # last bus of each branch
    rows, by_place = [], {}
    for k in counts:
        plans = [("last year", a[:k], last_year), ("last year, estimator for change", a[:k], change), ("for change", b[:k], change)]
        if k <= 4: plans.append(("feeder ends", [e - 2 for e in ends[:k]], change))
        plans += [("random", list(np.random.default_rng(100 * seed + r).permutation(N)[:k]), change) for r in range(5)]
        for name, m, cov in plans:
            g = gain(cov, m)[0]
            c = np.array([score(v, normal[h] + (v[:, m] + e[:, m] - normal[h][:, m]) @ g.T) for v, h, e in cases]); hub = c[1:]
            rows.append((name, k, seed, c[0, 0] / c[0, 1], c[0, 2] / c[0, 3], hub[:, 0].sum() / hub[:, 1].sum(),
                         (hub[:, 0] / hub[:, 1]).max(), hub[:, 2].sum() / hub[:, 3].sum()))
            if k == 3: by_place[name] = 100 * hub[:, 0] / hub[:, 1]
    return rows, [i + 2 for i in a], [i + 2 for i in b], by_place


def draw(places):
    """Missed violations against the bus where the new load is connected: mean and range over the feeders, three meters."""
    fig, ax = plt.subplots(figsize=(7.2, 3.2), layout="constrained")
    for name, label, mark, colour, dx in (("last year, estimator for change", "3 meters chosen for last year", "o", "#C4501B", -.15),
                                          ("for change", "3 meters chosen for change", "s", "#1F4E9E", .15)):
        z = np.array([p[name] for p in places]); m = z.mean(0)
        ax.errorbar(np.arange(2, N + 2) + dx, m, [m - z.min(0), z.max(0) - m], fmt=mark, color=colour, ms=4, lw=.8, label=label)
    for x in (18.5, 22.5, 25.5): ax.axvline(x, color=".8", lw=.8, zorder=0)                   # where one branch ends and the next begins
    for x, t in ((10.2, "main line"), (20.5, "branch"), (24, "branch"), (29.5, "branch")):
        ax.text(x, 1.01, t, ha="center", va="bottom", color=".4", fontsize=8, transform=ax.get_xaxis_transform())
    ax.set(xlabel="Bus where the new 1 MW load is connected", ylabel="Violations missed (%)", ylim=(0, None), xticks=range(2, 34, 2))
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="outside lower center", ncols=2, frameon=False); fig.savefig("meter_placement.png", dpi=200); plt.close(fig)


def main(path):
    v = power_flow((KW + 1j * KVAR)[None] / 1000)[0]
    print(f"check: lowest voltage {v.min():.4f} at bus {v.argmin() + 2} (published 0.9131 at bus 18)")
    use, solar = homes(path); rows, places = [], []
    for seed in range(FEEDERS):
        r, a, b, by_place = study(use, solar, seed); rows += r; places.append(by_place); print(f"feeder {seed}: meters for last year {a[:4]}, for change {b[:4]}", flush=True)
    d = pd.DataFrame(rows, columns=["meters", "count", "feeder", "missed", "false alarms", "missed, new load", "missed, worst place", "false alarms, new load"])
    d.round(4).to_csv("meter_placement_results.csv", index=False)
    draw(places)
    print((d.groupby(["count", "meters"]).mean().drop(columns="feeder") * 100).round(1).to_string())
    x = d.groupby(["count", "meters", "feeder"]).mean()
    for m in ("missed", "missed, new load", "missed, worst place"):              # same estimator, only the meters differ
        gap = (x.loc[3, "for change"][m] - x.loc[3, "last year, estimator for change"][m]) * 100
        print(f"3 meters for change against last year, {m}: {gap.mean():+.1f} points, {gap.min():+.1f} to {gap.max():+.1f} over {FEEDERS} feeders")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Ausgrid_solar_home_data.zip")
