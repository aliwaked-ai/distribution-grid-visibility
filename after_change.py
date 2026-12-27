"""Can an operator still see the weak buses of a feeder after its loads change?

Eleven feeders from the public UK generic 11 kV networks carry real half-hourly loads. The operator has the power reading at
the substation, three voltage meters, and last year's load data. Then a new load appears somewhere. Two estimators, a
standard one and a small neural network, have to find every bus below the voltage limit. Each is prepared in two ways:
with last year's data only, or for a new load that could appear at any bus.

Run:   python after_change.py path/to/Ausgrid_solar_home_data.zip path/to/ukgds            all feeders, two to three hours
       python after_change.py path/to/Ausgrid_solar_home_data.zip path/to/ukgds "OHa 2"    one feeder, about ten minutes
Needs: numpy, pandas, xlrd, numba, scikit-learn. ukgds is a copy of https://github.com/sedg/ukgds
"""
import os, sys, time, zipfile, warnings
from collections import defaultdict
from glob import glob
from types import SimpleNamespace
import numba, numpy as np, pandas as pd
from sklearn.neural_network import MLPRegressor
warnings.filterwarnings("ignore")

LIMIT, BAND = .97, .002                    # lowest voltage in the UK network data. Within 0.002 of it, nothing counts as missed or false
METER, HEAD = .002, .01                    # standard deviation of a voltage meter (per unit) and of the substation reading (share of the load)
SIZE = 1.0                                 # new load in MW, from 17:00 to 23:00
PLACES, EVENINGS = 40, 30                  # places tried for the new load on each feeder, and evenings tested for each place
YEAR, MEMORY = 365 * 48, 7                 # half hours in year one, evenings of past readings that the neural network sees
SEEDS, COUNTS = (4, 5, 6), (1, 2, 5, 8)    # random ways to spread the homes over the buses, and other numbers of meters


# ---------- data ----------
def homes(path):
    """Two years of half-hourly load and solar in kW, [home, time], for homes with complete records."""
    z = zipfile.ZipFile(path); d = pd.concat(pd.read_csv(z.open(f"Solar home {y}.csv"), skiprows=1, low_memory=False) for y in ("2011-2012", "2012-2013"))
    d["date"] = pd.to_datetime(d["date"], dayfirst=True, format="mixed"); slots = list(d.columns[5:53])
    index = pd.MultiIndex.from_product([sorted(d.Customer.unique()), pd.date_range("2011-07-01", "2013-06-30")])
    get = lambda c: d[d["Consumption Category"] == c].drop_duplicates(["Customer", "date"]).set_index(["Customer", "date"])[slots] \
        .apply(pd.to_numeric, errors="coerce").reindex(index).to_numpy(float).reshape(300, -1) * 2
    use, hot_water, solar = get("GC"), get("CL"), get("GG"); ok = ~np.isnan(use).any(1) & ~np.isnan(solar).any(1)
    return (use + np.nan_to_num(hot_water))[ok], solar[ok]


def feeders(folder, smallest=80):
    """Every feeder of the UK networks with at least 80 buses. Buses are numbered from the substation outwards."""
    out = {}
    for f in sorted(glob(folder + "/HV_*.xls")):
        table = lambda sheet, cols: pd.read_excel(f, sheet_name=sheet, header=None).iloc[29:, 1:].dropna(how="all").iloc[:, cols].to_numpy(float)
        lines, load, near = table("Branches", [0, 1, 3, 4]), {b: (p, q) for b, p, q in table("Loads", [0, 2, 3])}, defaultdict(list)
        for i, (a, b, *_) in enumerate(lines): near[a].append((b, i)); near[b].append((a, i))
        for k, first in enumerate(near[1100.]):                                       # 1100 is the substation
            walk, up, number = [first], [-1], {1100.: -1, first[0]: 0}
            for j, (bus, _) in enumerate(walk):                                       # the list grows while we walk outwards
                for b, i in near[bus]:
                    if b not in number: number[b] = len(walk); walk.append((b, i)); up.append(j)
            n = len(walk); Z = np.array([lines[i, 2] + 1j * lines[i, 3] for _, i in walk]) / 100; path = np.zeros((n, n))      # per unit on 1 MVA
            if n < smallest: continue
            for i, u in enumerate(up): path[i] = (path[u] if u >= 0 else 0) + np.eye(n)[i]
            P, Q = np.array([load.get(b, (0, 0)) for b, _ in walk]).T
            out[f"{f[-len('UG-OHa.xls'):-4].strip('_').replace('HV_', '')} {k + 1}"] = SimpleNamespace(
                n=n, up=np.array(up), Z=Z, P=P, Q=Q, R=path * Z.real @ path.T, X=path * Z.imag @ path.T)
    return out


def bus_loads(net, use, solar, seed):
    """Eight random homes give each bus its shape over time. The yearly peak is the load in the network data. Returns MW and Mvar."""
    rng = np.random.default_rng(seed); pick = [rng.permutation(len(use))[:8] for _ in range(net.n)]
    load, sun = np.stack([use[k].sum(0) for k in pick], 1), np.stack([solar[k].sum(0) for k in pick], 1)
    size = net.P / load[:YEAR].mean(0); size *= net.P.sum() / (load[:YEAR] @ size).max()
    return (load - sun) * size, load * size * np.divide(net.Q, net.P, out=np.zeros(net.n), where=net.P > 0)


# ---------- physics ----------
@numba.njit(parallel=True, fastmath=True)
def sweep(S, up, Z, steps):
    """AC voltages of a radial feeder for loads S [case, bus] in MVA: add up currents towards the substation, then voltage drops outwards."""
    V = np.empty(S.shape)
    for t in numba.prange(len(S)):
        v, cur = np.ones(len(up), np.complex128), np.empty(len(up), np.complex128)
        for _ in range(steps):
            for i in range(len(up)): cur[i] = np.conj(S[t, i] / v[i])
            for i in range(len(up) - 1, 0, -1):
                if up[i] >= 0: cur[up[i]] += cur[i]
            for i in range(len(up)): v[i] = (v[up[i]] if up[i] >= 0 else 1) - Z[i] * cur[i]
        V[t] = np.abs(v)
    return V


def voltages(net, S, Z=None): return sweep(np.ascontiguousarray(S.reshape(-1, net.n)), net.up, net.Z if Z is None else Z, 10).reshape(S.shape)


# ---------- meters and the standard estimator ----------
def new_load(net, size):
    """Covariance that one new load of about this size adds to [P, Q] when every bus is equally likely (power factor 0.98)."""
    return np.kron([[1, .2], [.2, .04]], np.eye(net.n)) * size ** 2 / net.n


def choose(net, C, count):
    """Add one meter at a time, each time at the bus that most reduces the total voltage error. The substation reading comes first."""
    n = net.n; one, no = np.ones((1, n)), np.zeros((1, n)); A = np.block([[-net.R, -net.X], [one, no], [no, one]]); J = A @ C @ A.T; meters = []
    noise = np.r_[np.full(n, METER ** 2), [(HEAD * net.P.sum()) ** 2] * 2]; known = lambda J, i: J - np.outer(J[:, i], J[i]) / (J[i, i] + noise[i])
    J = known(known(J, n), n + 1)
    for _ in range(count):
        gain = (J[:n, :n] ** 2).sum(0) / (np.diag(J)[:n] + noise[:n]); gain[meters] = -1; meters.append(int(gain.argmax())); J = known(J, meters[-1])
    return meters


def standard(net, mean, C, meters, z):
    """Weighted least squares: start from the typical loads and correct them until the AC model agrees with the readings z."""
    n = net.n; one, no = np.ones((1, n)), np.zeros((1, n)); H = np.vstack([np.hstack([-net.R, -net.X])[meters], np.hstack([one, no]), np.hstack([no, one])])
    noise = np.diag(np.r_[np.full(len(meters), METER ** 2), [(HEAD * net.P.sum()) ** 2] * 2]); K = C @ H.T @ np.linalg.inv(H @ C @ H.T + noise); x = np.broadcast_to(mean, (*z.shape[:2], 2 * n))
    for _ in range(3):
        model = np.concatenate([voltages(net, x[..., :n] + 1j * x[..., n:])[..., meters], x[..., :n].sum(-1, keepdims=True), x[..., n:].sum(-1, keepdims=True)], -1)
        x = mean + (z - model - (mean - x) @ H.T) @ K.T
    return voltages(net, x[..., :n] + 1j * x[..., n:])


# ---------- one feeder ----------
def study(net, use, solar, seed, count, cases, placements=("for change",)):
    p, q = bus_loads(net, use, solar, seed); n, rng = net.n, np.random.default_rng(seed); when = pd.date_range("2011-07-01", periods=len(p), freq="30min")
    slot = np.asarray((when.month - 1) * 48 + when.hour * 2 + when.minute // 30); x = np.hstack([p[:YEAR], q[:YEAR]]); typical = np.zeros((576, 2 * n))
    np.add.at(typical, slot[:YEAR], x); typical /= np.bincount(slot[:YEAR])[:, None]                        # typical day of each month
    last_year = np.cov((x - typical[slot[:YEAR]]).T); change = last_year + new_load(net, SIZE); usual = voltages(net, typical[:, :n] + 1j * typical[:, n:]); del x
    evening = np.flatnonzero((when.hour >= 17) & (when.hour < 23)).reshape(-1, 12); one, two = evening[:365], evening[365:]; past = MEMORY * 12

    def readings(t, extra, meters, Z=None, noise=METER):
        """True voltages and noisy readings at half hours t [case, time] with an extra load [case, time, bus]."""
        S = p[t] + 1j * q[t] + extra; v = voltages(net, S, Z); e = rng.normal(size=(*t.shape, len(meters) + 2)); h = HEAD * net.P.sum()
        return v, np.concatenate([v[..., meters] + noise * e[..., 2:], S.real.sum(-1)[..., None] + h * e[..., :1], S.imag.sum(-1)[..., None] + h * e[..., 1:2]], -1)

    def features(t, z, meters, memory=1):
        """What the network sees: how far each reading is from a typical day, now and on average over the past week."""
        base = np.hstack([usual[:, meters], typical[:, :n].sum(1)[:, None], typical[:, n:].sum(1)[:, None]])[slot[t]]
        d = (z - base) / np.r_[np.full(len(meters), .01), [net.P.sum()] * 2]; return np.concatenate([d[:, past:], np.broadcast_to(memory * d[:, :past].mean(1, keepdims=True), d[:, past:].shape)], -1)

    def train(meters, changes, memory=1, examples=1500, times=30):
        """Small neural network from readings to all bus voltages, trained on year one, with or without simulated new loads."""
        start = rng.integers(0, 365 - MEMORY, examples); t = np.hstack([np.stack([one[s:s + MEMORY].ravel() for s in start]), one.ravel()[rng.integers(0, one.size, (examples, times))]])
        if changes:                                                                                             # one bus, 0 to 1.5 MW, from constant to fully random over time
            level = 1 - rng.uniform(0, 1, (examples, 1)) * rng.uniform(0, 1, t.shape)
            size, bus = rng.uniform(0, 1.5 * SIZE, (examples, 1)) * level * (1 + .2j), rng.integers(0, n, examples)
        extra = lambda i: size[i][..., None] * np.eye(n)[bus[i]][:, None] if changes else 0
        lines = lambda: net.Z * np.exp(rng.normal(0, .1, n) + rng.normal(0, .05)) if changes else None           # the line data may be wrong too
        parts = (readings(t[i], extra(i), meters, lines()) for i in np.array_split(np.arange(examples), 50)); v, z = map(np.concatenate, zip(*[(v[:, past:].copy(), z) for v, z in parts]))
        f = features(t, z, meters, memory); v -= usual[slot[t[:, past:]]]; v *= 100
        return MLPRegressor(hidden_layer_sizes=(256, 256), batch_size=512, learning_rate_init=2e-3, max_iter=40, early_stopping=True, n_iter_no_change=6, random_state=seed).fit(f.reshape(-1, f.shape[-1]), v.reshape(-1, n))

    buses = np.unique(np.linspace(0, n - 1, PLACES).astype(int)); t = np.r_[two[:MEMORY].ravel(), two[MEMORY:][np.linspace(0, len(two) - MEMORY - 1, EVENINGS).astype(int)].ravel()]
    t = np.broadcast_to(t, (len(buses), len(t))); k = np.arange(len(buses)); far = np.diag(net.R)[:, None] + np.diag(net.R) - 2 * net.R; rows = []

    def new(case):
        """The new load of each case, [place, time, bus], and the true lines and meter noise."""
        e, Z, noise, load = np.zeros((*t.shape, n), complex), None, METER, SIZE * (1 + .2j)
        if case == "no change": pass
        elif case == "half the size": e[k, :, buses] = load / 2
        elif case == "two loads of half the size":
            e[k, :, buses] = load / 2; e[k, :, rng.integers(0, n, len(k))] += load / 2
        elif case == "spread over ten nearby buses":
            for i, b in enumerate(buses): e[i][:, np.argsort(far[b])[:10]] = load / 10
        elif case == "size random every half hour": e[k, :, buses] = load * rng.uniform(0, 1, t.shape)
        else: e[k, :, buses] = load
        if case == "line data 20% off, line by line": Z = net.Z * np.exp(rng.normal(0, .2, n))
        if case == "all lines 10% longer than recorded": Z = net.Z * 1.1
        if case == "meters 2.5 times noisier": noise = 2.5 * METER
        return e, Z, noise

    for placement in placements:
        meters = {"for change": lambda: choose(net, change, count), "for last year": lambda: choose(net, last_year, count), "random": lambda: list(rng.permutation(n)[:count])}[placement]()
        nets = {"network, last year": (train(meters, False), 1), "network, prepared for change": (train(meters, True), 1)}
        if len(cases) > 1: nets["prepared network without memory"] = train(meters, True, 0), 0
        for case in cases:
            extra, Z, noise = new(case); v, z = readings(t, extra, meters, Z, noise); del extra; v, now, mean = v[:, past:], slot[t[:, past:]], typical[slot[t[:, past:]]]
            guess = {"standard, last year": standard(net, mean, last_year, meters, z[:, past:]), "standard, prepared for change": standard(net, mean, change, meters, z[:, past:])}
            guess |= {name: m.predict(features(t, z, meters, memory).reshape(v.shape[0] * v.shape[1], -1)).reshape(v.shape) / 100 + usual[now] for name, (m, memory) in nets.items()}
            for name, g in guess.items():
                low, alarm = v < LIMIT - BAND, g < LIMIT; missed, bad = (low & ~alarm).sum((1, 2)), low.sum((1, 2)); enough = bad >= 20
                rows.append((seed, placement, count, case, name, 100 * missed.sum() / max(bad.sum(), 1), 100 * (missed[enough] / bad[enough]).max(initial=0),
                             100 * (alarm & (v > LIMIT + BAND)).sum() / max(alarm.sum(), 1), 1000 * np.sqrt(((v - g) ** 2).mean()), bad.sum(), 100 * low.mean()))
            del v, z, mean, guess, g, low, alarm                                                                 # the big arrays of this case
    return rows


CASES = ["1 MW at one bus", "no change", "half the size", "two loads of half the size", "spread over ten nearby buses", "size random every half hour",
         "line data 20% off, line by line", "all lines 10% longer than recorded", "meters 2.5 times noisier"]
NAMES = ["standard, last year", "standard, prepared for change", "network, last year", "network, prepared for change"]
COLUMNS = ["feeder", "seed", "placement", "meters", "case", "estimator", "missed", "worst place", "false", "error", "violations", "share low"]


def main(zip_path, folder, only=None):
    out = "one_feeder.csv" if only else "after_change_results.csv"; part = out + ".part"; use, solar = homes(zip_path); nets, t0 = feeders(folder), time.time(); print({k: v.n for k, v in nets.items()})
    rows = pd.read_csv(part).values.tolist() if os.path.exists(part) else []                                                    # a stopped run goes on with the next feeder
    for name, net in nets.items():
        if (only and name != only) or name in {r[0] for r in rows}: continue
        for seed in SEEDS: rows += [(name, *r) for r in study(net, use, solar, seed, 3, CASES)]                                       # main test and stress tests
        rows += [(name, *r) for r in study(net, use, solar, SEEDS[0], 3, CASES[:1], ("for last year", "random"))]                    # other places for the meters
        for c in COUNTS: rows += [(name, *r) for r in study(net, use, solar, SEEDS[0], c, CASES[:1])]                                # other numbers of meters
        pd.DataFrame(rows, columns=COLUMNS).round(3).to_csv(part, index=False); print(f"{name}: done after {(time.time() - t0) / 60:.0f} min", flush=True)
    os.replace(part, out); report(pd.read_csv(out))


def report(d):
    """Tables: mean over feeders, after averaging each feeder over its seeds."""
    show = lambda x, by, col="missed": print(x.groupby([by, "feeder", "estimator"], sort=False)[col].mean().groupby([by, "estimator"], sort=False).mean().unstack()[NAMES].round(1).to_string(), "\n")
    main_ = d[(d.placement == "for change") & (d.meters == 3)]; first = main_[main_.case == CASES[0]]
    print("\nviolations missed, %"); show(main_, "case"); print("false alarms, %"); show(main_, "case", "false"); print("worst place, %"); show(main_, "case", "worst place")
    print("voltage error, 0.001 per unit"); show(main_, "case", "error"); print("missed on each feeder, %"); print(first.groupby(["feeder", "estimator"], sort=False).missed.mean().unstack()[NAMES].round(1).to_string(), "\n")
    print("prepared network without the memory of the past week:", first[first.estimator == "prepared network without memory"].groupby("feeder").missed.mean().mean().round(1), "% missed\n")
    s = d[(d.case == CASES[0]) & (d.seed == SEEDS[0])]; print("missed by placement, %"); show(s[s.meters == 3], "placement"); print("missed by number of meters, %"); show(s[s.placement == "for change"].sort_values("meters"), "meters")


if __name__ == "__main__": main(*sys.argv[1:])
