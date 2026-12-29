"""Can an operator still see the weak buses of a feeder after its loads change?

Eleven feeders from the public UK generic 11 kV networks carry real half-hourly loads. The operator has the power
reading at the substation, three voltage meters and last year's load data. Then a new load appears somewhere. Two
estimators, a standard one and a small neural network, have to find every bus below the voltage limit. Each is prepared
in two ways: with last year's data only, or for a new load that could appear at any bus.

Run:   python after_change.py Ausgrid_solar_home_data.zip ukgds            all feeders, one to two hours
       python after_change.py Ausgrid_solar_home_data.zip ukgds "OHa 2"    one feeder
ukgds is a copy of https://github.com/sedg/ukgds. A stopped run goes on with the next feeder.
"""
import os
import sys
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numba
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

LIMIT = .97                 # lowest voltage allowed in the UK network data, per unit
BAND = .002                 # a true voltage this close to the limit counts neither as missed nor as a false alarm
METER, HEAD = .002, .01     # standard deviation of a voltage meter (per unit) and of the substation reading (share of the load)
SIZE = 1 + .2j              # new load in MW and Mvar, from 17:00 to 23:00
PLACES = 40                 # buses of each feeder that get the new load, one at a time
YEAR = 365 * 48             # half hours in year one
WEEK = 7 * 12               # evening half hours in the first week with the new load. The neural network sees their average
SEEDS = 4, 5, 6             # random ways to spread the homes over the buses. The first one also gets the extra tests
CASES = ["1 MW at one bus", "no new load", "0.5 MW at one bus", "line data 20% off, line by line", "all lines 10% longer than recorded"]
ESTIMATORS = ["standard, last year", "standard, prepared for change", "network, last year", "network, prepared for change"]


# ---------- data ----------
def homes(path):
    """Two years of half-hourly load and solar in kW, [home, time], for homes with complete records."""
    kinds, data = {"GC": 0, "CL": 1, "GG": 2}, np.full((3, 300, 731, 48), np.nan)      # general use, hot water, solar
    for year in ("2011-2012", "2012-2013"):
        file = zipfile.ZipFile(path).open(f"Solar home {year}.csv")
        for d in pd.read_csv(file, skiprows=1, chunksize=20_000):               # in pieces, to need less memory
            day = (pd.to_datetime(d["date"], dayfirst=True, format="mixed") - pd.Timestamp("2011-07-01")).dt.days
            power = d.iloc[:, 5:53].apply(pd.to_numeric, errors="coerce") * 2   # kWh in half an hour to kW
            data[d["Consumption Category"].map(kinds), d["Customer"] - 1, day] = power
    use, hot_water, solar = data.reshape(3, 300, -1)
    complete = ~np.isnan(use).any(1) & ~np.isnan(solar).any(1)
    return (use + np.nan_to_num(hot_water))[complete], solar[complete]


def feeders(folder, smallest=80):
    """Every feeder of the UK networks with at least 80 buses. Buses are numbered from the substation outwards."""
    found = {}
    for file in sorted(Path(folder).glob("HV_*.xls")):
        def table(sheet, columns):
            rows = pd.read_excel(file, sheet_name=sheet, header=None).iloc[29:, 1:].dropna(how="all")
            return rows.iloc[:, columns].to_numpy(float)

        lines = table("Branches", [0, 1, 3, 4])                                 # from bus, to bus, r and x in per cent
        load = {bus: (p, q) for bus, p, q in table("Loads", [0, 2, 3])}
        near = defaultdict(list)
        for i, (a, b, *_) in enumerate(lines):
            near[a].append((b, i))
            near[b].append((a, i))
        for k, first in enumerate(near[1100.], 1):                              # 1100 is the substation
            walk, up, seen = [first], [-1], {1100., first[0]}                   # up: the bus that feeds each bus
            for j, (bus, _) in enumerate(walk):                                 # the list grows while we walk outwards
                for b, i in near[bus]:
                    if b not in seen:
                        seen.add(b); walk.append((b, i)); up.append(j)
            n = len(walk)
            if n < smallest: continue
            Z = np.array([lines[i, 2] + 1j * lines[i, 3] for _, i in walk]) / 100                 # per unit on 1 MVA
            path = np.zeros((n, n))                                             # path[bus, line] is 1 if the line feeds the bus
            for i, u in enumerate(up): path[i] = (path[u] if u >= 0 else 0) + np.eye(n)[i]
            P, Q = np.array([load.get(bus, (0, 0)) for bus, _ in walk]).T
            found[f"{file.stem.removeprefix('HV_')} {k}"] = SimpleNamespace(    # R, X: voltage drop per MW and per Mvar
                n=n, up=np.array(up), Z=Z, P=P, Q=Q, R=path * Z.real @ path.T, X=path * Z.imag @ path.T)
    return found


def bus_loads(net, use, solar, seed):
    """Eight random homes give each bus its shape over time. The yearly peak is the load in the network data. MW and Mvar."""
    rng = np.random.default_rng(seed)
    pick = [rng.permutation(len(use))[:8] for _ in range(net.n)]
    load, sun = np.stack([use[k].sum(0) for k in pick], 1), np.stack([solar[k].sum(0) for k in pick], 1)
    scale = net.P / load[:YEAR].mean(0)
    scale *= net.P.sum() / (load[:YEAR] @ scale).max()
    return (load - sun) * scale, load * scale * np.divide(net.Q, net.P, out=np.zeros(net.n), where=net.P > 0)


# ---------- physics ----------
@numba.njit(parallel=True, fastmath=True)
def sweep(S, up, Z):
    """AC power flow of a radial feeder for loads S [case, bus]: ten rounds of currents inwards, then voltage drops outwards."""
    V = np.empty(S.shape)
    for t in numba.prange(len(S)):
        v, current = np.ones(len(up), np.complex128), np.empty(len(up), np.complex128)
        for _ in range(10):
            for i in range(len(up)): current[i] = np.conj(S[t, i] / v[i])
            for i in range(len(up) - 1, 0, -1):
                if up[i] >= 0: current[up[i]] += current[i]
            for i in range(len(up)): v[i] = (v[up[i]] if up[i] >= 0 else 1) - Z[i] * current[i]
        V[t] = np.abs(v)
    return V


def voltages(net, S, Z=None):
    """Voltage sizes for loads S [..., bus] in MVA. Z replaces the recorded line impedances."""
    return sweep(np.ascontiguousarray(S.reshape(-1, net.n)), net.up, net.Z if Z is None else Z).reshape(S.shape)


def mva(x):
    """Loads stored as [P, Q] side by side, as complex numbers."""
    return x[..., :x.shape[-1] // 2] + 1j * x[..., x.shape[-1] // 2:]


# ---------- meters and the standard estimator ----------
def model(net, meters):
    """What the meters and the substation see of [P, Q] in the linear model, and the variance of their errors."""
    one, no = np.ones((1, net.n)), np.zeros((1, net.n))
    H = np.vstack([np.hstack([-net.R, -net.X])[meters], np.hstack([one, no]), np.hstack([no, one])])
    return H, np.r_[np.full(len(meters), METER ** 2), [(HEAD * net.P.sum()) ** 2] * 2]


def choose(net, C, count):
    """Add one meter at a time, each time at the bus that most reduces the total voltage error."""
    n, meters = net.n, []
    H, noise = model(net, np.arange(n))
    J = H @ C @ H.T                                                             # covariance of all voltages and the substation
    learn = lambda J, i: J - np.outer(J[:, i], J[i]) / (J[i, i] + noise[i])     # what is left unknown after reading i
    J = learn(learn(J, n), n + 1)                                               # the substation reading comes first
    for _ in range(count):
        gain = (J[:n, :n] ** 2).sum(0) / (np.diag(J)[:n] + noise[:n])
        gain[meters] = -1
        meters.append(int(gain.argmax()))
        J = learn(J, meters[-1])
    return meters


def standard(net, mean, C, meters, z):
    """Weighted least squares: start from the typical loads, correct them until the AC model agrees with the readings z."""
    H, noise = model(net, meters)
    K, x = C @ H.T @ np.linalg.inv(H @ C @ H.T + np.diag(noise)), mean
    for _ in range(3):
        s = mva(x); total = s.sum(-1, keepdims=True)
        expected = np.concatenate([voltages(net, s)[..., meters], total.real, total.imag], -1)
        x = mean + (z - expected - (mean - x) @ H.T) @ K.T
    return voltages(net, mva(x))


# ---------- one feeder with one random draw of homes ----------
class Trial:
    def __init__(self, net, use, solar, seed):
        """The loads of both years, and what the operator learns from year one."""
        self.net, self.seed, n = net, seed, net.n
        p, q = bus_loads(net, use, solar, seed)
        self.S, when = p + 1j * q, pd.date_range("2011-07-01", periods=len(p), freq="30min")
        self.slot = np.asarray((when.month - 1) * 48 + when.hour * 2 + when.minute // 30)         # month and time of day
        self.evenings = np.flatnonzero((when.hour >= 17) & (when.hour < 23)).reshape(-1, 12)      # [day, half hour]
        x, slot = np.hstack([p[:YEAR], q[:YEAR]]), self.slot[:YEAR]
        del p, q                                                                # large, and not needed any more
        self.typical = np.zeros((576, 2 * n))                                   # typical day of each month, [slot, P and Q]
        np.add.at(self.typical, slot, x)
        self.typical /= np.bincount(slot)[:, None]
        self.usual = voltages(net, mva(self.typical))
        x -= self.typical[slot]
        self.last_year = np.cov(x.T)
        # one new load at a bus nobody knows: every bus is equally likely (0.2 Mvar per MW)
        self.change = self.last_year + np.kron([[1, .2], [.2, .04]], np.eye(n)) / n

    def readings(self, t, extra, meters, Z=None):
        """True voltages and noisy readings at half hours t [case, time] with an extra load [case, time, bus]."""
        S = self.S[t] + extra
        v, total = voltages(self.net, S, Z), S.sum(-1, keepdims=True)
        e, head = self.rng.normal(size=(*t.shape, len(meters) + 2)), HEAD * self.net.P.sum()
        return v, np.concatenate([v[..., meters] + METER * e[..., 2:], total.real + head * e[..., :1],
                                  total.imag + head * e[..., 1:2]], -1)

    def features(self, t, z, meters):
        """What the network sees: how far each reading is from a typical day, now and on average over the first week."""
        n, typical = self.net.n, self.typical
        base = np.hstack([self.usual[:, meters], typical[:, :n].sum(1)[:, None], typical[:, n:].sum(1)[:, None]])
        d = (z - base[self.slot[t]]) / np.r_[np.full(len(meters), .01), [self.net.P.sum()] * 2]
        week, now = d[:, :WEEK].mean(1, keepdims=True), d[:, WEEK:]
        return np.concatenate([now, np.broadcast_to(week, now.shape)], -1)

    def train(self, meters, changes, examples=1500, times=30):
        """Small network from readings to all voltages, trained on year one with or without simulated new loads."""
        net, n, rng, one = self.net, self.net.n, self.rng, self.evenings[:365]
        start = rng.integers(0, 365 - 7, examples)                              # a week, then 30 random evening half hours
        t = np.hstack([np.stack([one[s:s + 7].ravel() for s in start]),
                       one.ravel()[rng.integers(0, one.size, (examples, times))]])
        if changes:                                                             # 0 to 1.5 MW, from constant to fully random over time
            level = 1 - rng.uniform(0, 1, (examples, 1)) * rng.uniform(0, 1, t.shape)
            size, bus = rng.uniform(0, 1.5, (examples, 1)) * level * SIZE, rng.integers(0, n, examples)
        y, z = [], []                                                           # targets (0.01 per unit from a typical day), readings
        for i in np.array_split(np.arange(examples), 50):
            extra, Z = 0, None
            if changes:                                                         # the line data may be wrong too
                extra = size[i][..., None] * np.eye(n)[bus[i]][:, None]
                Z = net.Z * np.exp(rng.normal(0, .1, n) + rng.normal(0, .05))
            v, read = self.readings(t[i], extra, meters, Z)
            y.append(100 * (v[:, WEEK:] - self.usual[self.slot[t[i][:, WEEK:]]])); z.append(read)
        x, y = self.features(t, np.concatenate(z), meters), np.concatenate(y)
        return MLPRegressor(hidden_layer_sizes=(256, 256), batch_size=512, learning_rate_init=2e-3, max_iter=40,
                            early_stopping=True, n_iter_no_change=6, random_state=self.seed
                            ).fit(x.reshape(-1, x.shape[-1]), y.reshape(-1, n))

    def test(self, count=3, cases=CASES[:1], placement="for change"):
        """Choose the meters, prepare the estimators and test them on every evening of year two after the first week."""
        self.rng = rng = np.random.default_rng(self.seed)
        net, n, times = self.net, self.net.n, self.evenings[365:].ravel()
        buses = np.unique(np.linspace(0, n - 1, PLACES).astype(int))
        meters = (list(rng.permutation(n)[:count]) if placement == "random" else
                  choose(net, self.change if placement == "for change" else self.last_year, count))
        networks = {"network, last year": self.train(meters, False), "network, prepared for change": self.train(meters, True)}
        rows = []
        for case in cases:
            Z = {"line data 20% off, line by line": net.Z * np.exp(rng.normal(0, .2, n)),
                 "all lines 10% longer than recorded": net.Z * 1.1}.get(case)
            size, counts = {"no new load": 0, "0.5 MW at one bus": SIZE / 2}.get(case, SIZE), defaultdict(list)
            for i in np.arange(len(buses))[:, None]:                            # one place at a time, to need less memory
                t = np.broadcast_to(times, (len(i), len(times)))
                v, z = self.readings(t, size * np.eye(n)[buses[i]][:, None], meters, Z)
                v, now, late = v[:, WEEK:], self.slot[t[:, WEEK:]], z[:, WEEK:]
                guess = {"standard, last year": standard(net, self.typical[now], self.last_year, meters, late),
                         "standard, prepared for change": standard(net, self.typical[now], self.change, meters, late)}
                for name, network in networks.items():
                    x = self.features(t, z, meters)
                    guess[name] = network.predict(x.reshape(-1, x.shape[-1])).reshape(v.shape) / 100 + self.usual[now]
                for name, g in guess.items():
                    low, alarm = v < LIMIT - BAND, g < LIMIT
                    parts = low & ~alarm, low, alarm & (v > LIMIT + BAND), alarm, (v - g) ** 2
                    counts[name].append([x.sum((1, 2)) for x in parts])
            for name, c in counts.items():
                missed, low, false, alarms, square = np.concatenate(c, 1)       # one number per place
                enough, tested = low >= 20, len(buses) * (len(times) - WEEK) * n
                rows.append((self.seed, placement, count, case, name, 100 * missed.sum() / max(low.sum(), 1),
                             100 * (missed[enough] / low[enough]).max(initial=0), 100 * false.sum() / max(alarms.sum(), 1),
                             1000 * np.sqrt(square.sum() / tested), int(low.sum()), 100 * low.sum() / tested))
        return rows


# ---------- all feeders ----------
def main(zip_path, folder, only=None):
    out = "one_feeder.csv" if only else "after_change_results.csv"
    part = out + ".part"
    columns = ["feeder", "seed", "placement", "meters", "case", "estimator",
               "missed", "worst place", "false", "error", "violations", "share low"]
    rows = pd.read_csv(part).values.tolist() if os.path.exists(part) else []
    use, solar = homes(zip_path)
    for name, net in feeders(folder).items():
        if name != (only or name) or name in {r[0] for r in rows}: continue
        print(name, "with", net.n, "buses", flush=True)
        for seed in SEEDS:
            trial = Trial(net, use, solar, seed)
            if seed == SEEDS[0]:                                                # all cases, places and numbers of meters
                results = trial.test(cases=CASES) + trial.test(1) + trial.test(8)
                results += trial.test(placement="for last year") + trial.test(placement="random")
            else: results = trial.test()                                        # the main test with other draws of homes
            rows += [(name, *r) for r in results]
        pd.DataFrame(rows, columns=columns).round(3).to_csv(part, index=False)
    os.replace(part, out)
    report(pd.read_csv(out))


def report(d):
    """Tables in per cent: mean over the feeders, after averaging each feeder over its seeds."""
    def show(title, x, by, column="missed"):
        t = x.groupby([by, "feeder", "estimator"], sort=False)[column].mean().groupby([by, "estimator"], sort=False).mean()
        print(f"\n{title}\n{t.unstack()[[e for e in ESTIMATORS if e in t.unstack()]].round(1).to_string()}")

    base, first = d[(d.placement == "for change") & (d.meters == 3)], d[d.seed == SEEDS[0]]
    main_test, one_draw = base[base.case == CASES[0]], first[first.case == CASES[0]]
    show("Low voltages missed, all draws", main_test, "case")
    show("False alarms, all draws", main_test, "case", "false")
    show("Missed with the new load in the worst place, all draws", main_test, "case", "worst place")
    show("Missed on each feeder, all draws", main_test.assign(name=main_test.feeder), "name")
    show("Low voltages missed, first draw", base[base.seed == SEEDS[0]], "case")
    show("Missed by placement of the meters", one_draw[one_draw.meters == 3], "placement")
    show("Missed by number of meters", one_draw[one_draw.placement == "for change"].sort_values("meters"), "meters")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main(*sys.argv[1:])
