"""How far can a feeder's voltage readings be compressed before an operator misses a low voltage?

Every bus has a voltage meter. Each day's readings are compressed, sent and rebuilt, and the rebuilt voltages are
compared with the limit. A new 1 MW load that is not in last year's data runs from 17:00 to 23:00.
Networks, loads, meters and limits come from after_change.py.

Run:   python compression.py Ausgrid_solar_home_data.zip ukgds            all feeders, about a quarter of an hour
       python compression.py Ausgrid_solar_home_data.zip ukgds "OHa 2"    one feeder
"""
import sys

import numpy as np
import pandas as pd

import after_change as ac

PATTERNS = 1, 2, 3, 4, 6, 10        # daily patterns (singular values) that are kept
STEPS = 2, 4, 8                     # half hours between two readings, when fewer readings are sent
EVENING = slice(34, 46)             # half hours from 17:00 to 23:00


def study(net, use, solar, seed, error):
    """error "random": every reading has a new error. "offset": every meter has one error that never changes."""
    trial, n, rng = ac.Trial(net, use, solar, seed), net.n, np.random.default_rng(seed)
    meters = ac.choose(net, trial.change, 3)
    t = np.arange(ac.YEAR + 7 * 48, len(trial.S)).reshape(-1, 48)               # [day, half hour] of year two after the first week
    u, mean, totals = trial.usual[trial.slot[t]], trial.typical[trial.slot[t[:, EVENING]]], {}

    def score(method, sent, g):
        """Count the low voltages that the rebuilt evening voltages g miss."""
        low, alarm = v < ac.LIMIT - ac.BAND, g < ac.LIMIT
        counts = ((low & ~alarm).sum(), low.sum(), (alarm & (v > ac.LIMIT + ac.BAND)).sum(), alarm.sum(),
                  np.abs(g / e - 1).mean())
        totals[method, sent] = totals.get((method, sent), 0) + np.array(counts)

    buses = np.unique(np.linspace(0, n - 1, ac.PLACES).astype(int))
    for bus in buses:
        S = trial.S[t]
        S[:, EVENING, bus] += ac.SIZE
        v = ac.voltages(net, S)
        z = v + ac.METER * rng.normal(size=v.shape if error == "random" else n)
        v, e = v[:, EVENING], z[:, EVENING]                                     # true voltages and readings in the evening
        score("every reading", 48 * n, e)
        for name, base in ("SVD", np.zeros_like(u)), ("SVD of the change from a typical day", u):
            D = z - base                                                        # one matrix per day, [half hour, bus]
            U = np.linalg.eigh(D @ D.transpose(0, 2, 1))[1][..., ::-1]          # its left singular vectors, largest first
            for r in PATTERNS:                                                  # r values per bus and half hour, and r singular values
                score(name, r * (n + 48 + 1), U[:, EVENING, :r] @ (U[..., :r].transpose(0, 2, 1) @ D) + base[:, EVENING])
        for k in STEPS:                                                         # straight lines between the readings that are sent
            a, last = np.arange(48) / k, 48 // k - 1
            i = np.minimum(a.astype(int), last); j = np.minimum(i + 1, last); w = (a - i)[:, None]
            score("fewer readings", 48 // k * n, (z[:, i * k] * (1 - w) + z[:, j * k] * w)[:, EVENING])
        head = [x.sum(-1, keepdims=True) + ac.HEAD * net.P.sum() * rng.normal(size=(len(t), 12, 1))
                for x in (S.real[:, EVENING], S.imag[:, EVENING])]
        three = np.concatenate([e[..., meters], *head], -1)
        score("three meters and an estimator", 48 * 5, ac.standard(net, mean, trial.change, meters, three))
    return [(*key, 48 * n / key[1], 100 * missed / low, 100 * false / max(alarms, 1), 100 * rebuild / len(buses), low)
            for key, (missed, low, false, alarms, rebuild) in totals.items()]


def main(zip_path, folder, only=None):
    (use, solar), rows = ac.homes(zip_path), []
    columns = ["feeder", "buses", "meter error", "method", "numbers sent per day",
               "ratio", "missed", "false", "rebuild error", "low"]
    for name, net in ac.feeders(folder).items():
        if name != (only or name): continue
        rows += [(name, net.n, error, *r) for error in ("random", "offset") for r in study(net, use, solar, ac.SEEDS[0], error)]
        print(name, "done", flush=True)
        d = pd.DataFrame(rows, columns=columns).round(4)
        d.to_csv("one_feeder_compression.csv" if only else "compression_results.csv", index=False)
    d["setting"] = d.groupby(["feeder", "meter error", "method"]).cumcount() + 1      # position in PATTERNS or STEPS
    table = d.groupby(["meter error", "method", "setting"], sort=False)[["ratio", "missed", "false", "rebuild error"]]
    print(table.mean().round(2).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
