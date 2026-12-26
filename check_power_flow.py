"""Compare the voltages of after_change.py with pandapower on all eleven feeders, with and without a new 1 MW load.

Run: python check_power_flow.py path/to/ukgds      Needs pandapower on top of the other packages.
"""
import sys
import numpy as np, pandapower as pp
import after_change as ac

rng = np.random.default_rng(0)
for name, g in ac.feeders(sys.argv[1]).items():
    for extra in (0, 1 + .2j):
        S = g.P + 1j * g.Q; S[rng.integers(g.n)] += extra
        net = pp.create_empty_network(sn_mva=1); start = pp.create_bus(net, 11.); pp.create_ext_grid(net, start); bus = [pp.create_bus(net, 11.) for _ in range(g.n)]
        for i, u in enumerate(g.up):                                                        # 11 kV and 1 MVA: 121 ohm per unit
            pp.create_line_from_parameters(net, start if u < 0 else bus[u], bus[i], 1., g.Z[i].real * 121, g.Z[i].imag * 121, 0., 10.); pp.create_load(net, bus[i], S[i].real, S[i].imag)
        pp.runpp(net, tolerance_mva=1e-9, numba=False)
        print(f"{name:9s} new load {abs(extra) > 0!s:5s}   largest difference {np.abs(net.res_bus.vm_pu.to_numpy()[1:] - ac.voltages(g, S[None])[0]).max():.0e} per unit")
