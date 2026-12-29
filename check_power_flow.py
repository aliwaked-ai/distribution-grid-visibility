"""Compare the voltages of after_change.py with pandapower on all eleven feeders, with and without a new load.

Run: python check_power_flow.py ukgds      Needs pandapower on top of the other packages.
"""
import sys

import numpy as np
import pandapower as pp

import after_change as ac

rng = np.random.default_rng(0)
for name, net in ac.feeders(sys.argv[1]).items():
    for extra in (0, ac.SIZE):
        S = net.P + 1j * net.Q
        S[rng.integers(net.n)] += extra
        grid = pp.create_empty_network(sn_mva=1)
        substation = pp.create_bus(grid, 11.)
        pp.create_ext_grid(grid, substation)
        bus = [pp.create_bus(grid, 11.) for _ in range(net.n)]
        for i, u in enumerate(net.up):
            z = net.Z[i] * 121                              # 11 kV and 1 MVA: 121 ohm per unit
            pp.create_line_from_parameters(grid, substation if u < 0 else bus[u], bus[i], 1., z.real, z.imag, 0., 10.)
            pp.create_load(grid, bus[i], S[i].real, S[i].imag)
        pp.runpp(grid, tolerance_mva=1e-9, numba=False)
        gap = np.abs(grid.res_bus.vm_pu.to_numpy()[1:] - ac.voltages(net, S)).max()
        print(f"{name:9s} new load {extra != 0!s:5s}   largest difference {gap:.0e} per unit")
