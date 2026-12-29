# Can an operator still see the weak buses of a feeder after its loads change?

An operator with a few voltage meters on a feeder estimates the other voltages with the help of last year's load data. The first test asks what happens to that estimate when a new load appears, and whether the estimator can be prepared for it. The second test puts a meter at every bus and asks how far the daily readings can be compressed before a low voltage is missed.

Both use eleven feeders of the UK generic 11 kV networks (82 to 295 buses) with half-hourly loads of 299 real homes. The three-page write-up is in [note.pdf](note.pdf).

**Short answer**

- After a new 1 MW load, a standard state estimator with three voltage meters, set up with last year's data, missed 23.6% of the low voltages. A small neural network trained on last year's data missed 20.3%.
- The same network missed 2.6% when it was trained on simulations in which a load appears at a random bus. One extra term in the standard estimator brought it to 5.8%.
- With a meter at every bus, a singular value decomposition made the daily readings about 12 times smaller without missing more low voltages. At 36 times, 42% were missed.

![Low voltages missed on each feeder](missed_by_feeder.png)

*Three meters, mean of three random draws of homes. OH is overhead line, UG underground cable.*

## Results with three meters

Low voltages missed, in per cent, mean of eleven feeders:

| What happens in year two | Standard, last year | Standard, prepared | Network, last year | Network, prepared |
|---|---|---|---|---|
| **New load of 1 MW at one bus, three draws of homes** | 23.6 | 5.8 | 20.3 | **2.6** |
| The same, first draw of homes only | 23.3 | 5.6 | 20.2 | 2.2 |
| No new load | 2.2 | 0.8 | 0.0 | 0.1 |
| 0.5 MW at one bus | 11.2 | 2.7 | 8.6 | 0.9 |
| 1 MW, line records wrong by about 20% | 31.1 | 5.7 | 27.8 | 1.8 |
| 1 MW, all lines 10% longer than recorded | 37.6 | 6.1 | 33.4 | 1.8 |

The rows below the first use one draw of homes.

- Preparing the estimator helped on every feeder, for both estimators, and the prepared network missed the fewest low voltages on every feeder.
- One meter with a prepared estimator (10.4% and 5.3% missed) did better than eight meters with last year's data (19.8% and 14.8%).
- Once the network is prepared, it helps to choose the meters for new loads: 2.2% missed, against 4.1% with meters chosen for last year's loads or placed at random.
- The prepared network is not good everywhere. On ten feeders it missed at most 1.7%, but on feeder OHb 3, where few voltages are low, it missed 22.1%. With the new load in the worst place of a feeder it missed 15.3% on average.

![Low voltages missed against the number of meters](missed_by_meters.png)

False alarms, voltage errors and the results of every run are in `after_change_results.csv`.

## Results of the compression test

| Readings sent per day | Missed, fixed error of each meter | Missed, new error in each reading |
|---|---|---|
| All | 2.4 | 2.5 |
| About 12 times fewer numbers (3 patterns) | 2.4 | 0.05 |
| About 18 times (2 patterns) | 2.8 | 0.15 |
| About 36 times (1 pattern) | 42 | 42 |
| One reading per hour | 5.1 | 4.4 |

- Compression filters out errors that change from reading to reading. It cannot filter a meter that always reads too high or too low, so the first column is the safer one to use.
- The accuracy of the rebuilt data hides the damage at 36 times. The mean error is then only 0.35% to 0.39%.
- Subtracting the typical day before compressing helps at 36 times (4.1% missed with fixed errors).

![Low voltages missed against compression](compression.png)

## Method

- **Data:** year one (July 2011 to June 2012) is for learning, year two for testing. Eight random homes give each bus its shape over time. The yearly peak of each feeder equals the load in the network data. The lower voltage limit, 0.97 per unit, also comes from the network data.
- **New load:** 1 MW from 17:00 to 23:00, placed at 40 buses of each feeder, one at a time. All 359 evenings after the first week of year two are tested.
- **Readings:** the substation power (error 1% of the feeder load) and three voltage meters (error 0.002 per unit), every half hour.
- **Standard estimator:** weighted least squares with the AC power flow. The covariance of last year's loads decides which loads are corrected. "Prepared" adds the covariance of one new load that is equally likely at every bus.
- **Neural network:** two layers of 256 units. It sees how far each reading is from a typical day, now and on average over the first week with the new load, and gives the voltage of every bus. "Prepared" means trained on simulations of year one with a load of 0 to 1.5 MW at a random bus and line impedances changed by about 10%.
- **Meters:** chosen one at a time, each time the bus that leaves the smallest total error.
- **Missed:** a bus is below the limit and the estimate says it is not. True voltages within 0.002 per unit of the limit are not counted.
- **Compression:** the readings of one day (48 half hours by all buses) are stored as a few singular values and vectors, then rebuilt.

## Run it

```
pip install -r requirements.txt
git clone https://github.com/sedg/ukgds
python compression.py path/to/Ausgrid_solar_home_data.zip ukgds
python after_change.py path/to/Ausgrid_solar_home_data.zip ukgds
python figures.py
```

The first test takes one to two hours and the compression test about a quarter of an hour. Both need about 1.2 GB of free memory. Add a feeder name, such as `"OHa 2"`, to run only one. If `after_change.py` stops, the same line goes on with the next feeder.

`check_power_flow.py` compares the power flow with pandapower. The largest difference on the eleven feeders is below 0.000000001 per unit.

The data are not included. The script expects the zip archive that contains `Solar home 2011-2012.csv` and `Solar home 2012-2013.csv`.

## What changed along the way

- **30 evenings were too few.** The first version tested 30 evenings for each place and reported 15.9, 3.1, 13.2 and 1.3% missed. On feeder OHb 3 one of those evenings held 73% of all low voltages in the sample. This version tests every evening. It leaves out four of the earlier stress tests, which are in the git history.
- `first_test/` holds the first version, on the IEEE 33-bus feeder without a substation reading. There the position of the meters seemed to matter most.
- The first prepared network was trained with loads of constant size and exact line data. It failed when the line records were wrong, so both are now varied in training.
- These choices were made with other draws of homes than the ones reported.

## Limits

- Simulation with balanced, radial feeders and a fixed substation voltage. Line losses are left out of the substation reading.
- The operator knows last year's load at every bus.
- No meter fails or gives a false reading. Overloaded lines are not tested.
- An operator would normally know about a single 1 MW connection. The test stands for growth that is not in the records yet.
- The compression test needs a meter at every bus and works on a finished day, not live.
- Training on simulated conditions is not a new idea. See the related work.

## Related work

- Singh, Pal and Vinter (2009) choose meter positions that keep voltage and angle errors small on a 95-bus network. [doi:10.1109/TPWRS.2009.2016457](https://doi.org/10.1109/TPWRS.2009.2016457)
- De Souza, Assis and Pal (2017) compress smart meter data with a singular value decomposition and measure how accurately it is rebuilt. [doi:10.1109/TSG.2015.2456979](https://doi.org/10.1109/TSG.2015.2456979)
- Mestav, Luengo-Rozas and Tong (2019) train a neural network for state estimation on power flow samples drawn from load statistics. [doi:10.1109/TPWRS.2019.2919157](https://doi.org/10.1109/TPWRS.2019.2919157)
- Pertl et al. (2018) test a neural voltage estimator on two real feeders and find that it needs retraining every 10 to 20 days. [doi:10.1016/j.epsr.2017.08.016](https://doi.org/10.1016/j.epsr.2017.08.016)

The full list is in the note.

## Credits

Networks: United Kingdom Generic Distribution System, Centre for Sustainable Electricity and Distributed Generation, from the copy at [sedg/ukgds](https://github.com/sedg/ukgds). Household data: Ausgrid, *Solar home electricity data*, CC BY 3.0 AU, from an archive copy by Pierre Haessig.

The code and the text were written with AI assistance (Claude).
