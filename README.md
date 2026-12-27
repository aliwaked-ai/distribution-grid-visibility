# Can an operator still see the weak buses of a feeder after its loads change?

An operator with a few voltage meters on a feeder estimates the other voltages with the help of last year's load data. This test asks what happens to that estimate when a new load appears, and whether the estimator can be prepared for it.

It uses eleven feeders of the UK generic 11 kV networks (82 to 295 buses), half-hourly loads of 299 real homes, a power reading at the substation and three voltage meters per feeder. The three-page write-up is in [note.pdf](note.pdf).

**Short answer:** after a new 1 MW load, a standard state estimator set up with last year's data missed 15.9% of the low voltages, and a small neural network trained on last year's data missed 13.2%. The same network missed 1.3% when it was trained on simulations in which a load appears at a random bus. One extra term in the standard estimator brought it to 3.1%.

![Low voltages missed on each feeder](missed_by_feeder.png)

*Three meters, mean of three random draws of homes. OH is overhead line, UG underground cable.*

## Results

Low voltages missed, in per cent, mean of eleven feeders:

| What happens in year two | Standard, last year | Standard, prepared | Network, last year | Network, prepared |
|---|---|---|---|---|
| New load of 1 MW at one bus | 15.9 | 3.1 | 13.2 | **1.3** |
| No new load | 1.7 | 0.8 | 0.0 | 0.0 |
| 0.5 MW at one bus | 7.5 | 1.6 | 5.5 | 0.5 |
| 0.5 MW at each of two buses | 9.8 | 1.7 | 7.8 | 0.8 |
| 1 MW spread over ten nearby buses | 14.2 | 1.9 | 11.6 | 0.4 |
| 0 to 1 MW, random every half hour | 9.8 | 2.0 | 7.4 | 1.2 |
| 1 MW, line records wrong by about 20% | 18.6 | 4.0 | 15.9 | 2.0 |
| 1 MW, all lines 10% longer than recorded | 29.2 | 4.4 | 24.2 | 1.4 |
| 1 MW, meters 2.5 times noisier | 16.0 | 6.8 | 13.6 | 1.9 |

- Preparing the estimator helped on every feeder, for both estimators.
- One meter with a prepared estimator (5.8% and 2.7% missed) did better than eight meters with last year's data (12.6% and 9.2%).
- The prepared network is not perfect. On one feeder with few low voltages it missed 8.0%, and with the new load in the worst place of a feeder it missed 9.1% on average.
- Without the average of the past week as an input, the prepared network missed 2.6%.

![Low voltages missed against the number of meters](missed_by_meters.png)

False alarms, voltage errors and the results of every run are in `after_change_results.csv`.

## Method

- **Data:** year one (July 2011 to June 2012) is for learning, year two for testing. Eight random homes give each bus its shape over time. The yearly peak of each feeder equals the load in the network data. The lower voltage limit, 0.97 per unit, also comes from the network data.
- **New load:** 1 MW from 17:00 to 23:00, placed at 40 buses of each feeder, one at a time.
- **Standard estimator:** weighted least squares with the AC power flow. The covariance of last year's loads decides which loads are corrected. "Prepared" adds the covariance of one new load that is equally likely at every bus.
- **Neural network:** two layers of 256 units. It sees how far each reading is from a typical day, now and on average over the past seven evenings, and gives the voltage of every bus. "Prepared" means trained on simulations of year one with a load of 0 to 1.5 MW at a random bus and line impedances changed by about 10%.
- **Meters:** chosen one at a time, each time the bus that leaves the smallest total error.
- **Missed:** a bus is below the limit and the estimate says it is not. True voltages within 0.002 per unit of the limit are not counted.

## Run it

```
pip install -r requirements.txt
git clone https://github.com/sedg/ukgds
python after_change.py path/to/Ausgrid_solar_home_data.zip ukgds "OHa 2"
python after_change.py path/to/Ausgrid_solar_home_data.zip ukgds
python figures.py
```

The third line runs one feeder in about ten minutes. The fourth runs all eleven in two to three hours, needs about 1.5 GB of free memory and writes `after_change_results.csv`. If it stops, the same line goes on with the next feeder. The full run was repeated on a second computer (Windows instead of Linux), see `after_change_results_windows.csv`. 1,719 of the 1,749 rows are identical. The other 30 belong to the test with the load spread over ten nearby buses, on two feeders. Some buses there are equally near and were picked in another order. The share of missed voltages differs by at most 0.3 percentage points in these rows.

`check_power_flow.py` compares the power flow with pandapower. The largest difference on the eleven feeders is below 0.000000001 per unit.

The data are not included. The script expects the zip archive that contains `Solar home 2011-2012.csv` and `Solar home 2012-2013.csv`.

## What changed along the way

- `first_test/` holds the first version, on the IEEE 33-bus feeder without a substation reading. There the position of the meters seemed to matter most.
- The first prepared network was trained with loads of constant size and exact line data. It failed when the line records were wrong, so both are now varied in training.
- These choices were made with other draws of homes than the ones reported.

## Limits

- Simulation with balanced, radial feeders and a fixed substation voltage. Line losses are left out of the substation reading.
- The operator knows last year's load at every bus.
- No meter fails or gives a false reading. Overloaded lines are not tested.
- An operator would normally know about a single 1 MW connection. The test stands for growth that is not in the records yet.
- Training on simulated conditions is not a new idea. See the related work.

## Related work

- Singh, Pal and Vinter (2009) choose meter positions that keep voltage and angle errors small on a 95-bus network. [doi:10.1109/TPWRS.2009.2016457](https://doi.org/10.1109/TPWRS.2009.2016457)
- Mestav, Luengo-Rozas and Tong (2019) train a neural network for state estimation on power flow samples drawn from load statistics. [doi:10.1109/TPWRS.2019.2919157](https://doi.org/10.1109/TPWRS.2019.2919157)
- Pertl et al. (2018) test a neural voltage estimator on two real feeders and find that it needs retraining every 10 to 20 days. [doi:10.1016/j.epsr.2017.08.016](https://doi.org/10.1016/j.epsr.2017.08.016)

The full list is in the note.

## Credits

Networks: United Kingdom Generic Distribution System, Centre for Sustainable Electricity and Distributed Generation, from the copy at [sedg/ukgds](https://github.com/sedg/ukgds). Household data: Ausgrid, *Solar home electricity data*, CC BY 3.0 AU, from an archive copy by Pierre Haessig.

The code and the text were written with AI assistance (Claude).
