# Which few meters keep showing the weak buses of a feeder?

*First version of the test, on one 33-bus feeder and without a substation reading. The main study is one folder up.*

A distribution feeder rarely has a voltage meter at every bus. If you can afford three, where should they go so that you still see every voltage violation, also after a large new load is connected?

This is a small exploratory test on the IEEE 33-bus feeder with real load and solar data.

**Short answer:** three meters chosen to fit last year's loads and three meters chosen with a possible new load in mind did equally well in a normal second year. Each missed 7.4% of the violations. After a new 1 MW evening load, the first set missed up to 17% depending on where the load was connected, and the second set up to 7.5%.

![Share of voltage violations missed against the bus where the new load is connected](meter_placement.png)

*Points are means over ten random feeders. Bars run from the lowest to the highest feeder. Both sets use the same estimator, so only the meter positions differ.*

The meters chosen for last year all sit near the ends of the two long branches (for example buses 16, 17 and 33), because that is where last year's voltage varied most. They see little of a new load in the middle of the main line, around bus 9. The other set is at buses 9, 16 and 30.

## Results

A violation is one bus outside 0.94 to 1.06 per unit in one half hour. All values are per cent.

| Three meters | Missed, normal year | Missed, new load (average place) | Missed, new load (worst place) | False alarms, new load |
|---|---|---|---|---|
| Random (mean of 5 draws) | 12.6 | 11.6 | 23.8 | 12.0 |
| At the ends of three branches | 6.9 | 6.8 | 18.8 | 5.7 |
| Chosen for last year | 6.7 | 6.4 | 16.0 | 12.2 |
| Chosen for last year, estimator allows for change | 7.4 | 6.4 | 16.8 | 5.3 |
| **Chosen for change** | 7.4 | 4.0 | 7.5 | 4.9 |

- In all ten feeders the set chosen for change missed less in the worst place, by 6.9 to 11.1 percentage points.
- With two meters it also missed less after the change (9.6% against 17.3% in the worst place), but it was worse in the normal year (10.1% against 8.3%) and gave twice as many false alarms.
- A fourth meter added almost nothing to the set chosen for change. Eight meters still missed 6.7% in the worst place.

The meters were always chosen for a 1 MW load. The size does not have to be right, but it matters (worst place, three meters, same estimator):

| | Chosen for last year | Chosen for change |
|---|---|---|
| New load is 0.5 MW | 10.9 | 9.3 |
| New load is 1 MW | 16.8 | 7.5 |
| New load is 2 MW | 18.7 | 12.5 |
| 1 MW, meters 2.5 times noisier | 21.1 | 15.7 |

For the 0.5 MW load the difference is small and is not there in every feeder.

## Method

- **Data:** half-hourly load and rooftop solar of 299 Ausgrid homes with complete records, July 2011 to June 2013. Eight random homes give each bus its shape over time. The load is scaled to the published size of the feeder with a peak 10% higher, and solar per home is 2.7 times what these homes had.
- **Voltages:** AC power flow by repeated sweeps along the feeder. For the published loads it gives 0.9131 per unit at bus 18, as in the literature.
- **Estimate:** the average voltage for that time of day, corrected by the best linear estimate from the metered buses. It uses only the network sensitivities and the bus loads of year one, no voltage history.
- **Choosing meters:** one at a time, each time the bus that leaves the smallest total error. "For change" adds the voltage drop of one new load, equally likely at every bus, to the variation of last year.
- **Test:** year two. The new load runs from 17:00 to 23:00 every day and is connected at one bus at a time, at all 32 buses.

## Run it

```
pip install -r ../requirements.txt
python meter_placement.py path/to/Ausgrid_solar_home_data.zip
```

It takes one to three minutes. The load size, the meter noise and the number of feeders are at the top of the script.

The data are not included. The script expects the zip archive that contains `Solar home 2011-2012.csv` and `Solar home 2012-2013.csv`.

## Limits

- One balanced feeder in simulation. Line currents, unbalance, missing readings and wrong readings are not tested.
- The estimator knows the exact network model and the average load of every bus in year one.
- Load and solar were scaled so that about 5% of half hours have a bus below the limit and about 5% have one above it.
- In a first version without a new load, all sensible ways of choosing meters did about the same. The new load was added after that.
- Choosing one meter at a time is not guaranteed to give the best set.

## Related work

- Singh, Pal and Vinter (2009) place meters one after another to keep voltage and angle errors small across a 95-bus distribution network. [doi:10.1109/TPWRS.2009.2016457](https://doi.org/10.1109/TPWRS.2009.2016457)
- Schoene et al. (2020) judge state estimators by how often they get a voltage or loading limit wrong, on six real circuits. [doi:10.1109/OAJPE.2020.2989697](https://doi.org/10.1109/OAJPE.2020.2989697)
- Shabanzadeh et al. (2022) review meter placement for distribution networks. [doi:10.1049/rpg2.12570](https://doi.org/10.1049/rpg2.12570)
- Baran and Wu (1989) published the 33-bus feeder. [doi:10.1109/61.25627](https://doi.org/10.1109/61.25627)

## Credits

Data: Ausgrid, *Solar home electricity data*, CC BY 3.0 AU, from an archive copy by Pierre Haessig.

The code was written with AI assistance (Claude).
