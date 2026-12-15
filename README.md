# Supply shortfalls after day-ahead unit commitment

[Source code](src/) · [Results](results/) · [Daily reserve comparison](results/highs/reserve_level/evidence/paired_reserve_days.csv) · [Reproduction guide](README.txt) · [Download full replication archive](https://raw.githubusercontent.com/zhengyidandawn/uc-supply-shortfalls/main/Reproducibility_Materials.zip)

Which historical operating days account for the most unserved energy after generators have been scheduled? This repository accompanies *Assessing supply shortfalls after day-ahead unit commitment: Net load forecast errors versus ramps*.

The study compares net load forecast errors, unanticipated upward ramps and observed upward ramps on the same commitment schedule. Each indicator selects 28 of 276 operating days on the 73-bus RTS-GMLC system. The percentages below measure the share of total energy not supplied (ENS) on the selected dates. Selection uses realized net load, so the comparison evaluates retrospective screening.

| Headroom reference and fleet condition | Forecast error | Unanticipated ramp | Observed ramp |
| --- | ---: | ---: | ---: |
| Daily target, intact fleet | 96.2% | 45.3% | 22.4% |
| Hourly scheduled headroom, intact fleet | 99.8% | 43.8% | 16.4% |
| Hourly scheduled headroom, persistent outages | 65.5% | 35.0% | 13.2% |

The last row pools ENS across 384 matched histories of generator failures and repairs. Ranking by expected deficit using unit ratings captures 71.53% of pooled ENS. A zero-outage calculation with spare margin breaking ties covers 70.7%. Accounting for startup and shutdown limits raises the share to 71.89%, a gain of 0.36 percentage points. On the base schedule these limits reduce the mean absolute error in estimating daily expected ENS from 25.64 to 11.73 MWh (54%).

## Transfer to an adapted IEEE 30-bus system

[Inputs and results](results/highs/reserve_level/transfer/) · [Paired comparisons](results/highs/reserve_level/transfer/comparisons.csv) · [Independent replay](results/highs/reserve_level/transfer/replay.csv) · [Serial times](results/highs/reserve_level/transfer/serial.csv) · [Reserve choices](results/highs/reserve_level/transfer/choice.csv)

The second study uses hourly German demand and renewable profiles for 2017–2019 on an adapted IEEE 30-bus network. The same three reserve multipliers and 10% review fraction apply in every year. The original RTS indicators are evaluated on all three years. We developed the joint transmission bounds on 2018–2019 and held out the 2017 reliability outcomes. The 2017 peak demand had already served as a scaling factor. The [original protocol](src/transfer_protocol.txt) and [subsequent holdout specification](src/transfer_holdout.txt) describe these two stages.

- At published branch ratings, forecast errors retain more ENS than observed ramps in 16 of 18 comparisons with failures. Four paired 30-day block intervals favor the error ranking. The large reduction in estimation error from startup and shutdown limits on the RTS depends on the fleet. See the [endpoint decomposition](results/highs/reserve_level/transfer/rts_attribution.csv) and [sampling check](results/highs/reserve_level/transfer/precision.csv).
- [Joint transmission constraints](src/transfer_bounds.py) provide an hourly lower bound. [Window replay](src/transfer_windows.py) replaces the estimated loss on 37 selected dates after a one-day warm-up. Each run regenerates failures and repairs. Fixed calendar lists and lists selected per simulated history use different information.
- For the nine held-out cases, the combined serial time for network replay fell from 368.03 to 65.19 seconds using lists by history. The largest relative error in mean annual ENS was 2.893%. Timing includes screening and warm-up and excludes the previously computed commitments. Single-area dispatch was faster and accurate at typical loading. Halving branch ratings during API replay exposed substantial congestion losses.
- [Window selection](results/highs/reserve_level/transfer/selection_gain.csv) removed 82.9–92.4% of the gap between the network bound and full ENS at published ratings and 10.5–19.8% under stress. Correcting 37 uniformly sampled days exactly would remove 10.1% in expectation. The [calculation](src/transfer_selection_gain.py) uses matched histories and reports separate errors for mean annual energy and individual histories.
- Full and selective network replay selected the same multiplier at all seven interruption prices. The [premium sensitivity](src/transfer_controls.py) also compares the prices at which those choices change. Operating expenditure is taken from the intact commitment trajectories.

The [reproduction guide](README.txt) gives the full workflow in Section 5. The individual scripts, daily summaries, schedules, reference runs and reduced studies are also available directly on the default branch. Use the complete archive for the underlying RTS inputs.

## Reserve requirements on the same dates

The [daily comparison](results/highs/reserve_level/evidence/paired_reserve_days.csv) pairs the rolling targets at 1.4 and 1.7 times the forecast ramp by calendar date. It uses the [sequential schedules](results/highs/reserve_level/full/reserve_level_daily.csv). Each policy carries its own unit states forward. A shortfall day has at least one hour with more than 0.01 MWh of unserved energy.

| Final scheduling gaps | Dates | Shortfall days at 1.4 | Shortfall days at 1.7 | ENS reduction (MWh/day) | Extra operating cost (USD/day) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All dates | 276 | 8 | 2 | 5.24 | 68,765 |
| Both at most 1% | 217 | 7 | 2 | 6.49 | 56,277 |
| At least one above 1% | 59 | 1 | 0 | 0.66 | 114,697 |

On 9 May 2020 the lower target left 38.77 MWh unserved. The higher target met demand but had a final gap of 1.6592%, so this date falls outside the 217-day subset. For the [paired intervals](results/highs/reserve_level/evidence/direct.csv), select `rolling_x170` minus `rolling_x140` and `sample=within_gap`. The table reports the reduction in ENS as a positive quantity.

## One-day comparisons from common initial states

The three one-day policies meet a 1% relative scheduling objective gap on all 276 dates. We extended the search on the 188 cases above target while holding dates, initial unit states, forecasts and requests fixed. The [case records](results/highs/reserve_level/evidence/common_accuracy.csv) preserve both sets of bounds and outcomes. The [dispatch check](src/verify_common_dispatch.py) rebuilds initial states and verifies all newly selected commitments on the original network.

| Original date group | Dates | Wind minus historical target (MW) | Operating cost before (USD/day) | Operating cost after (USD/day) | ENS after (MWh/day) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All three met the gap | 176 | −166 | −9,541 | −9,541 | −4.77 |
| At least one above the gap | 100 | +260 | +117,313 | +117,075 | −34.19 |
| All dates | 276 | −12 | +36,420 | +36,334 | −15.43 |

Each entry compares the wind-conditioned rule with the historical rule. See the [paired intervals](results/highs/reserve_level/evidence/common_strata.csv) and the [breakdown by request and shortfall occurrence](results/highs/reserve_level/evidence/common_channels.csv). The 1% gap concerns the forecast scheduling objective. Realized costs and ENS come from the subsequent hourly dispatches.

The [policy selection frequencies](results/highs/reserve_level/full/reserve_level_decisions.csv) and [period comparison](results/highs/reserve_level/evidence/temporal.csv) use the same [seven prices](src/decision_prices.py) from 1,000 to 100,000 USD/MWh. At 2,500 USD/MWh the least-cost multiplier is 1.4, just above the [switching price](results/highs/reserve_level/evidence/breakpoints.csv) of 2,399 USD/MWh for the increase from 1.2 to 1.4.

## Historical screening and forecast evaluation

- [Historical day selection](results/highs/reserve_level/evidence/family_capture.csv) includes high net load hours, residual load severity, renewable drought mass, eight functional depths, changes in adequacy and physical capacity comparisons. [The guide](README.txt) gives the source papers, adaptations and separate event counts.
- [Hourly production limits](results/highs/reserve_level/evidence/transition_validation.csv) cover 27 schedules. [Outage estimates](results/highs/reserve_level/evidence/outage_approximation.csv) and [paired comparisons](results/highs/reserve_level/evidence/availability_ablation.csv) distinguish the effects of unit availability, tie breaking and transition limits.
- [US origin counts](results/origin_flow.csv) reconcile 343,733 rolling records with 14,396 initialization records, 185 waiting records and 329,152 scored records. [Threshold checks](results/highs/reserve_level/evidence/warning_results.csv) report prospective warnings separately from retrospective rankings.

## Reproduce the comparison

1. Download **[Reproducibility_Materials.zip](https://raw.githubusercontent.com/zhengyidandawn/uc-supply-shortfalls/main/Reproducibility_Materials.zip)**. It contains the scripts, input series, unit schedules, failure histories and derived results.
2. Compare the ZIP's SHA-256 digest with [the checksum](Reproducibility_Materials.zip.sha256). Extract it with `python -m zipfile -e Reproducibility_Materials.zip study` or 7-Zip for ZIP-LZMA support. The enclosed `SHA256SUMS.txt` lists checksums for every other file in the archive.
3. Use Python 3.12 in a fresh environment. From the extracted folder, run the following commands to recompute the three hourly headroom tables from the saved schedules.

```text
python -m pip install -r requirements.txt
python src/compare_hourly_headroom.py
```

For offline analysis and the twelve figures, follow Sections 2 and 5 of [README.txt](README.txt). Sections 4 and 5 describe fresh optimization in a separate directory. The archived schedules allow the analysis to be repeated independently of differences in solver timing.

## Explore the results

| Question | Files |
| --- | --- |
| How does the choice of headroom reference affect the rankings? | [Daily and hourly comparisons](results/highs/reserve_level/evidence/hourly_headroom.csv) · [Ranking methods](src/compare_hourly_headroom.py) |
| How sensitive are the results to particular dates? | [Rolling 30-day exclusions](results/highs/reserve_level/evidence/hourly_headroom_delete.csv) · [Alternative screening rules](results/highs/reserve_level/evidence/screen_capture.csv) |
| How do generator outages affect the rankings? | [Failure histories, pooled results](results/highs/reserve_level/evidence/hourly_headroom_failures.csv) · [Capacity comparison](results/highs/reserve_level/evidence/capacity_comparison.csv) |
| How does changing the commitment affect reliability and cost? | [Common initial states](results/highs/reserve_level/evidence/common_differences.csv) · [Decisions across periods](results/highs/reserve_level/evidence/temporal.csv) |

In `hourly_headroom.csv`, select `case=full`, `scale=1.0` and `sample=all` for the first two rows of the comparison. In `hourly_headroom_failures.csv`, `scale=100` denotes the same base requirement. The `low` and `high` columns there refer to differences from the forecast error indicator in percentage points.

## Data sources and attribution

- [RTS-GMLC](https://github.com/GridMod/RTS-GMLC/tree/3ece0d3725c844056132393ee252b3083dd4eab4) is credited to DOE/NREL/ALLIANCE. The archive includes the original use notice in `data/raw/rts_gmlc/source/README.md`. Retain the complete notice with copies of the data.
- The US analysis uses derived time series from the [US Energy Information Administration](https://www.eia.gov/opendata/) and [NOAA Global Hourly](https://www.ncei.noaa.gov/access/services/data/v1).
- German and Austrian electricity data are adapted from [Bundesnetzagentur | SMARD.de](https://www.smard.de/en/downloadcenter/download-market-data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing includes time alignment, differencing, aggregation and scaling to reference bus demands.
- The second network uses the IEEE PES Task Force [PGLib-OPF v23.07](https://github.com/power-grid-lib/pglib-opf/tree/v23.07) 30-bus cases derived from Richard D. Christie, University of Washington Power Systems Test Case Archive, 1999, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We adapt the data to linear power flow and test reduced line limits. Thermal units use the [UnitCommitment.jl 0.4](https://doi.org/10.5281/zenodo.4269874) extension of [MATPOWER case30](https://doi.org/10.1109/TPWRS.2010.2051168). The [input manifest](results/highs/reserve_level/transfer/grid_sources.csv) lists the source files and checksums.
