# Supply shortfalls after day-ahead unit commitment

[Download the full replication archive (95.2 MB)](https://raw.githubusercontent.com/zhengyidandawn/uc-supply-shortfalls/v1.1.0/Reproducibility_Materials.zip) · [Version v1.1.0](https://github.com/zhengyidandawn/uc-supply-shortfalls/tree/v1.1.0) · [Reproduction guide](README.txt)

Which historical operating days account for the most unserved energy after generators have been scheduled? This repository accompanies *Assessing supply shortfalls after day-ahead unit commitment: Net load forecast errors versus ramps*.

The study compares net load forecast errors, unanticipated upward ramps and observed upward ramps on the same commitment schedule. Each indicator selects 28 of 276 operating days on the 73-bus RTS-GMLC system. The percentages below measure the share of total energy not supplied (ENS) on the selected dates. Selection uses realized net load, so the comparison evaluates retrospective screening.

| Headroom reference and fleet condition | Forecast error | Unanticipated ramp | Observed ramp |
| --- | ---: | ---: | ---: |
| Daily target, intact fleet | 96.2% | 45.3% | 22.4% |
| Hourly scheduled headroom, intact fleet | 99.8% | 43.8% | 16.4% |
| Hourly scheduled headroom, persistent outages | 65.5% | 35.0% | 13.2% |

The last row pools ENS across 384 matched histories of generator failures and repairs. The expected deficit from rated capacity covers 71.5% of pooled ENS. A zero-outage calculation with spare margin breaking ties covers 70.7%. Adding startup and shutdown limits to the availability calculation gives 71.9%. Its main benefit is in estimating severity. The mean absolute error against the daily average of 384 dispatch histories falls from 25.64 to 11.73 MWh at the base target.

## New in v1.1.0

- [Historical day selection](results/highs/reserve_level/evidence/family_capture.csv) includes high net load hours, residual load severity, renewable drought mass, eight functional depths, changes in adequacy and physical capacity comparisons. [The guide](README.txt) gives the source papers, adaptations and separate event counts.
- [Hourly production limits](results/highs/reserve_level/evidence/transition_validation.csv) cover 27 schedules. [Outage estimates](results/highs/reserve_level/evidence/outage_approximation.csv) and [paired comparisons](results/highs/reserve_level/evidence/availability_ablation.csv) distinguish the effects of unit availability, tie breaking and transition limits.
- [US origin counts](results/origin_flow.csv) reconcile 343,733 rolling records with 14,396 initialization records, 185 waiting records and 329,152 scored records. [Threshold checks](results/highs/reserve_level/evidence/warning_results.csv) report prospective warnings separately from retrospective rankings.

## Reproduce the comparison

1. Download **[Reproducibility_Materials.zip](https://raw.githubusercontent.com/zhengyidandawn/uc-supply-shortfalls/v1.1.0/Reproducibility_Materials.zip)** from this tag. It contains the scripts, input series, unit schedules, failure histories and derived results. The earlier [v1.0.0 release](https://github.com/zhengyidandawn/uc-supply-shortfalls/releases/tag/v1.0.0) is retained for version history.
2. Compare the ZIP's SHA-256 digest with [the published checksum](Reproducibility_Materials.zip.sha256). Extract it into an empty folder. The enclosed `SHA256SUMS.txt` lists checksums for the 16,365 other files in the archive.
3. Use Python 3.12 in a fresh environment. From the extracted folder, run the following commands to recompute the three hourly headroom tables from the saved schedules.

```text
python -m pip install -r requirements.txt
python src/compare_hourly_headroom.py
```

For the complete offline analysis and all eleven figures, follow Section 2 of [README.txt](README.txt). Section 4 describes fresh optimization in a separate directory. The archived schedules allow the analysis to be repeated independently of differences in solver timing.

## Explore the results

| Question | Files |
| --- | --- |
| How does the choice of headroom reference affect the rankings? | [Daily and hourly comparisons](results/highs/reserve_level/evidence/hourly_headroom.csv) · [Ranking methods](src/compare_hourly_headroom.py) |
| How sensitive are the results to particular dates? | [Rolling 30-day exclusions](results/highs/reserve_level/evidence/hourly_headroom_delete.csv) · [Alternative screening rules](results/highs/reserve_level/evidence/screen_capture.csv) |
| How do generator outages affect the rankings? | [Failure histories, pooled results](results/highs/reserve_level/evidence/hourly_headroom_failures.csv) · [Capacity comparison](results/highs/reserve_level/evidence/capacity_comparison.csv) |
| How does changing the commitment affect reliability and cost? | [Common initial states](results/highs/reserve_level/evidence/common_differences.csv) · [Decisions across periods](results/highs/reserve_level/evidence/temporal.csv) |

In `hourly_headroom.csv`, select `case=full`, `scale=1.0` and `sample=all` for the first two rows of the comparison. In `hourly_headroom_failures.csv`, `scale=100` denotes the same base requirement. The `low` and `high` columns there refer to differences from the forecast error indicator in percentage points.

## Data sources and attribution

- [RTS-GMLC](https://github.com/GridMod/RTS-GMLC/tree/3ece0d3725c844056132393ee252b3083dd4eab4) is credited to DOE/NREL/ALLIANCE. The release includes the original use notice in `data/raw/rts_gmlc/source/README.md`. Retain the complete notice with copies of the data.
- The US analysis uses derived time series from the [US Energy Information Administration](https://www.eia.gov/opendata/) and [NOAA Global Hourly](https://www.ncei.noaa.gov/access/services/data/v1).
- German and Austrian residual load data are adapted from [Bundesnetzagentur | SMARD.de](https://www.smard.de/en/downloadcenter/download-market-data) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Processing includes time alignment, differencing and daily aggregation.
