Assessing supply shortfalls after day-ahead unit commitment: Net load forecast errors versus ramps

REPRODUCTION MATERIALS

Study repository: https://github.com/zhengyidandawn/uc-supply-shortfalls

Work in an extracted copy, from the directory containing this file. The archive contains frozen inputs,
scripts, schedules and analysis records. SHA256SUMS.txt covers every other entry, including this guide.
The paper reports what happened on specific input series and stored schedules. The number of schedules,
contingencies or simulations is not the number of independent observed operating years.

1. Environment and provenance

Use Python 3.12 and run python -m pip install -r requirements.txt. The listed versions form the reanalysis
environment. The original US study recorded Python 3.11.9 in results/rolling_experiment_protocol_v3.json.
HiGHS 1.15.1 was used for mixed-integer scheduling and linear redispatch. SCIP is not required. In PowerShell:

    $env:HIGHS_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    $env:OMP_NUM_THREADS = '1'
    $env:PYTHONIOENCODING = 'utf-8'

The new dispatch checks used single-thread workers. Worker count, solver version, search history and wall-time
limits can change incumbent commitments. Reanalysis of the recorded schedules is distinct from reoptimization.
The two archived unlimited-time sensitivity runs report their own settings in the solver protocols.
The equal-reserve module supplies shared input routines. The reserve-level trajectories do not use its
experimental commitment-repair heuristic.

RTS-GMLC: credit DOE/NREL/ALLIANCE. Source https://github.com/GridMod/RTS-GMLC at revision
3ece0d3725c844056132393ee252b3083dd4eab4. Selected files and the complete upstream use notice are in
data/raw/rts_gmlc/source/. Keep that notice with every copy. For raw input hashes and source URLs see
data/raw/source_manifest.json. Dates in the network are zero-based days of 2020. Only 90--365 are scored.

US inputs: data/processed/ contains derived EIA electricity, day-ahead demand and NOAA Global Hourly panels.
Raw bulk downloads are not duplicated. Sources: https://www.eia.gov/opendata/bulk/EBA.zip and
https://www.ncei.noaa.gov/access/services/data/v1. The data manifest lists the weather station/year extracts.
For a fresh download in a separate copy: python src/prepare_open_data.py --datasets eia noaa, followed by
process_eia_data.py, process_eia_forecast.py, process_noaa_data.py, prepare_study_panel.py and audit_study_panel.py
in src/. Provider revisions may differ from the frozen extracts.

European inputs: Bundesnetzagentur | SMARD.de, https://www.smard.de/en/downloadcenter/download-market-data,
CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Hourly observations and forecasts are aligned on UTC,
differenced and aggregated. Results are adaptations, not official SMARD indicators. The hourly series, weekly
URLs and SHA-256 digests of the locally serialized weekly JSON records are in results/external_residual/.
Use external_residual_load.py --download only for a separate download; no weekly JSON files are needed offline.

2. Offline reanalysis, no new scheduling

Run these commands in order. They overwrite derived results, not the archived schedules. For a short check
using the saved daily series, start at analyze_reliability_evidence.py and retain the saved external files.

    python src/run_adaptive_conformal.py --reuse-rolling
    python src/analyze_adaptive_conformal.py
    python src/audit_origin_flow.py
    python src/analyze_rts_reserve_level.py
    python src/analyze_rts_reserve_level.py --error-scale 0.5
    python src/analyze_underforecast_drivers.py
    python src/analyze_rule_sensitivity.py
    python src/analyze_headroom_answer.py
    python src/analyze_rts_deliverability.py
    python src/analyze_rts_sequential.py
    python src/analyze_rts_sequential.py --extended
    python src/analyze_rts_solver_sensitivity.py
    python src/analyze_rts_solver_sensitivity.py --extended
    python src/external_residual_load.py
    python src/analyze_reliability_evidence.py
    python src/check_advance_screen.py
    python src/analyze_reliability_evidence.py --common
    python src/verify_common_dispatch.py
    python src/replay_persistent.py --summarize
    python src/check_capacity_screen.py
    python src/compare_hourly_headroom.py
    python src/advance_thresholds.py
    python src/availability_ablation.py
    python src/screen_transition.py
    python src/check_transition.py
    python src/compare_screens.py
    python src/paired_screens.py
    python src/plot_screening.py
    python src/plot_diagnostic.py
    python src/plot_rts_reserve_level.py
    python src/plot_headroom_answer.py
    python src/plot_ba_figures.py

The optional US model reconstruction starts with python src/run_study.py. From the saved v3 forecasts use
python src/analyze_results.py, python src/run_adaptive_conformal.py --reuse-rolling,
python src/analyze_adaptive_conformal.py, python src/analyze_ba_level_frontier.py and
python src/analyze_ba_underforecast.py. The last script uses the saved adaptive_<area>_24h.csv.gz files for
an auxiliary midnight-origin comparison, not for the all-day correlation and overlap in the paper. Running
run_adaptive_conformal.py without --reuse-rolling regenerates those separate files and uses a different
warm-up protocol. Do not substitute its scores for the matched-window analysis.

3. Reading the outputs

results/origin_flow.csv reconciles the 343,733 rolling origins with the 329,152 matched online origins.
The 14,396 initialization rows and 185 origins in origin_wait.csv are disjoint. Release here is t+H.
The separate 2024 comparison uses an additional six-hour delay. Run the v3 analysis from unchanged
run_study.py and the frozen panel to retain the protocol hashes. With an edited file use a separate copy.

Additional evidence tables in results/highs/reserve_level/evidence/:
  warning_results.csv and warning_daily.csv: fixed (window=0) and rolling cutoffs, with prospective decisions.
  availability_scores.csv and availability_ablation.csv: 384 paired histories. zero_random uses the exact
  expected fraction of each tied date, zero_margin prioritizes the smallest signed spare capacity among ties.
  transition_daily.csv and transition_validation.csv: every schedule, using only statuses and actual net load
  for the estimate. The served-energy gap and actual dispatched outputs never enter the ceiling recursion.
  transition_scores.csv: convolution on a 0.2 MW grid. No rounding of load or fractional capacities.
  family_scores.csv and family_capture.csv: descending scores, stable chronological ties, 7/14/28/56/63 days.
  mean_pct averages all capture fractions from one through the stated budget. Scale 100 means k=1.0.
  native_events.csv and resource_events.csv: threshold detections with their own counts, before budget matching.
  paired_screens.csv and outage_approximation.csv: paired 30-day date blocks and whole-path draws kept separate.
  Calendar draws rank fixed historical scores again. They condition on the fitted reference distributions.
  Approximation errors use the daily mean across 384 histories, then average the absolute difference over dates.

Method sources and transfer to the test system:
  screen_depth.py: Terren-Serrano and Ludkovski, 10.1016/j.apenergy.2025.125747. The implementation follows
  arXiv:2309.11067 Eqs. 1-10 and the 550/1000 grid-wide net-load filter. One observation is one 24-hour day.
  The empirical depth CDF and ordered pointwise depths give the same lexicographic order on this common grid.
  The error_* variants apply both stages to forecast errors. No Texas scenario generation or zonal model is used.
  screen_adequacy.py: Jiang et al., 10.1038/s41467-025-60264-9, upward terms of Eqs. 1-8. Reference and
  comparison curves are forecast and realized net loads, with a common preceding hour.
  screen_peaks.py: Cheyette et al., 10.1088/2516-1083/aea1d3, Sec. 2.3.2. Count annual top hours by day.
  screen_events.py: Biewald et al., 10.1088/2753-3751/adcf29, Sec. 3.2. Signed modified Otero residual-load severity.
  screen_drought.py: Kittel and Schill, 10.1038/s43247-026-03251-2. Longest-first non-overlapping windows and
  14 relative thresholds on one leap year. Daily order uses the mass of the largest intersecting event.
  screen_flash.py: Lin et al., 10.1038/s41558-026-02753-3. Wind and PV flags use an annual local reference.
  Both drought methods use the available RTS record in place of the multi-year climate baseline.
  These are implementations of the screening components on the archived network, with different input data,
  reference periods and comparison units from the original studies. Native event counts are reported separately.

The directory results/highs/reserve_level/ contains the following records:

  full/ and full_err050/      18 and 9 sequential policies, respectively. Each policy has one hourly CSV and
                              one NPZ (status and realized unit output) per scored day. initial_state.json
                              precedes the first scored day. Means, paired contrasts, choice frequencies and
                              interpolation weights are in reserve_level_*. The error oracle, realized ramps
                              and all wind_rule_x* scalings are retrospective controls, not prospective offers.
                              The halved-error grid contains only rolling policies, so its frontier_adjusted
                              table has column names but no non-rolling policies to interpolate against the grid.
                              Rank correlations are undefined for constant series (zero targets or zero loss);
                              shares of zero total loss are also undefined. The corresponding fields are blank.
  evidence/                   joint, capture, capture_checks, capture_intervals, fixed_counts and screen_*
                              give counts, equal-effort rankings, comparisons with unanticipated ramps,
                              physical components, solver sensitivity and the chronological threshold test.
                              direct, operating, cost_contrast, temporal, breakpoints, influence and delete_month
                              give paired contrasts, accounting and economic sensitivity. Loss is MWh; costs
                              are dollars. The daily 10,000-dollar calculation is not a rounded grid lookup.
                              capacity_* compares exact independent availability convolutions with sampled
                              deficits and evaluates rankings of total loss and net change from intact loss.
                              hourly_headroom* compares daily requests with hourly scheduled headroom,
                              including 30-day deletions and the same 384 matched availability histories.
  common_state/               Three one-day interventions per date. targets.csv records the most recent
                              admissible error label. starts.npy contains the status, realized output and
                              elapsed duration of each unit from the preceding rolling day. A refined CSV
                              includes both objective values and gaps. The top level preserves the 828
                              original results. certified/ contains 188 follow-up results for the original
                              gaps above 1%, with binary plans for 176 selected candidates. The other 12
                              keep the original feasible solution with an improved lower bound.
  evidence/paired_reserve_days.csv   Section S6: one row per date for rolling targets 1.4 and 1.7. Gaps are
                              percentages. within_gap requires both final gaps to be at most 1%. A shortfall
                              day has at least one hour with ENS above 0.01 MWh. The 217 retained dates include
                              seven of eight shortfall days at 1.4 and both at 1.7. The 1.7 gap on 9 May 2020
                              is 1.6592%. ENS reduction is 1.4 minus 1.7; cost increase is 1.7 minus 1.4.
                              In direct.csv both differences are 1.7 minus 1.4. To express the ENS interval
                              as a reduction, negate the two endpoints and reverse their order.
  evidence/common_accuracy.csv   Original and final bounds, objectives, costs and ENS for each policy and day.
  evidence/common_strata.csv     W minus H, retaining membership in the original 176 and 100 days. Paired
                                 circular blocks of the complete chronology are filtered after sampling.
  evidence/common_channels.csv   W minus H by target change and by the occurrence of realized shortfalls.
  full/reserve_level_decisions.csv and evidence/temporal.csv use the seven prices in decision_prices.py
  for the decision figure and period comparison. The temporal file also records 3,000 dollars per MWh
  for a separate comparison with reduced forecast errors. Selection shares use 2,000 paired draws.
  security/                   uncapped.csv compares seven initial requests with no deployment cap. The
                              compressed hourly records contain intact and aggregated single-trip losses,
                              counts and weights, not individual case rows. replay_security.py reruns all cases.
  persistent/                 One daily file per matched availability history. summary.csv reports Monte Carlo
                              standard errors, path quantiles and percentages of pooled lost energy. Independent
                              histories share one weather record and the same three fixed commitment paths.
                              intact.csv reproduces the zero-outage limit. No recommitment or replacement units.

The US tables use results/rolling_*_v3.*, adaptive_conformal_*, ba_level_frontier/full/ and ba_underforecast/.
European annual and pooled results are in results/external_residual/. Plot files are written under
article/ress/figures/. The LaTeX submission is separate; its tables are typeset rather than executable code.

4. Optional fresh optimization (expensive)

Preserve the supplied archive. For an independent run create a NEW working directory with copies of src/,
data/ and requirements.txt, and an empty results/ directory. Run from this new root. Do not mix cached and
fresh commitments. The launcher starts background processes; wait for each batch to finish and verify 276
days per trajectory before analyzing. Alternatively run the listed policies one by one using the Python CLI.

    python src/run_rts_deliverability.py
    python src/run_rts_deliverability.py --headroom-share 0.1
    python src/run_rts_reserve_level.py --initialize
    python src/run_rts_reserve_level.py --list
    foreach ($policy in ((python src/run_rts_reserve_level.py --list) -split ' ')) {
        python src/run_rts_reserve_level.py --policy $policy
    }
    python src/run_rts_reserve_level.py --initialize --error-scale 0.5
    foreach ($policy in ((python src/run_rts_reserve_level.py --list --error-scale 0.5) -split ' ')) {
        python src/run_rts_reserve_level.py --policy $policy --error-scale 0.5
    }
    python src/analyze_rts_reserve_level.py
    python src/analyze_rts_reserve_level.py --error-scale 0.5
    python src/run_common_state.py --workers 5
    python src/run_common_state.py --workers 2 --refine
    python src/refine_common.py --workers 8 --seconds 600
    python src/refine_common.py --workers 8 --seconds 600 --lines 84 108 39 29
    python src/refine_common.py --workers 4 --seconds 1800 --lines 84 108 39 29 --extend
    python src/verify_common_dispatch.py
    python src/replay_security.py --fixed
    python src/replay_security.py
    python src/run_rts_sequential.py
    python src/run_rts_sequential.py --sensitivity-gap 0.005 --sensitivity-days 30
    python src/run_rts_sequential.py --sensitivity-gap 0.005 --sensitivity-days 30 --resume --extend
    python src/analyze_reliability_evidence.py
    python src/check_advance_screen.py
    python src/analyze_reliability_evidence.py --common
    python src/replay_persistent.py --workers 7 --paths 384
    python src/check_capacity_screen.py

The original one-day jobs were batched with --partition first and --partition remaining (seven and five
workers) and refined with two workers. The unpartitioned command covers the same policy/date set. Refinement
uses the original rolling plan as a start, never realized loss as a selection criterion. Cached one-day and
availability jobs are skipped on restart. Use independent folders when changing model assumptions or seeds.

The three refinement commands operate only on unresolved cases. Each pass starts from the recorded state
and target. With the RTS unit parameters, each online operating range fits within one hourly ramp, so
available upward headroom equals the online rating minus output. Integer startup and shutdown restrictions
are retained. The first relaxation uses total power balance. The next uses selected transfer limits
(zero-based branch rows) and permits the most favourable locations of emergency slack for each inequality.
The last adds limits binding when the previous plan is priced on the original network. No relaxed dispatch
enters the cost or ENS results. Each candidate commitment is priced with the original nodal formulation
and every branch limit. The lower bound is the largest valid bound obtained for that same day and target.
The upper bound is the lower full-network objective of the existing solution and candidate. The relative
gap is (upper minus lower) divided by the absolute upper bound. Only results meeting 1% are written to
certified/. If a new run reports a pending case, repeat the --extend command with a longer time limit.
The work/ directory holds temporary starts for unresolved cases. Only final records are archived.
verify_common_dispatch.py rebuilds all states and targets, checks the recorded bounds, fixes the new
binary schedules in the original formulation, and repeats the 24 hourly dispatches for each selected plan.

5. Second network and independent dispatch windows

Use 7-Zip or python -m zipfile -e Reproducibility_Materials.zip study to extract the archive. Large
processed CSVs use lossless ZIP-LZMA. Work in the extracted folder with the environment in Section 1.
Set HIGHS_THREADS, OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. Keep an untouched copy of the data.
The input and method choices are in src/transfer_protocol.txt and src/transfer_holdout.txt. File hashes
under results/highs/reserve_level/transfer/frozen.sha256 document the corresponding program contents.
The network bounds were developed on the 2018 and 2019 records. The 2017 reliability outcomes were held
out. The peak demand in 2017 had already been used to scale the two development years.

Recompute the original-system mechanism and the second-network comparisons from the saved runs:

    python src/transfer_mechanism.py
    python src/transfer_analysis.py
    python src/transfer_precision.py
    python src/transfer_controls.py
    python src/transfer_selection_gain.py
    python src/transfer_exhibits.py

The last command writes four LaTeX tables and Fig. 10 under article/ress. To regenerate every network
replay from archived commitments, make a separate working copy and rename the reference and windows
subdirectories of results/highs/reserve_level/transfer before running these commands in sequence:

    python src/transfer_reference.py --workers 4
    python src/transfer_windows.py --workers 4
    python src/transfer_timing.py

Then repeat the six commands above. For fresh optimization, rename the schedules directory in that
working copy as well, and first run python src/transfer_commitment.py --workers 6. Saved schedules use
the derived bus, branch, unit and hourly input files. Optional python src/transfer_inputs.py retrieves
new data from the providers and may reflect revisions. It is unnecessary for offline reanalysis.

All paths in this paragraph are relative to results/highs/reserve_level/transfer. The scale column is
100 times the reserve multiplier. Day zero is January 1 of the indicated year. Schedules have seven
initialization days. Reference stores 64 complete chronological and single-area histories per case.
Windows contains the masks, price vectors, estimates on all dates and independent corrected losses.
comparisons.csv holds coverage, absolute errors, resampling intervals and event omissions. replay.csv
compares the same paths and the four largest calendar losses. precision.csv checks a common analytical
control variate. controls.csv covers zero warm-up and forecast-error lists. serial.csv records separate
serial timings for the 2017 cases, including state generation, screening and warm-up. Other timings
are from concurrent runs. Hardware, caches and background load affect elapsed time. choice.csv compares
the seven values of lost load. Its switch is the first price of requested reserve at which k=1.7 loses
optimality, in USD per MW per hour. relative_pct divides the worst excess cost across nonnegative
premiums by the minimum cost at zero premium. These are conditional comparisons on existing commitments.

For 2017, selection_gain.csv measures the contribution of window selection to the network estimate.
The gap is the difference between full dispatch and the bound. Each history supplies its own gap and
its correction on selected dates. Uniform selection of 37 out of 365 dates with exact corrections
removes 37/365 of the gap in expectation. The benchmark uses this analytical expectation. The column
advantage_mwh_day averages the excess correction over this benchmark, in MWh per day. paired_se is its
standard error across 64 matched histories. pooled_error_pct compares annual energy after averaging
over histories. history_p95_pct takes the 95th percentile of the individual absolute relative errors.

Network and profile sources are enumerated in grid_sources.csv and smard_sources.csv. Adaptations use
the IEEE PES Task Force PGLib-OPF v23.07 typical and API 30-bus cases, derived from Richard D. Christie,
University of Washington Power Systems Test Case Archive, 1999. https://github.com/power-grid-lib/pglib-opf
The network parameters and reference demands are adapted for linear flow and a half-rating stress test.
Unit inputs use Xavier, Kazachkov, Yurdakul and Qiu, UnitCommitment.jl 0.4, MATPOWER case30/2017-01-01,
https://doi.org/10.5281/zenodo.4269874 and https://doi.org/10.1109/TPWRS.2010.2051168. German hourly
series 410, 411, 4359 and 4362 from Bundesnetzagentur | SMARD.de are time-aligned and scaled by reference
bus demands. PGLib-OPF and SMARD data use https://creativecommons.org/licenses/by/4.0/.
