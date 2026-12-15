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
