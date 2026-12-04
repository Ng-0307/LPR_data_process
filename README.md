# Xiangtan LPR trajectory processing

Python implementation of trajectory mining, vehicle identity recovery, and traffic-state generation for *A Near-Census Dataset of Vehicle Trajectories and Traffic States from Full-Coverage License Plate Recognition*.

## Scope

The workflow starts with pseudonymized LPR observations and a standardized directional road topology. The data reduction layer is excluded because it uses confidential detector-name mappings and the original vehicle-identifier pseudonymization process. Users must complete attribute selection, study-area filtering, removal of nonexistent approaches, location-name harmonization, and vehicle pseudonymization before running this code.

This repository contains code and documentation only. Vehicle identifiers must be consistent across all input dates. Unknown identities are represented by `-`.

## Installation

Python 3.10 or later is required.

```bash
python -m pip install -r requirements.txt
```

## Input

Supply one CSV file per local date, named `YYYY-MM-DD.csv`, in an input directory. Files use UTF-8 and the following columns.

| Column | Meaning |
| --- | --- |
| vehicle_id | Pseudonymized vehicle identifier, or `-` for an unidentified vehicle. |
| intersection_id | Standardized intersection identifier, matching the topology. |
| approach_direction | Source approach label: E, W, S, or N. |
| pass_time | ISO 8601 passage timestamp including the UTC offset, e.g. +08:00. |
| update_time | Optional ISO 8601 timestamp used to resolve equal-time records. Defaults to pass_time. |

The topology CSV contains one row per admissible directional connection.

| Column | Meaning |
| --- | --- |
| from_intersection_id | Upstream intersection identifier. |
| from_direction | Upstream source approach label, E/W/S/N. |
| to_intersection_id | Downstream intersection identifier. |
| to_direction | Downstream source approach label, E/W/S/N. |
| length_m | Positive directed-link length in metres. |

Each directed intersection pair must have one consistent length. Include all study links, even when no passages are observed. Input dates are processed together for pooled link-hour fitting. To reproduce the study's weekly fitting strategy, supply all seven days. These schemas are the processing interface; the published dataset's separate network tables can be joined to construct this topology input.

## Run

```bash
python run.py --input /path/to/daily_observations --network /path/to/topology.csv --output /path/to/results
```

The output directory must be empty. Timestamps are processed in Asia/Shanghai local time.

## Workflow and modules

| Module/class | Operation |
| --- | --- |
| pipeline.ObservationStore | Reads the standardized, pseudonymized input schema. |
| pipeline.Deduplicator | Descending greedy deduplication within vehicle–intersection–approach groups. |
| pipeline.TrajectoryMiner | Daily saddle-based coarse splitting followed by one adaptive Hampel pass. |
| pipeline.IdentityRecoverer | Pooled link-hour travel-time fitting, candidate-sequence likelihood ranking, and conflict-free identity assignment. |
| states.TrafficStateBuilder | Final trajectory tables, passage counts, observed OD counts, and link travel times. |
| trajectory_engine.py | Gaussian-mixture fitting, empirical saddle identification, and topology-constrained trajectory construction. |
| adaptive_hampel_engine.py | Local robust upper-tail screening with neighbouring-link support. |
| recovery_engine.py | Candidate path search and travel-time likelihood calculations. |

Processing order is deduplication → initial two-stage trajectory split → pooled identity recovery → removal of unresolved identities → final two-stage trajectory split → traffic-state generation. The final split reuses each day's initial saddle threshold and recalculates local Hampel references.

## Parameters

Deduplication retains the latest observation within a 210-second neighbourhood. Saddle estimation uses 15-minute windows with at least 200 samples, 0.25 km/h bins, and 0.75 km/h Gaussian smoothing. Gaussian models are fitted to log(1 + speed). Eligible windows require a BIC improvement of at least 10, component weights of at least 0.02, and relative valley depth of at least 0.20. The minimum eligible saddle defines the daily lower bound. A day without an eligible saddle raises an error instead of substituting an arbitrary threshold.

The adaptive Hampel stage uses lambda=4 and N=20 reference samples. The initial neighbourhood is +/-150 seconds and expands up to +/-900 seconds. Sparse links use up to six neighbouring links with length-normalized travel times. Splitting is simultaneous and performed once in both trajectory-mining stages.

Identity recovery searches paths with one or two intermediate intersections. Lognormal link-hour distributions pool all supplied dates using the same departure hour. Sparse cells use shrinkage and fallback distributions. The implementation retains the study settings of 30 samples, prior strength 30, minimum log-scale standard deviation 0.15, up to 40 paths per endpoint pair, 50 records per candidate layer, beam width 100, and eight solutions per gap. These search limits bound computation and do not constitute exhaustive optimization. Gap assignment is greedy and conflict-free. The speed ceiling is 120 km/h in the processing engines.

## Output

Each date has the following CSV files. Times in trajectory and traffic-state files are local Asia/Shanghai times; observations include an explicit UTC+08:00 offset.

| File | Columns |
| --- | --- |
| observations.csv | vehicle_id, intersection_id, approach_direction, pass_time |
| trajectories.csv | trajectory_id, vehicle_id, start_time, end_time, origin_id, destination_id, record_count, duration_s |
| trajectory_points.csv | trajectory_id, vehicle_id, sequence_index, intersection_id, approach_direction, pass_time |
| travel_time_samples.csv | sample_id, link_id, entry_time, exit_time, travel_time_s |
| links.csv | link_id, from_intersection_id, to_intersection_id, length_m |

Trajectory points use one-based sequence indices. Only trajectories visiting at least two distinct intersections enter the trajectory and OD exports. Isolated observations remain in observations.csv. Link IDs are deterministic for a fixed topology row order.

The `5min`, `15min`, and `60min` subdirectories contain daily long-form tables.

| File | Columns |
| --- | --- |
| traffic_flow.csv | window_start, window_end, intersection_id, approach_direction, vehicle_count |
| od.csv | window_start, window_end, origin_id, destination_id, trajectory_count |
| travel_time.csv | window_start, window_end, link_id, sample_count, mean_travel_time_s, median_travel_time_s, std_travel_time_s, min_travel_time_s, max_travel_time_s, p95_travel_time_s |

Windows are left-closed and right-open. Flow uses passage time, OD uses trajectory start time, and travel time uses upstream passage time. Long-form tables contain observed groups only. Absent flow/OD groups indicate zero retained observations; absent travel-time groups have no estimate. Standard deviations use ddof=1 and are blank for one-sample groups. P95 uses linear interpolation. All durations are seconds. OD counts refer to observed trajectory endpoints within the input network.
