from __future__ import annotations
import argparse
import bisect
import csv
import json
import math
from array import array
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import numpy as np
import pandas as pd

def _parse_datetime(*args, **kwargs):
    """Accept both second and sub-second timestamps consistently in pandas 2+."""
    kwargs.setdefault('format', 'mixed')
    return pd.to_datetime(*args, **kwargs)
LANE_DIR_TO_CN = {'1': '东', '2': '西', '3': '南', '4': '北', '东': '东', '西': '西', '南': '南', '北': '北'}
DASH_SOURCE_COLUMNS = ['tollgate_code', 'lane_index', 'lane_dir', 'plate_code', 'plate_type', 'vehicle_type', 'cam_code', 'update_time', 'pass_time', 'backend_plate_code', 'backend_plate_type', 'place_name']
Node = tuple[str, str]
Edge = tuple[Node, Node]

@dataclass(frozen=True)
class TravelTimeDistribution:
    mean_log_seconds: float
    sigma_log_seconds: float
    edge_hour_sample_count: int
    edge_all_day_sample_count: int
    model_source: str

    def score(self, travel_time_s: float) -> tuple[float, float]:
        """Return lognormal travel-time negative log likelihood and z-score."""
        log_time = math.log(travel_time_s)
        z_score = (log_time - self.mean_log_seconds) / self.sigma_log_seconds
        negative_log_likelihood = 0.5 * math.log(2.0 * math.pi) + math.log(self.sigma_log_seconds) + log_time + 0.5 * z_score * z_score
        return (negative_log_likelihood, z_score)

@dataclass(frozen=True)
class DirectedPath:
    nodes: tuple[Node, ...]
    edge_distances_m: tuple[float, ...]

    @property
    def missing_count(self) -> int:
        return len(self.nodes) - 2

    @property
    def total_distance_m(self) -> float:
        return float(sum(self.edge_distances_m))

    @property
    def cumulative_distances_m(self) -> tuple[float, ...]:
        values: list[float] = []
        running = 0.0
        for distance in self.edge_distances_m[:-1]:
            running += distance
            values.append(running)
        return tuple(values)

@dataclass(frozen=True)
class MatchSolution:
    path: DirectedPath
    dash_indices: tuple[int, ...]
    predicted_times_ns: tuple[int, ...]
    residuals_s: tuple[float, ...]
    total_score: float
    average_speed_kmh: float
    segment_travel_times_s: tuple[float, ...]
    segment_negative_log_likelihoods: tuple[float, ...]
    segment_z_scores: tuple[float, ...]
    segment_model_sources: tuple[str, ...]
    segment_model_sample_counts: tuple[int, ...]

    @property
    def score_per_missing_node(self) -> float:
        return self.total_score / max(1, self.path.missing_count)

    @property
    def score_per_segment(self) -> float:
        return self.total_score / max(1, len(self.path.edge_distances_m))

    @property
    def max_absolute_segment_z_score(self) -> float:
        return max((abs(value) for value in self.segment_z_scores), default=0.0)

    @property
    def residual_rmse_s(self) -> float:
        if not self.residuals_s:
            return 0.0
        return math.sqrt(sum((value * value for value in self.residuals_s)) / len(self.residuals_s))

@dataclass
class EventAssessment:
    event: dict[str, Any]
    status: str
    path_count: int = 0
    paths_truncated: bool = False
    time_feasible_path_count: int = 0
    best_reference_path: DirectedPath | None = None
    solutions: tuple[MatchSolution, ...] = ()

    @property
    def best_score(self) -> float | None:
        return self.solutions[0].total_score if self.solutions else None

    @property
    def second_score(self) -> float | None:
        return self.solutions[1].total_score if len(self.solutions) > 1 else None

    @property
    def score_gap(self) -> float | None:
        if not self.solutions:
            return None
        return self.second_score - self.best_score if self.second_score is not None else math.inf

    @property
    def confidence(self) -> str:
        return 'not_calibrated' if self.status == 'recovered' else ''

@dataclass(frozen=True)
class Parameters:
    max_missing_nodes: int
    max_paths_per_pair: int
    max_speed_kmh: float
    match_tolerance_seconds: float
    missing_node_penalty: float
    travel_time_window_minutes: int
    travel_time_min_samples: int
    travel_time_prior_strength: float
    travel_time_min_log_sigma: float
    max_candidates_per_layer: int
    beam_width: int
    solutions_per_event: int
    minimum_speed_kmh: float | None = None

def speed_rejection(speed: float, parameters: Parameters) -> str | None:
    """Use the same inclusive, numerically tolerant bounds as script 6."""
    lower = parameters.minimum_speed_kmh
    if lower is None or not math.isfinite(lower) or lower <= 0:
        raise ValueError('Load the daily saddle before assessing speeds.')
    if speed < lower and (not math.isclose(speed, lower, rel_tol=1e-09, abs_tol=1e-09)):
        return 'speed_below_lower_limit'
    if speed > parameters.max_speed_kmh and (not math.isclose(speed, parameters.max_speed_kmh, rel_tol=1e-09, abs_tol=1e-09)):
        return 'speed_above_upper_limit'
    return None

def normalize_place_name(value: Any) -> str:
    if pd.isna(value):
        return ''
    return ''.join(str(value).split())

def normalize_direction(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith('.0'):
        text = text[:-2]
    return LANE_DIR_TO_CN.get(text)

def display_node(node: Node) -> str:
    return f'{node[0]}[{node[1]}]'

def display_path(path: DirectedPath | None) -> str:
    if path is None:
        return ''
    return ' -> '.join((display_node(node) for node in path.nodes))

def format_timestamp_ns(value_ns: int | None) -> str:
    if value_ns is None:
        return ''
    return pd.Timestamp(value_ns).isoformat(sep=' ', timespec='milliseconds')

def json_list(values: Iterable[Any]) -> str:
    return json.dumps(list(values), ensure_ascii=False)

class PathFinder:

    def __init__(self, adjacency: Mapping[Node, Sequence[tuple[Node, float]]], max_missing_nodes: int, max_paths_per_pair: int) -> None:
        self.adjacency = adjacency
        self.max_edges = max_missing_nodes + 1
        self.max_paths = max_paths_per_pair
        self.cache: dict[tuple[Node, Node], tuple[tuple[DirectedPath, ...], bool]] = {}

    def find(self, start: Node, end: Node) -> tuple[tuple[DirectedPath, ...], bool]:
        key = (start, end)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if start == end:
            result = ((), False)
            self.cache[key] = result
            return result
        paths: list[DirectedPath] = []
        truncated = False

        def visit(node: Node, nodes: tuple[Node, ...], distances: tuple[float, ...]) -> None:
            nonlocal truncated
            if len(paths) >= self.max_paths:
                truncated = True
                return
            for next_node, distance in self.adjacency.get(node, ()):
                edge_count = len(distances) + 1
                if next_node == end:
                    if edge_count >= 2:
                        paths.append(DirectedPath(nodes=nodes + (next_node,), edge_distances_m=distances + (distance,)))
                    if len(paths) >= self.max_paths:
                        truncated = True
                        return
                    continue
                if edge_count >= self.max_edges or next_node in nodes:
                    continue
                visit(next_node, nodes + (next_node,), distances + (distance,))
                if truncated:
                    return
        visit(start, (start,), ())
        paths.sort(key=lambda path: (path.missing_count, path.total_distance_m))
        result = (tuple(paths), truncated)
        self.cache[key] = result
        return result

def load_dash_records(csv_file: Path, chunksize: int) -> pd.DataFrame:
    header = pd.read_csv(csv_file, nrows=0).columns.tolist()
    missing = sorted(set(DASH_SOURCE_COLUMNS) - set(header))
    if missing:
        raise ValueError(f'{csv_file} is missing columns: {missing}')
    frames: list[pd.DataFrame] = []
    offset = 0
    dtype = {column: 'string' for column in DASH_SOURCE_COLUMNS}
    for chunk in pd.read_csv(csv_file, usecols=DASH_SOURCE_COLUMNS, dtype=dtype, chunksize=chunksize, encoding='utf-8-sig'):
        source_rows = np.arange(offset + 2, offset + len(chunk) + 2)
        offset += len(chunk)
        plate = chunk['plate_code'].fillna('').str.strip()
        dash = chunk.loc[plate.eq('-')].copy()
        if dash.empty:
            continue
        dash.insert(0, 'source_row_number', source_rows[plate.eq('-').to_numpy(dtype=bool)])
        dash['raw_lane_dir'] = dash['lane_dir']
        dash['lane_dir'] = dash['lane_dir'].map(normalize_direction)
        dash['place_name'] = dash['place_name'].map(normalize_place_name)
        dash['pass_time_parsed'] = _parse_datetime(dash['pass_time'], errors='coerce')
        frames.append(dash)
    if not frames:
        columns = ['source_row_number', *DASH_SOURCE_COLUMNS]
        return pd.DataFrame(columns=columns)
    result = pd.concat(frames, ignore_index=True)
    result.insert(0, 'dash_index', np.arange(len(result), dtype=np.int64))
    return result

class DashIndex:

    def __init__(self, dash_records: pd.DataFrame) -> None:
        self.records = dash_records
        self.times_ns = np.full(len(dash_records), np.iinfo(np.int64).min)
        parsed = dash_records['pass_time_parsed']
        valid_time = parsed.notna().to_numpy()
        self.times_ns[valid_time] = parsed[valid_time].to_numpy(dtype='datetime64[ns]').astype(np.int64)
        self.by_node: dict[Node, tuple[np.ndarray, np.ndarray]] = {}
        eligible = dash_records[dash_records['place_name'].ne('') & dash_records['lane_dir'].notna() & dash_records['pass_time_parsed'].notna()]
        for key, group in eligible.groupby(['place_name', 'lane_dir'], sort=False):
            indices = group['dash_index'].to_numpy(dtype=np.int64)
            times = self.times_ns[indices]
            order = np.argsort(times, kind='stable')
            self.by_node[str(key[0]), str(key[1])] = (times[order], indices[order])

    def candidates(self, node: Node, lower_time_ns: int, upper_time_ns: int, predicted_time_ns: int, tolerance_ns: int, maximum_count: int) -> np.ndarray:
        indexed = self.by_node.get(node)
        if indexed is None:
            return np.empty(0, dtype=np.int64)
        times, indices = indexed
        lower = max(lower_time_ns + 1, predicted_time_ns - tolerance_ns)
        upper = min(upper_time_ns - 1, predicted_time_ns + tolerance_ns)
        if lower > upper:
            return np.empty(0, dtype=np.int64)
        left = bisect.bisect_left(times, lower)
        right = bisect.bisect_right(times, upper)
        candidates = indices[left:right]
        if len(candidates) <= maximum_count:
            return candidates
        residuals = np.abs(self.times_ns[candidates] - predicted_time_ns)
        keep = np.argsort(residuals, kind='stable')[:maximum_count]
        return candidates[keep]

    def candidates_between(self, node: Node, lower_time_ns: int, upper_time_ns: int) -> np.ndarray:
        """Return every dash observation strictly between two endpoints."""
        indexed = self.by_node.get(node)
        if indexed is None:
            return np.empty(0, dtype=np.int64)
        times, indices = indexed
        left = bisect.bisect_right(times, lower_time_ns)
        right = bisect.bisect_left(times, upper_time_ns)
        return indices[left:right]

def travel_time_window_index(timestamp_ns: int, window_minutes: int) -> int:
    timestamp = pd.Timestamp(timestamp_ns)
    minute = timestamp.hour * 60 + timestamp.minute
    return minute // window_minutes

def log_sample_moments(values: array) -> tuple[float, float]:
    sample = np.frombuffer(values, dtype=np.float64)
    return (float(np.mean(sample)), float(np.var(sample)))

def build_travel_time_models(csv_file: Path, edge_distances: Mapping[Edge, float], parameters: Parameters, chunksize: int, sample_store=None, collect_only=False, fit_only=False) -> tuple[dict[tuple[Edge, int], TravelTimeDistribution], list[dict[str, Any]], dict[str, Any]]:
    """Fit edge-window distributions from recognized-plate direct transitions."""
    if not fit_only:
        required = ['plate_code', 'place_name', 'lane_dir', 'pass_time']
        header = pd.read_csv(csv_file, nrows=0).columns.tolist()
        missing = sorted(set(required) - set(header))
        if missing:
            raise ValueError(f'{csv_file} is missing travel-time model columns: {missing}')
        frames: list[pd.DataFrame] = []
        recognized_rows = 0
        for chunk in pd.read_csv(csv_file, usecols=required, dtype={column: 'string' for column in required}, chunksize=chunksize, encoding='utf-8-sig'):
            plate = chunk['plate_code'].fillna('').str.strip()
            chunk = chunk.loc[plate.ne('') & plate.ne('-')].copy()
            if chunk.empty:
                continue
            chunk['plate_code'] = chunk['plate_code'].str.strip()
            chunk['place_name'] = chunk['place_name'].map(normalize_place_name)
            chunk['lane_dir'] = chunk['lane_dir'].map(normalize_direction)
            chunk['pass_time'] = _parse_datetime(chunk['pass_time'], errors='coerce')
            chunk = chunk[chunk['place_name'].ne('') & chunk['lane_dir'].notna() & chunk['pass_time'].notna()]
            recognized_rows += len(chunk)
            frames.append(chunk)
        if not frames:
            raise ValueError(f'No recognized-plate rows are available to fit travel times: {csv_file}')
        records = pd.concat(frames, ignore_index=True)
        records = records.sort_values(['plate_code', 'pass_time'], kind='mergesort').reset_index(drop=True)
        window_minutes = parameters.travel_time_window_minutes
        window_count = 1440 // window_minutes
        cell_samples: dict[tuple[Edge, int], array] = defaultdict(lambda: array('d'))
        edge_samples: dict[Edge, array] = defaultdict(lambda: array('d'))
        pace_window_samples: dict[int, array] = defaultdict(lambda: array('d'))
        all_pace_samples = array('d')
        excluded: Counter[str] = Counter()
        direct_transition_samples = 0
        for _, group in records.groupby('plate_code', sort=False):
            iterator = group.itertuples(index=False)
            previous = next(iterator, None)
            if previous is None:
                continue
            for current in iterator:
                gap_s = (current.pass_time - previous.pass_time).total_seconds()
                if gap_s <= 0:
                    excluded['non_positive_time_gap'] += 1
                    previous = current
                    continue
                edge: Edge = ((previous.place_name, previous.lane_dir), (current.place_name, current.lane_dir))
                distance_m = edge_distances.get(edge)
                if distance_m is None:
                    excluded['not_a_direct_topology_edge'] += 1
                    previous = current
                    continue
                speed_kmh = distance_m / gap_s * 3.6
                rejection = speed_rejection(speed_kmh, parameters)
                if rejection:
                    excluded[rejection] += 1
                    previous = current
                    continue
                departure_ns = int(previous.pass_time.value)
                window_index = travel_time_window_index(departure_ns, window_minutes)
                log_seconds = math.log(gap_s)
                log_pace = math.log(gap_s / distance_m)
                cell_samples[edge, window_index].append(log_seconds)
                edge_samples[edge].append(log_seconds)
                pace_window_samples[window_index].append(log_pace)
                all_pace_samples.append(log_pace)
                direct_transition_samples += 1
                previous = current
        if not direct_transition_samples:
            raise ValueError(f'No valid direct-edge travel-time samples: {csv_file}')
    if sample_store is not None:
        if not fit_only:
            for name, values in [('cell_samples', cell_samples), ('edge_samples', edge_samples), ('pace_window_samples', pace_window_samples)]:
                target = sample_store.setdefault(name, defaultdict(lambda: array('d')))
                for key, samples in values.items():
                    target[key].extend(samples)
            sample_store.setdefault('all_pace_samples', array('d')).extend(all_pace_samples)
            sample_store['recognized_rows'] = sample_store.get('recognized_rows', 0) + recognized_rows
            sample_store['direct_transition_samples'] = sample_store.get('direct_transition_samples', 0) + direct_transition_samples
            sample_store.setdefault('excluded', Counter()).update(excluded)
        if collect_only:
            return None
        cell_samples = sample_store['cell_samples']
        edge_samples = sample_store['edge_samples']
        pace_window_samples = sample_store['pace_window_samples']
        all_pace_samples = sample_store['all_pace_samples']
        recognized_rows = sample_store['recognized_rows']
        direct_transition_samples = sample_store['direct_transition_samples']
        excluded = sample_store['excluded']
        window_minutes = parameters.travel_time_window_minutes
        window_count = 1440 // window_minutes
    default_log_pace_mean, default_log_pace_variance = log_sample_moments(all_pace_samples)
    min_variance = parameters.travel_time_min_log_sigma ** 2
    pace_moments: dict[int, tuple[float, float, int]] = {}
    for window_index in range(window_count):
        values = pace_window_samples.get(window_index)
        if values and len(values) >= 2:
            mean, variance = log_sample_moments(values)
            pace_moments[window_index] = (mean, max(variance, min_variance), len(values))
        else:
            pace_moments[window_index] = (default_log_pace_mean, max(default_log_pace_variance, min_variance), len(values) if values else 0)
    edge_moments: dict[Edge, tuple[float, float, int]] = {}
    for edge, values in edge_samples.items():
        mean, variance = log_sample_moments(values)
        edge_moments[edge] = (mean, max(variance, min_variance), len(values))
    models: dict[tuple[Edge, int], TravelTimeDistribution] = {}
    model_rows: list[dict[str, Any]] = []
    source_counts: Counter[str] = Counter()
    prior_strength = parameters.travel_time_prior_strength
    for edge, distance_m in sorted(edge_distances.items(), key=lambda item: (item[0][0][0], item[0][0][1], item[0][1][0], item[0][1][1])):
        edge_stats = edge_moments.get(edge)
        for window_index in range(window_count):
            values = cell_samples.get((edge, window_index))
            cell_count = len(values) if values else 0
            pace_mean, pace_variance, pace_count = pace_moments[window_index]
            fallback_mean = math.log(distance_m) + pace_mean
            fallback_variance = pace_variance
            if edge_stats is not None:
                prior_mean, prior_variance, edge_count = edge_stats
            else:
                prior_mean = fallback_mean
                prior_variance = fallback_variance
                edge_count = 0
            if values and cell_count >= parameters.travel_time_min_samples:
                mean, variance = log_sample_moments(values)
                variance = max(variance, min_variance)
                source = 'edge_window_mle'
            elif values:
                cell_mean, cell_variance = log_sample_moments(values)
                weight = cell_count / (cell_count + prior_strength)
                mean = weight * cell_mean + (1.0 - weight) * prior_mean
                second_moment = weight * (cell_variance + cell_mean * cell_mean) + (1.0 - weight) * (prior_variance + prior_mean * prior_mean)
                variance = max(second_moment - mean * mean, min_variance)
                source = 'edge_window_shrunk_to_edge_all_day' if edge_stats is not None else 'edge_window_shrunk_to_network_window_pace'
            elif edge_stats is not None:
                mean, variance = (prior_mean, prior_variance)
                source = 'edge_all_day_fallback'
            else:
                mean, variance = (fallback_mean, fallback_variance)
                source = 'network_window_pace_fallback'
            sigma = math.sqrt(max(variance, min_variance))
            distribution = TravelTimeDistribution(mean_log_seconds=mean, sigma_log_seconds=sigma, edge_hour_sample_count=cell_count, edge_all_day_sample_count=edge_count, model_source=source)
            models[edge, window_index] = distribution
            source_counts[source] += 1
            start_minute = window_index * window_minutes
            end_minute = start_minute + window_minutes - 1
            model_rows.append({'upstream_place': edge[0][0], 'upstream_lane_dir': edge[0][1], 'downstream_place': edge[1][0], 'downstream_lane_dir': edge[1][1], 'distance_m': round(distance_m, 3), 'window_index': window_index, 'window_start': f'{start_minute // 60:02d}:{start_minute % 60:02d}', 'window_end': f'{end_minute // 60:02d}:{end_minute % 60:02d}', 'window_minutes': window_minutes, 'edge_window_sample_count': cell_count, 'edge_all_day_sample_count': edge_count, 'network_window_pace_sample_count': pace_count, 'model_source': source, 'mean_log_travel_time': round(mean, 9), 'sigma_log_travel_time': round(sigma, 9), 'median_travel_time_s': round(math.exp(mean), 6), 'mean_travel_time_s': round(math.exp(mean + 0.5 * sigma * sigma), 6), 'lower_95_travel_time_s': round(math.exp(mean - 1.959964 * sigma), 6), 'upper_95_travel_time_s': round(math.exp(mean + 1.959964 * sigma), 6)})
    training_summary = {'model': 'no_vehicle_effect_edge_window_lognormal', 'recognized_rows_used_for_transition_search': recognized_rows, 'direct_transition_samples': direct_transition_samples, 'window_minutes': window_minutes, 'window_count': window_count, 'minimum_window_samples': parameters.travel_time_min_samples, 'prior_strength': prior_strength, 'minimum_log_sigma': parameters.travel_time_min_log_sigma, 'excluded_transition_counts': dict(sorted(excluded.items())), 'model_source_counts': dict(sorted(source_counts.items()))}
    return (models, model_rows, training_summary)

def deduplicate_solutions(solutions: Iterable[MatchSolution], maximum: int) -> tuple[MatchSolution, ...]:
    ordered = sorted(solutions, key=lambda solution: solution.total_score)
    result: list[MatchSolution] = []
    seen: set[tuple[int, ...]] = set()
    for solution in ordered:
        if solution.dash_indices in seen:
            continue
        seen.add(solution.dash_indices)
        result.append(solution)
        if len(result) >= maximum:
            break
    return tuple(result)

def solve_path(path: DirectedPath, start_time_ns: int, end_time_ns: int, dash_index: DashIndex, travel_time_models: Mapping[tuple[Edge, int], TravelTimeDistribution], parameters: Parameters) -> tuple[MatchSolution, ...]:
    gap_seconds = (end_time_ns - start_time_ns) / 1000000000
    if gap_seconds <= 0:
        return ()
    average_speed = path.total_distance_m / gap_seconds * 3.6
    if speed_rejection(average_speed, parameters):
        return ()
    base_score = parameters.missing_node_penalty * path.missing_count
    predicted_times = tuple((int(start_time_ns + (end_time_ns - start_time_ns) * cumulative_distance / path.total_distance_m) for cumulative_distance in path.cumulative_distances_m))
    states: list[tuple[float, tuple[int, ...], tuple[int, ...], tuple[float, ...], int, tuple[float, ...], tuple[float, ...], tuple[float, ...], tuple[str, ...], tuple[int, ...]]] = [(base_score, (), (), (), start_time_ns, (), (), (), (), ())]
    for layer, (node, predicted_ns) in enumerate(zip(path.nodes[1:-1], predicted_times)):
        candidates = dash_index.candidates_between(node, start_time_ns, end_time_ns)
        if not len(candidates):
            return ()
        next_states: list[tuple[Any, ...]] = []
        segment_distance = path.edge_distances_m[layer]
        segment_edge: Edge = (path.nodes[layer], path.nodes[layer + 1])
        for score, ids, actuals, residuals, last_time_ns, segment_times, segment_nlls, segment_z_scores, model_sources, model_sample_counts in states:
            state_options: list[tuple[Any, ...]] = []
            for candidate in candidates:
                candidate_id = int(candidate)
                candidate_time_ns = int(dash_index.times_ns[candidate_id])
                if candidate_time_ns <= last_time_ns:
                    continue
                segment_seconds = (candidate_time_ns - last_time_ns) / 1000000000
                segment_speed = segment_distance / segment_seconds * 3.6
                if speed_rejection(segment_speed, parameters):
                    continue
                remaining_seconds = (end_time_ns - candidate_time_ns) / 1000000000.0
                remaining_distance = sum(path.edge_distances_m[layer + 1:])
                if remaining_seconds <= 0 or speed_rejection(remaining_distance / remaining_seconds * 3.6, parameters):
                    continue
                window_index = travel_time_window_index(last_time_ns, parameters.travel_time_window_minutes)
                distribution = travel_time_models[segment_edge, window_index]
                added, z_score = distribution.score(segment_seconds)
                residual_s = (candidate_time_ns - predicted_ns) / 1000000000
                state_options.append((score + added, ids + (candidate_id,), actuals + (candidate_time_ns,), residuals + (residual_s,), candidate_time_ns, segment_times + (segment_seconds,), segment_nlls + (added,), segment_z_scores + (z_score,), model_sources + (distribution.model_source,), model_sample_counts + (distribution.edge_hour_sample_count,)))
            state_options.sort(key=lambda state: state[0])
            next_states.extend(state_options[:parameters.max_candidates_per_layer])
        if not next_states:
            return ()
        next_states.sort(key=lambda state: state[0])
        states = next_states[:parameters.beam_width]
    final_distance = path.edge_distances_m[-1]
    final_edge: Edge = (path.nodes[-2], path.nodes[-1])
    solutions: list[MatchSolution] = []
    for score, ids, actuals, residuals, last_time_ns, segment_times, segment_nlls, segment_z_scores, model_sources, model_sample_counts in states:
        final_seconds = (end_time_ns - last_time_ns) / 1000000000
        if final_seconds <= 0:
            continue
        final_speed = final_distance / final_seconds * 3.6
        if speed_rejection(final_speed, parameters):
            continue
        window_index = travel_time_window_index(last_time_ns, parameters.travel_time_window_minutes)
        distribution = travel_time_models[final_edge, window_index]
        final_added, final_z_score = distribution.score(final_seconds)
        score += final_added
        segment_times = segment_times + (final_seconds,)
        segment_nlls = segment_nlls + (final_added,)
        segment_z_scores = segment_z_scores + (final_z_score,)
        model_sources = model_sources + (distribution.model_source,)
        model_sample_counts = model_sample_counts + (distribution.edge_hour_sample_count,)
        solutions.append(MatchSolution(path=path, dash_indices=ids, predicted_times_ns=predicted_times, residuals_s=residuals, total_score=score, average_speed_kmh=average_speed, segment_travel_times_s=segment_times, segment_negative_log_likelihoods=segment_nlls, segment_z_scores=segment_z_scores, segment_model_sources=model_sources, segment_model_sample_counts=model_sample_counts))
    return deduplicate_solutions(solutions, parameters.solutions_per_event)

def event_dict(row: Any) -> dict[str, Any]:
    return {column: getattr(row, column) for column in row._fields}

def assess_events(split_file: Path, path_finder: PathFinder, dash_index: DashIndex, travel_time_models: Mapping[tuple[Edge, int], TravelTimeDistribution], parameters: Parameters) -> tuple[list[EventAssessment], Counter[str]]:
    required = ['event_id', 'plate_code', 'previous_source_row_number', 'previous_place', 'previous_lane_dir', 'previous_time', 'current_source_row_number', 'current_place', 'current_lane_dir', 'current_time', 'time_gap_s', 'reason']
    frame = pd.read_csv(split_file, dtype='string', encoding='utf-8-sig')
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f'Split file is missing columns: {missing}')
    frame = frame[frame['reason'].eq('topology_disconnected')].copy()
    assessments: list[EventAssessment] = []
    initial_counts: Counter[str] = Counter()
    for event_number, row in enumerate(frame.itertuples(index=False), start=1):
        if event_number % 50000 == 0:
            pass
        event = event_dict(row)
        previous_place = normalize_place_name(row.previous_place)
        current_place = normalize_place_name(row.current_place)
        previous_direction = normalize_direction(row.previous_lane_dir)
        current_direction = normalize_direction(row.current_lane_dir)
        previous_time = _parse_datetime(row.previous_time, errors='coerce')
        current_time = _parse_datetime(row.current_time, errors='coerce')
        event['previous_place'] = previous_place
        event['current_place'] = current_place
        event['previous_lane_dir'] = previous_direction or ''
        event['current_lane_dir'] = current_direction or ''
        if not previous_place or not current_place or previous_direction is None or (current_direction is None) or pd.isna(previous_time) or pd.isna(current_time):
            assessment = EventAssessment(event, 'invalid_endpoint_or_time')
            assessments.append(assessment)
            initial_counts[assessment.status] += 1
            continue
        start_ns = int(previous_time.value)
        end_ns = int(current_time.value)
        gap_seconds = (end_ns - start_ns) / 1000000000
        event['time_gap_s'] = gap_seconds
        if gap_seconds <= 0:
            assessment = EventAssessment(event, 'non_positive_time_gap')
            assessments.append(assessment)
            initial_counts[assessment.status] += 1
            continue
        start = (previous_place, previous_direction)
        end = (current_place, current_direction)
        if start == end:
            assessment = EventAssessment(event, 'same_endpoint_cycle_not_used')
            assessments.append(assessment)
            initial_counts[assessment.status] += 1
            continue
        paths, truncated = path_finder.find(start, end)
        if not paths:
            assessment = EventAssessment(event, 'no_bounded_topology_path', path_count=0, paths_truncated=truncated)
            assessments.append(assessment)
            initial_counts[assessment.status] += 1
            continue
        all_solutions: list[MatchSolution] = []
        feasible_paths: list[tuple[float, DirectedPath]] = []
        rejected_paths: Counter[str] = Counter()
        for path in paths:
            average_speed = path.total_distance_m / gap_seconds * 3.6
            rejection = speed_rejection(average_speed, parameters)
            if rejection:
                rejected_paths[rejection] += 1
                continue
            reference_score = float(path.missing_count)
            feasible_paths.append((reference_score, path))
            all_solutions.extend(solve_path(path, start_ns, end_ns, dash_index, travel_time_models, parameters))
        if not feasible_paths:
            assessment = EventAssessment(event, 'all_paths_' + next(iter(rejected_paths)) if len(rejected_paths) == 1 else 'all_paths_outside_speed_bounds', path_count=len(paths), paths_truncated=truncated)
            assessments.append(assessment)
            initial_counts[assessment.status] += 1
            continue
        feasible_paths.sort(key=lambda item: item[0])
        solutions = deduplicate_solutions(all_solutions, parameters.solutions_per_event)
        if not solutions:
            assessment = EventAssessment(event, 'no_complete_dash_sequence', path_count=len(paths), paths_truncated=truncated, time_feasible_path_count=len(feasible_paths), best_reference_path=feasible_paths[0][1])
            assessments.append(assessment)
            initial_counts[assessment.status] += 1
            continue
        assessment = EventAssessment(event, 'eligible_candidate', path_count=len(paths), paths_truncated=truncated, time_feasible_path_count=len(feasible_paths), best_reference_path=feasible_paths[0][1], solutions=solutions)
        assessments.append(assessment)
        initial_counts[assessment.status] += 1
    return (assessments, initial_counts)

def assign_unique_dash_records(assessments: list[EventAssessment]) -> set[int]:
    candidates = [assessment for assessment in assessments if assessment.status == 'eligible_candidate']
    candidates.sort(key=lambda assessment: (assessment.solutions[0].score_per_segment, str(assessment.event['previous_time'])))
    claimed: set[int] = set()
    for assessment in candidates:
        available = [solution for solution in assessment.solutions if not any((index in claimed for index in solution.dash_indices))]
        if not available:
            assessment.status = 'dash_record_conflict'
            continue
        best = available[0]
        assessment.solutions = (best, *available[1:])
        assessment.status = 'recovered'
        claimed.update(best.dash_indices)
    return claimed

def recovered_rows(assessments: Sequence[EventAssessment], dash_records: pd.DataFrame) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for assessment in assessments:
        if assessment.status != 'recovered':
            continue
        solution = assessment.solutions[0]
        for sequence, dash_id in enumerate(solution.dash_indices, start=1):
            source = dash_records.iloc[dash_id]
            predicted_ns = solution.predicted_times_ns[sequence - 1]
            result.append({'event_id': assessment.event['event_id'], 'inferred_plate_code': assessment.event['plate_code'], 'confidence': assessment.confidence, 'selection_rule': 'minimum_joint_negative_log_likelihood_no_gap_rejection', 'dash_index': dash_id, 'source_row_number': int(source['source_row_number']), 'place_name': source['place_name'], 'raw_lane_dir': source['raw_lane_dir'], 'lane_dir': source['lane_dir'], 'pass_time': source['pass_time'], 'predicted_time': format_timestamp_ns(predicted_ns), 'time_residual_s': round(solution.residuals_s[sequence - 1], 6), 'missing_sequence': sequence, 'missing_node_count': solution.path.missing_count, 'path': display_path(solution.path), 'path_edge_distances_m': json_list([round(value, 3) for value in solution.path.edge_distances_m]), 'path_distance_m': round(solution.path.total_distance_m, 3), 'path_average_speed_kmh': round(solution.average_speed_kmh, 6), 'match_score': round(solution.total_score, 9), 'joint_negative_log_likelihood': round(solution.total_score, 9), 'score_per_missing_node': round(solution.score_per_missing_node, 9), 'score_per_segment': round(solution.score_per_segment, 9), 'segment_travel_times_s': json_list((round(value, 6) for value in solution.segment_travel_times_s)), 'segment_negative_log_likelihoods': json_list((round(value, 9) for value in solution.segment_negative_log_likelihoods)), 'segment_z_scores': json_list((round(value, 9) for value in solution.segment_z_scores)), 'segment_model_sources': json_list(solution.segment_model_sources), 'segment_model_sample_counts': json_list(solution.segment_model_sample_counts), 'max_absolute_segment_z_score': round(solution.max_absolute_segment_z_score, 9), 'score_gap': 'inf' if assessment.score_gap is not None and math.isinf(assessment.score_gap) else round(assessment.score_gap or 0.0, 9), 'previous_place': assessment.event['previous_place'], 'previous_lane_dir': assessment.event['previous_lane_dir'], 'previous_time': assessment.event['previous_time'], 'current_place': assessment.event['current_place'], 'current_lane_dir': assessment.event['current_lane_dir'], 'current_time': assessment.event['current_time'], 'tollgate_code': source['tollgate_code'], 'lane_index': source['lane_index'], 'cam_code': source['cam_code'], 'update_time': source['update_time'], 'backend_plate_code': source['backend_plate_code']})
    return result
