from __future__ import annotations
import argparse
import csv
import json
import math
from array import array
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, TextIO
import pandas as pd

def _parse_datetime(*args, **kwargs):
    """Accept both second and sub-second timestamps consistently in pandas 2+."""
    kwargs.setdefault('format', 'mixed')
    return pd.to_datetime(*args, **kwargs)
LANE_DIR_TO_CN = {'1': '东', '2': '西', '3': '南', '4': '北', '东': '东', '西': '西', '南': '南', '北': '北'}
INPUT_COLUMNS = ['plate_code', 'place_name', 'lane_dir', 'pass_time']
INTERNAL_COLUMNS = INPUT_COLUMNS + ['raw_lane_dir', 'source_row_number']
CHAIN_COLUMNS = ['trip_id', 'plate_code', 'start_time', 'end_time', 'record_count', 'transition_count', 'duration_s', 'total_distance_m', 'mean_speed_kmh', 'place_sequence', 'lane_dir_sequence', 'pass_time_sequence', 'distance_sequence_m', 'speed_sequence_kmh']
SPLIT_COLUMNS = ['event_id', 'plate_code', 'previous_source_row_number', 'previous_place', 'previous_raw_lane_dir', 'previous_lane_dir', 'previous_time', 'current_source_row_number', 'current_place', 'current_raw_lane_dir', 'current_lane_dir', 'current_time', 'time_gap_s', 'distance_m', 'speed_kmh', 'reason']
LOW_SPEED_EVENT_COLUMNS = SPLIT_COLUMNS + ['transition_mid_time', 'transition_mid_hour_of_day', 'speed_threshold_kmh']
TopologyKey = tuple[str, str, str, str]

@dataclass
class LoadStatistics:
    raw_records: int = 0
    records_after_lane_dir_filter: int = 0
    removed_invalid_lane_dir_records: int = 0
    missing_plate_records: int = 0
    blank_plate_records: int = 0
    dash_plate_records: int = 0
    invalid_plate_records: int = 0
    invalid_place_records: int = 0
    invalid_time_records: int = 0
    valid_records: int = 0

@dataclass
class DayStatistics:
    trip_chains: int = 0
    singleton_chains: int = 0
    multi_record_chains: int = 0
    accepted_transitions: int = 0
    records_written: int = 0

@dataclass
class LengthAccumulator:
    chain_count: int = 0
    total_duration_s: float = 0.0
    total_distance_m: float = 0.0

@dataclass
class LowSpeedHourlyAccumulator:
    event_count: int = 0
    total_speed_kmh: float = 0.0
    min_speed_kmh: float | None = None
    max_speed_kmh: float | None = None
    total_time_gap_s: float = 0.0
    total_distance_m: float = 0.0

    def add(self, speed_kmh: float, time_gap_s: float, distance_m: float) -> None:
        self.event_count += 1
        self.total_speed_kmh += speed_kmh
        self.total_time_gap_s += time_gap_s
        self.total_distance_m += distance_m
        if self.min_speed_kmh is None or speed_kmh < self.min_speed_kmh:
            self.min_speed_kmh = speed_kmh
        if self.max_speed_kmh is None or speed_kmh > self.max_speed_kmh:
            self.max_speed_kmh = speed_kmh

@dataclass(frozen=True)
class Observation:
    plate_code: str
    place_name: str
    lane_dir: str | None
    pass_time: pd.Timestamp
    raw_lane_dir: str | None
    source_row_number: int

@dataclass
class ChainBuffer:
    observations: list[Observation]
    distances_m: list[float]
    speeds_kmh: list[float]

    @classmethod
    def start(cls, observation: Observation) -> 'ChainBuffer':
        return cls(observations=[observation], distances_m=[], speeds_kmh=[])

    def append(self, observation: Observation, distance_m: float, speed_kmh: float) -> None:
        self.observations.append(observation)
        self.distances_m.append(distance_m)
        self.speeds_kmh.append(speed_kmh)

def normalize_place_name(value: Any) -> str:
    """Normalize whitespace without changing the substantive place name."""
    if pd.isna(value):
        return ''
    return ''.join(str(value).split())

def normalize_direction(value: Any) -> str | None:
    """Map raw lane direction values (1/2/3/4 or Chinese) to Chinese."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text.endswith('.0'):
        text = text[:-2]
    return LANE_DIR_TO_CN.get(text)

def format_timestamp(value: pd.Timestamp) -> str:
    """Keep millisecond precision used by the source pass_time field."""
    return value.isoformat(sep=' ', timespec='milliseconds')

def hour_of_day(value: pd.Timestamp) -> float:
    return value.hour + value.minute / 60.0 + value.second / 3600.0 + value.microsecond / 3600000000.0

def optional_text(value: Any) -> str | None:
    if pd.isna(value):
        return None
    return str(value)

def validate_input_header(csv_file: Path) -> None:
    columns = set(pd.read_csv(csv_file, nrows=0).columns)
    missing = sorted(set(INPUT_COLUMNS) - columns)
    if missing:
        raise ValueError(f'{csv_file} is missing required columns: {missing}')

def load_daily_records(csv_file: Path, chunksize: int) -> tuple[pd.DataFrame, LoadStatistics]:
    """Load one day in chunks, retaining only fields needed for trip mining."""
    validate_input_header(csv_file)
    stats = LoadStatistics()
    frames: list[pd.DataFrame] = []
    reader = pd.read_csv(csv_file, usecols=INPUT_COLUMNS, dtype={'plate_code': 'string', 'place_name': 'string', 'lane_dir': 'string', 'pass_time': 'string'}, chunksize=chunksize)
    for chunk in reader:
        first_source_row = stats.raw_records + 2
        chunk['source_row_number'] = range(first_source_row, first_source_row + len(chunk))
        stats.raw_records += len(chunk)
        missing_plate = chunk['plate_code'].isna()
        chunk['plate_code'] = chunk['plate_code'].str.strip()
        blank_plate = ~missing_plate & chunk['plate_code'].eq('')
        dash_plate = ~missing_plate & chunk['plate_code'].eq('-')
        invalid_plate = missing_plate | blank_plate | dash_plate
        stats.missing_plate_records += int(missing_plate.sum())
        stats.blank_plate_records += int(blank_plate.sum())
        stats.dash_plate_records += int(dash_plate.sum())
        stats.invalid_plate_records += int(invalid_plate.sum())
        chunk['place_name'] = chunk['place_name'].map(normalize_place_name)
        valid_place = chunk['place_name'].ne('')
        stats.invalid_place_records += int((~valid_place).sum())
        chunk = chunk.loc[~invalid_plate & valid_place].copy()
        chunk['pass_time'] = _parse_datetime(chunk['pass_time'], errors='coerce')
        valid_time = chunk['pass_time'].notna()
        stats.invalid_time_records += int((~valid_time).sum())
        chunk = chunk.loc[valid_time].copy()
        chunk['raw_lane_dir'] = chunk['lane_dir']
        chunk['lane_dir'] = chunk['lane_dir'].map(normalize_direction)
        if chunk['lane_dir'].isna().any():
            raise RuntimeError(f'Invalid lane_dir remained after source filtering: {csv_file}')
        frames.append(chunk[INTERNAL_COLUMNS])
    if frames:
        records = pd.concat(frames, ignore_index=True)
        records = records.sort_values(['plate_code', 'pass_time'], kind='mergesort').reset_index(drop=True)
    else:
        records = pd.DataFrame(columns=INTERNAL_COLUMNS)
    stats.valid_records = len(records)
    return (records, stats)

def format_minute_of_day(value: int) -> str:
    hour, minute = divmod(value, 60)
    return f'{hour:02d}:{minute:02d}'

def gaussian_log_density(values: Any, mean: float, variance: float) -> Any:
    import numpy as np
    return -0.5 * np.log(2 * np.pi * variance) - 0.5 * (values - mean) ** 2 / variance

def normal_density(values: Any, mean: float, variance: float) -> Any:
    import numpy as np
    return np.exp(gaussian_log_density(values, mean, variance))

def fit_two_component_gmm(log_speeds: Any) -> dict[str, Any]:
    """Fit deterministic one- and two-component Gaussian models."""
    import numpy as np
    n = len(log_speeds)
    overall_mean = float(np.mean(log_speeds))
    overall_variance = max(float(np.var(log_speeds)), 0.0001)
    one_log_likelihood = float(np.sum(gaussian_log_density(log_speeds, overall_mean, overall_variance)))
    one_bic = 2 * math.log(n) - 2 * one_log_likelihood
    best: dict[str, Any] | None = None
    for low_q, high_q in ((0.03, 0.55), (0.08, 0.65), (0.2, 0.8), (0.35, 0.85)):
        means = np.quantile(log_speeds, [low_q, high_q]).astype(float)
        variances = np.array([overall_variance * 0.5, overall_variance * 0.5], dtype=float)
        weights = np.array([0.25, 0.75], dtype=float)
        previous_log_likelihood = -np.inf
        log_likelihood = -np.inf
        for _ in range(300):
            log_weighted = np.column_stack([np.log(max(weights[index], 1e-12)) + gaussian_log_density(log_speeds, means[index], variances[index]) for index in range(2)])
            log_normalizer = np.logaddexp(log_weighted[:, 0], log_weighted[:, 1])
            log_likelihood = float(np.sum(log_normalizer))
            responsibilities = np.exp(log_weighted - log_normalizer[:, None])
            effective_counts = responsibilities.sum(axis=0)
            weights = np.maximum(effective_counts / n, 1e-06)
            weights /= weights.sum()
            means = np.sum(responsibilities * log_speeds[:, None], axis=0) / effective_counts
            variances = np.array([np.sum(responsibilities[:, index] * (log_speeds - means[index]) ** 2) / effective_counts[index] for index in range(2)])
            variances = np.maximum(variances, 0.0001)
            if abs(log_likelihood - previous_log_likelihood) < 1e-07:
                break
            previous_log_likelihood = log_likelihood
        order = np.argsort(means)
        candidate = {'means': means[order], 'variances': variances[order], 'weights': weights[order], 'log_likelihood': log_likelihood}
        if best is None or log_likelihood > best['log_likelihood']:
            best = candidate
    if best is None:
        raise RuntimeError('Two-component fit did not produce a result.')
    best['one_bic'] = one_bic
    best['two_bic'] = 5 * math.log(n) - 2 * best['log_likelihood']
    best['bic_improvement'] = one_bic - best['two_bic']
    return best

def add_boundary_peaks(density: Any, internal_peaks: Any) -> Any:
    import numpy as np
    peak_indexes = list(map(int, internal_peaks))
    if len(density) > 1 and density[0] > density[1]:
        peak_indexes.append(0)
    if len(density) > 1 and density[-1] > density[-2]:
        peak_indexes.append(len(density) - 1)
    return np.array(sorted(set(peak_indexes)), dtype=int)

def select_peaks_and_saddle(speed_grid: Any, density: Any, intersection_kmh: float | None) -> tuple[float | None, float | None, float | None, float | None]:
    import numpy as np
    from scipy.signal import find_peaks
    if intersection_kmh is None or not np.any(density > 0):
        return (None, None, None, None)
    prominence = float(np.max(density)) * 0.002
    internal_peaks, _ = find_peaks(density, prominence=prominence, distance=max(1, int(round(0.75 / (speed_grid[1] - speed_grid[0])))))
    peak_indexes = add_boundary_peaks(density, internal_peaks)
    intersection_index = int(np.argmin(np.abs(speed_grid - intersection_kmh)))
    left = peak_indexes[peak_indexes < intersection_index]
    right = peak_indexes[peak_indexes > intersection_index]
    if not len(left) or not len(right):
        return (None, None, None, None)
    left_index = int(left[np.argmax(density[left])])
    right_index = int(right[np.argmax(density[right])])
    if right_index - left_index < 2:
        return (None, None, None, None)
    saddle_index = left_index + int(np.argmin(density[left_index:right_index + 1]))
    lower_peak_density = min(float(density[left_index]), float(density[right_index]))
    valley_depth = 1.0 - float(density[saddle_index]) / lower_peak_density if lower_peak_density > 0 else None
    return (float(speed_grid[left_index]), float(speed_grid[saddle_index]), float(speed_grid[right_index]), valley_depth)

def analyze_speed_window(speeds: Any, max_speed_kmh: float, bin_width_kmh: float, smoothing_bandwidth_kmh: float) -> dict[str, Any]:
    import numpy as np
    from scipy.ndimage import gaussian_filter1d
    edges = np.arange(0.0, max_speed_kmh + bin_width_kmh, bin_width_kmh)
    centers = (edges[:-1] + edges[1:]) / 2
    if len(speeds):
        empirical_density, _ = np.histogram(speeds, bins=edges, density=True)
        empirical_density = gaussian_filter1d(empirical_density, sigma=smoothing_bandwidth_kmh / bin_width_kmh, mode='nearest')
    else:
        empirical_density = np.zeros(len(centers), dtype=float)
    result: dict[str, Any] = {'centers': centers, 'empirical_density': empirical_density, 'component_densities': None, 'mixture_density': None, 'one_bic': None, 'two_bic': None, 'bic_improvement': None, 'weights': None, 'component_means_kmh': None, 'intersection_kmh': None, 'low_mode_kmh': None, 'saddle_kmh': None, 'high_mode_kmh': None, 'valley_depth': None, 'status': 'insufficient_sample'}
    if len(speeds) < 200:
        return result
    fit = fit_two_component_gmm(np.log1p(speeds))
    z_grid = np.log1p(centers)
    component_densities = np.vstack([fit['weights'][index] * normal_density(z_grid, fit['means'][index], fit['variances'][index]) / (1 + centers) for index in range(2)])
    mixture_density = component_densities.sum(axis=0)
    component_difference = fit['weights'][0] * normal_density(z_grid, fit['means'][0], fit['variances'][0]) - fit['weights'][1] * normal_density(z_grid, fit['means'][1], fit['variances'][1])
    mean_low = float(np.expm1(fit['means'][0]))
    mean_high = float(np.expm1(fit['means'][1]))
    between_means = (centers >= mean_low) & (centers <= mean_high)
    candidate_indexes = np.flatnonzero(between_means[:-1] & between_means[1:] & (component_difference[:-1] * component_difference[1:] <= 0))
    intersection_kmh: float | None = None
    if len(candidate_indexes):
        index = int(candidate_indexes[0])
        y0 = component_difference[index]
        y1 = component_difference[index + 1]
        fraction = abs(y0) / (abs(y0) + abs(y1)) if y0 != y1 else 0.5
        intersection_kmh = float(centers[index] + fraction * (centers[index + 1] - centers[index]))
    low_mode, saddle, high_mode, valley_depth = select_peaks_and_saddle(centers, empirical_density, intersection_kmh)
    strong_bic = fit['bic_improvement'] >= 10
    adequate_components = float(np.min(fit['weights'])) >= 0.02
    if saddle is not None and strong_bic and adequate_components:
        status = 'clear_bimodal' if valley_depth is not None and valley_depth >= 0.2 else 'weak_bimodal'
    elif saddle is not None:
        status = 'visual_saddle_without_strong_model_support'
    else:
        status = 'no_observable_saddle'
    result.update({'component_densities': component_densities, 'mixture_density': mixture_density, 'one_bic': fit['one_bic'], 'two_bic': fit['two_bic'], 'bic_improvement': fit['bic_improvement'], 'weights': fit['weights'], 'component_means_kmh': np.array([mean_low, mean_high]), 'intersection_kmh': intersection_kmh, 'low_mode_kmh': low_mode, 'saddle_kmh': saddle, 'high_mode_kmh': high_mode, 'valley_depth': valley_depth, 'status': status})
    return result

def rounded_or_blank(value: float | None, digits: int=6) -> Any:
    import numpy as np
    return '' if value is None or not np.isfinite(value) else round(value, digits)

def estimate_daily_saddle_lower_bound(records: pd.DataFrame, topology: Mapping[TopologyKey, float], window_minutes: int, max_speed_kmh: float, bin_width_kmh: float, smoothing_bandwidth_kmh: float, day_label: str) -> tuple[float, list[array], list[dict[str, Any]], list[dict[str, Any]], int, Counter[str]]:
    """Return the minimum clear-window empirical saddle for one day."""
    import numpy as np
    window_count = 1440 // window_minutes
    window_speeds = [array('d') for _ in range(window_count)]
    excluded: Counter[str] = Counter()
    for _, group in records.groupby('plate_code', sort=False):
        iterator = group.itertuples(index=False)
        previous = next(iterator, None)
        if previous is None:
            continue
        for current in iterator:
            time_gap_s = (current.pass_time - previous.pass_time).total_seconds()
            if time_gap_s <= 0:
                excluded['non_positive_time_gap'] += 1
                previous = current
                continue
            distance_m = topology.get((previous.place_name, previous.lane_dir, current.place_name, current.lane_dir))
            if distance_m is None:
                excluded['topology_disconnected'] += 1
                previous = current
                continue
            speed_kmh = distance_m / time_gap_s * 3.6
            if not 0.0 < speed_kmh <= max_speed_kmh:
                excluded['speed_above_upper_bound'] += 1
                previous = current
                continue
            midpoint = previous.pass_time + (current.pass_time - previous.pass_time) / 2
            midpoint_minute = midpoint.hour * 60 + midpoint.minute + midpoint.second / 60 + midpoint.microsecond / 60000000
            window_index = min(int(midpoint_minute // window_minutes), window_count - 1)
            window_speeds[window_index].append(speed_kmh)
            previous = current
    analyses: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for window_index, values in enumerate(window_speeds):
        speeds = np.frombuffer(values, dtype=np.float64)
        analysis = analyze_speed_window(speeds, max_speed_kmh, bin_width_kmh, smoothing_bandwidth_kmh)
        analyses.append(analysis)
        start_minute = window_index * window_minutes
        end_minute = start_minute + window_minutes
        weights = analysis['weights']
        means = analysis['component_means_kmh']
        rows.append({'date': day_label, 'window_index': window_index, 'window_start': format_minute_of_day(start_minute), 'window_end': format_minute_of_day(end_minute), 'window_minutes': window_minutes, 'sample_count': len(speeds), 'one_component_bic': rounded_or_blank(analysis['one_bic']), 'two_component_bic': rounded_or_blank(analysis['two_bic']), 'bic_improvement_1_vs_2': rounded_or_blank(analysis['bic_improvement']), 'low_component_weight': '' if weights is None else round(float(weights[0]), 6), 'high_component_weight': '' if weights is None else round(float(weights[1]), 6), 'low_component_mean_kmh': '' if means is None else round(float(means[0]), 6), 'high_component_mean_kmh': '' if means is None else round(float(means[1]), 6), 'component_intersection_kmh': rounded_or_blank(analysis['intersection_kmh']), 'empirical_low_mode_kmh': rounded_or_blank(analysis['low_mode_kmh']), 'empirical_saddle_kmh': rounded_or_blank(analysis['saddle_kmh']), 'empirical_high_mode_kmh': rounded_or_blank(analysis['high_mode_kmh']), 'valley_depth': rounded_or_blank(analysis['valley_depth']), 'bimodality_status': analysis['status'], 'eligible_for_daily_lower_bound': False, 'daily_saddle_lower_bound_kmh': '', 'time_basis': 'transition_mid_time'})
    eligible_values = [float(row['empirical_saddle_kmh']) for row in rows if row['bimodality_status'] == 'clear_bimodal' and row['empirical_saddle_kmh'] != '']
    if not eligible_values:
        raise ValueError(f'[{day_label}] No clear-bimodal window had an observable saddle point; the daily lower bound cannot be estimated.')
    daily_lower_kmh = min(eligible_values)
    for row in rows:
        row['eligible_for_daily_lower_bound'] = row['bimodality_status'] == 'clear_bimodal' and row['empirical_saddle_kmh'] != ''
        row['daily_saddle_lower_bound_kmh'] = round(daily_lower_kmh, 6)
    calibration_count = sum((len(values) for values in window_speeds))
    return (daily_lower_kmh, window_speeds, analyses, rows, calibration_count, excluded)

def classify_transition(previous: Observation, current: Observation, topology: Mapping[TopologyKey, float], min_speed_kmh: float, max_speed_kmh: float) -> tuple[str | None, float, float | None, float | None]:
    """Return (split reason, time gap, distance, speed)."""
    time_gap_s = (current.pass_time - previous.pass_time).total_seconds()
    if time_gap_s <= 0:
        return ('non_positive_time_gap', time_gap_s, None, None)
    if previous.lane_dir is None or current.lane_dir is None:
        return ('invalid_lane_dir', time_gap_s, None, None)
    key: TopologyKey = (previous.place_name, previous.lane_dir, current.place_name, current.lane_dir)
    distance_m = topology.get(key)
    if distance_m is None:
        return ('topology_disconnected', time_gap_s, None, None)
    speed_kmh = distance_m / time_gap_s * 3.6
    if speed_kmh < min_speed_kmh and (not math.isclose(speed_kmh, min_speed_kmh, rel_tol=1e-09, abs_tol=1e-09)):
        return ('speed_below_threshold', time_gap_s, distance_m, speed_kmh)
    if speed_kmh > max_speed_kmh and (not math.isclose(speed_kmh, max_speed_kmh, rel_tol=1e-09, abs_tol=1e-09)):
        return ('speed_above_threshold', time_gap_s, distance_m, speed_kmh)
    return (None, time_gap_s, distance_m, speed_kmh)

def chain_to_row(chain: ChainBuffer, trip_id: str) -> list[Any]:
    observations = chain.observations
    first = observations[0]
    last = observations[-1]
    duration_s = (last.pass_time - first.pass_time).total_seconds()
    total_distance_m = sum(chain.distances_m)
    mean_speed_kmh = total_distance_m / duration_s * 3.6 if duration_s > 0 else None
    return [trip_id, first.plate_code, format_timestamp(first.pass_time), format_timestamp(last.pass_time), len(observations), len(chain.distances_m), round(duration_s, 3), round(total_distance_m, 3), rounded_or_blank(mean_speed_kmh), json.dumps([item.place_name for item in observations], ensure_ascii=False), json.dumps([item.lane_dir for item in observations], ensure_ascii=False), json.dumps([format_timestamp(item.pass_time) for item in observations], ensure_ascii=False), json.dumps([round(value, 3) for value in chain.distances_m], ensure_ascii=False), json.dumps([round(value, 3) for value in chain.speeds_kmh], ensure_ascii=False)]

def split_to_row(event_id: str, previous: Observation, current: Observation, time_gap_s: float, distance_m: float | None, speed_kmh: float | None, reason: str) -> list[Any]:
    return [event_id, previous.plate_code, previous.source_row_number, previous.place_name, previous.raw_lane_dir or '', previous.lane_dir or '', format_timestamp(previous.pass_time), current.source_row_number, current.place_name, current.raw_lane_dir or '', current.lane_dir or '', format_timestamp(current.pass_time), round(time_gap_s, 3), rounded_or_blank(distance_m), rounded_or_blank(speed_kmh), reason]

def write_chain(writer: csv.writer, chain: ChainBuffer, day_label: str, stats: DayStatistics, length_statistics: dict[int, LengthAccumulator], scatter_hours: array, scatter_speeds: array) -> None:
    record_count = len(chain.observations)
    first = chain.observations[0]
    last = chain.observations[-1]
    duration_s = (last.pass_time - first.pass_time).total_seconds()
    total_distance_m = sum(chain.distances_m)
    stats.trip_chains += 1
    stats.records_written += record_count
    bucket = length_statistics.setdefault(record_count, LengthAccumulator())
    bucket.chain_count += 1
    bucket.total_duration_s += duration_s
    bucket.total_distance_m += total_distance_m
    if record_count == 1:
        stats.singleton_chains += 1
    else:
        stats.multi_record_chains += 1
        if duration_s > 0:
            mean_speed_kmh = total_distance_m / duration_s * 3.6
            scatter_hours.append(hour_of_day(first.pass_time))
            scatter_speeds.append(mean_speed_kmh)
    trip_id = f'{day_label}_{stats.trip_chains:09d}'
    chain_row = chain_to_row(chain, trip_id)
    writer.writerow(chain_row)

def mine_trip_chains(records: pd.DataFrame, topology: Mapping[TopologyKey, float], min_speed_kmh: float, max_speed_kmh: float, day_label: str, chain_stream: TextIO, split_stream: TextIO, non_positive_stream: TextIO, low_speed_stream: TextIO) -> tuple[DayStatistics, Counter[str], dict[int, LengthAccumulator], list[LowSpeedHourlyAccumulator], array, array, array, array, array, array]:
    """Mine trips and stream chain, split, and anomaly outputs."""
    chain_writer = csv.writer(chain_stream, lineterminator='\n')
    split_writer = csv.writer(split_stream, lineterminator='\n')
    non_positive_writer = csv.writer(non_positive_stream, lineterminator='\n')
    low_speed_writer = csv.writer(low_speed_stream, lineterminator='\n')
    chain_writer.writerow(CHAIN_COLUMNS)
    split_writer.writerow(SPLIT_COLUMNS)
    non_positive_writer.writerow(SPLIT_COLUMNS)
    low_speed_writer.writerow(LOW_SPEED_EVENT_COLUMNS)
    stats = DayStatistics()
    split_reasons: Counter[str] = Counter()
    length_statistics: dict[int, LengthAccumulator] = {}
    low_speed_hourly = [LowSpeedHourlyAccumulator() for _ in range(24)]
    split_event_count = 0
    scatter_hours = array('d')
    scatter_speeds = array('d')
    low_speed_hours = array('d')
    low_speed_values = array('d')
    accepted_speed_hours = array('d')
    accepted_speed_values = array('d')
    for plate_code, group in records.groupby('plate_code', sort=False):
        iterator = group.itertuples(index=False)
        first_row = next(iterator, None)
        if first_row is None:
            continue
        previous = Observation(plate_code=str(plate_code), place_name=first_row.place_name, lane_dir=first_row.lane_dir, pass_time=first_row.pass_time, raw_lane_dir=optional_text(first_row.raw_lane_dir), source_row_number=int(first_row.source_row_number))
        chain = ChainBuffer.start(previous)
        for row in iterator:
            current = Observation(plate_code=str(plate_code), place_name=row.place_name, lane_dir=row.lane_dir, pass_time=row.pass_time, raw_lane_dir=optional_text(row.raw_lane_dir), source_row_number=int(row.source_row_number))
            reason, time_gap_s, distance_m, speed_kmh = classify_transition(previous, current, topology, min_speed_kmh, max_speed_kmh)
            if reason is None:
                assert distance_m is not None and speed_kmh is not None
                chain.append(current, distance_m, speed_kmh)
                stats.accepted_transitions += 1
                midpoint = previous.pass_time + (current.pass_time - previous.pass_time) / 2
                accepted_speed_hours.append(hour_of_day(midpoint))
                accepted_speed_values.append(speed_kmh)
            else:
                write_chain(chain_writer, chain, day_label, stats, length_statistics, scatter_hours, scatter_speeds)
                split_event_count += 1
                split_reasons[reason] += 1
                event_id = f'{day_label}_split_{split_event_count:09d}'
                split_row = split_to_row(event_id, previous, current, time_gap_s, distance_m, speed_kmh, reason)
                split_writer.writerow(split_row)
                if reason == 'non_positive_time_gap':
                    non_positive_writer.writerow(split_row)
                if reason == 'speed_below_threshold':
                    assert distance_m is not None and speed_kmh is not None
                    midpoint = previous.pass_time + (current.pass_time - previous.pass_time) / 2
                    low_speed_writer.writerow(split_row + [format_timestamp(midpoint), round(hour_of_day(midpoint), 6), min_speed_kmh])
                    low_speed_hourly[midpoint.hour].add(speed_kmh, time_gap_s, distance_m)
                    low_speed_hours.append(hour_of_day(midpoint))
                    low_speed_values.append(speed_kmh)
                chain = ChainBuffer.start(current)
            previous = current
        write_chain(chain_writer, chain, day_label, stats, length_statistics, scatter_hours, scatter_speeds)
    if stats.records_written != len(records):
        raise RuntimeError(f'Internal consistency error: output chain records ({stats.records_written}) != valid input records ({len(records)}).')
    return (stats, split_reasons, length_statistics, low_speed_hourly, scatter_hours, scatter_speeds, low_speed_hours, low_speed_values, accepted_speed_hours, accepted_speed_values)
