"""Public processing pipeline for pseudonymized LPR observations."""
from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from . import trajectory_engine as trajectory
from . import recovery_engine as recovery
from . import adaptive_hampel_engine as hampel


@dataclass(frozen=True)
class Settings:
    deduplication_seconds: float = 210
    maximum_speed_kmh: float = 120
    chunksize: int = 300000


class ObservationStore:
    """Adapt public identifiers to the numerical processing engines."""
    columns = ['tollgate_code', 'lane_index', 'lane_dir', 'plate_code',
               'plate_type', 'vehicle_type', 'cam_code', 'update_time',
               'pass_time', 'backend_plate_code', 'backend_plate_type', 'place_name']
    directions = {'E': '1', 'W': '2', 'S': '3', 'N': '4'}

    @classmethod
    def read(cls, path):
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        required = {'vehicle_id', 'intersection_id', 'approach_direction', 'pass_time'}
        if not required.issubset(frame):
            raise ValueError(f'{path.name}: required columns are {sorted(required)}')
        if not frame.approach_direction.isin(cls.directions).all():
            raise ValueError('approach_direction must be E, W, S, or N')
        frame = frame.rename(columns={'vehicle_id': 'plate_code', 'intersection_id': 'place_name'})
        frame['lane_dir'] = frame.approach_direction.map(cls.directions)
        if 'update_time' not in frame:
            frame['update_time'] = frame.pass_time
        for field in cls.columns:
            if field not in frame:
                frame[field] = ''
        for field in ['pass_time', 'update_time']:
            parsed = pd.to_datetime(frame[field], format='mixed', errors='raise', utc=True)
            frame[field] = parsed.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None).astype(str)
        return frame[cls.columns]

    @staticmethod
    def public(frame):
        result = frame[['plate_code', 'place_name', 'lane_dir', 'pass_time']].rename(
            columns={'plate_code': 'vehicle_id', 'place_name': 'intersection_id', 'lane_dir': 'approach_direction'})
        result['approach_direction'] = result.approach_direction.map({'1': 'E', '2': 'W', '3': 'S', '4': 'N'})
        result['pass_time'] = pd.to_datetime(result.pass_time, format='mixed').dt.tz_localize('Asia/Shanghai').astype(str)
        return result


class Deduplicator:
    def __init__(self, seconds=210):
        self.seconds = seconds

    def transform(self, frame):
        known = ~frame.plate_code.str.strip().isin(['', '-'])
        ordered = frame.loc[known].copy()
        ordered['_time'] = pd.to_datetime(ordered.pass_time, format='mixed')
        ordered['_update'] = pd.to_datetime(ordered.update_time, format='mixed')
        ordered = ordered.sort_values(['place_name', 'lane_dir', 'plate_code', '_time', '_update'],
                                     ascending=[True, True, True, False, False], kind='stable')
        keep = list(frame.index[~known])
        previous_key = previous_time = None
        for row in ordered.itertuples():
            key = (row.place_name, row.lane_dir, row.plate_code)
            time = pd.Timestamp(row.pass_time)
            if key != previous_key or (previous_time - time).total_seconds() > self.seconds:
                keep.append(row.Index)
                previous_key, previous_time = key, time
        return frame.loc[sorted(keep)].reset_index(drop=True)


class TrajectoryMiner:
    def __init__(self, topology, network_path, settings):
        self.topology, self.network_path, self.settings = topology, network_path, settings

    def run(self, observations, folder, day, lower=None):
        records, _ = trajectory.load_daily_records(observations, self.settings.chunksize)
        if lower is None:
            lower = trajectory.estimate_daily_saddle_lower_bound(
                records, self.topology, 15, self.settings.maximum_speed_kmh, .25, .75, day)[0]
        folder.mkdir(parents=True, exist_ok=True)
        chains, gaps = folder / 'chains.csv', folder / 'gaps.csv'
        with chains.open('w', encoding='utf-8', newline='') as chain_stream, gaps.open('w', encoding='utf-8', newline='') as gap_stream:
            trajectory.mine_trip_chains(records, self.topology, lower,
                self.settings.maximum_speed_kmh, day, chain_stream, gap_stream, io.StringIO(), io.StringIO())
        hampel.split_file(chains, self.network_path, {'lambda': 4, 'min_reference_samples': 20, 'recursive': False})
        return lower, chains, gaps


class IdentityRecoverer:
    def __init__(self, adjacency, settings):
        self.adjacency, self.settings = adjacency, settings
        self.distances = {(u, v): d for u, items in adjacency.items() for v, d in items}

    def parameters(self, lower):
        return recovery.Parameters(2, 40, self.settings.maximum_speed_kmh, 180, 0, 60, 30, 30., .15, 50, 100, 8, lower)

    def fit(self, observations, bounds):
        samples = {}
        for day, source in observations.items():
            recovery.build_travel_time_models(source, self.distances, self.parameters(bounds[day]),
                self.settings.chunksize, sample_store=samples, collect_only=True)
        day = next(iter(observations))
        self.models = recovery.build_travel_time_models(observations[day], self.distances,
            self.parameters(bounds[day]), self.settings.chunksize, sample_store=samples, fit_only=True)[0]

    def transform(self, source, gaps, lower):
        missing = recovery.load_dash_records(source, self.settings.chunksize)
        if missing.empty:
            frame = pd.read_csv(source, dtype=str, keep_default_na=False)
            return frame.loc[~frame.plate_code.str.strip().isin(['', '-'])].reset_index(drop=True)
        finder = recovery.PathFinder(self.adjacency, 2, 40)
        assessments, _ = recovery.assess_events(gaps, finder, recovery.DashIndex(missing), self.models, self.parameters(lower))
        recovery.assign_unique_dash_records(assessments)
        assignments = recovery.recovered_rows(assessments, missing)
        frame = pd.read_csv(source, dtype=str, keep_default_na=False)
        for row in assignments:
            frame.at[int(row['source_row_number']) - 2, 'plate_code'] = row['inferred_plate_code']
        return frame.loc[~frame.plate_code.str.strip().isin(['', '-'])].reset_index(drop=True)


class Pipeline:
    def __init__(self, input_dir, network, output_dir, settings=None):
        self.input_dir, self.network, self.output_dir = map(Path, [input_dir, network, output_dir])
        self.settings = settings or Settings()

    def run(self):
        from .states import TrafficStateBuilder
        sources = sorted(self.input_dir.glob('????-??-??.csv'))
        if not sources:
            raise ValueError('No daily YYYY-MM-DD.csv input files found')
        if self.output_dir.exists() and any(self.output_dir.iterdir()):
            raise ValueError('Choose an empty output directory to avoid mixing runs')
        network = pd.read_csv(self.network, dtype=str)
        keys = ['from_intersection_id', 'from_direction', 'to_intersection_id', 'to_direction', 'length_m']
        if not set(keys).issubset(network):
            raise ValueError(f'Topology requires {keys}')
        direction = {'E': '东', 'W': '西', 'S': '南', 'N': '北'}
        if not network.from_direction.isin(direction).all() or not network.to_direction.isin(direction).all():
            raise ValueError('Topology directions must be E/W/S/N')
        net = network.rename(columns=dict(zip(keys, ['upstream_name', 'upstream_direction', 'downstream_name', 'downstream_direction', 'distance'])))
        net['upstream_id'], net['downstream_id'] = net.upstream_name, net.downstream_name
        net.upstream_direction = net.upstream_direction.map(direction)
        net.downstream_direction = net.downstream_direction.map(direction)
        topology = {(r.upstream_name, r.upstream_direction, r.downstream_name, r.downstream_direction): float(r.distance) for r in net.itertuples()}
        if any(d <= 0 for d in topology.values()):
            raise ValueError('Link lengths must be positive')
        adjacency = {}
        for (u, a, v, b), length in topology.items():
            adjacency.setdefault((u, a), []).append(((v, b), length))
        with TemporaryDirectory(prefix='lpr_') as temporary:
            work = Path(temporary)
            net_path = work / 'network.csv'
            net.to_csv(net_path, index=False)
            miner = TrajectoryMiner(topology, net_path, self.settings)
            observations, bounds, gaps = {}, {}, {}
            for source in sources:
                day = source.stem
                frame = Deduplicator(self.settings.deduplication_seconds).transform(ObservationStore.read(source))
                observations[day] = work / f'{day}.csv'
                frame.to_csv(observations[day], index=False)
                bounds[day], _, gaps[day] = miner.run(observations[day], work / day, day)
            recoverer = IdentityRecoverer(adjacency, self.settings)
            recoverer.fit(observations, bounds)
            for day, source in observations.items():
                curated = recoverer.transform(source, gaps[day], bounds[day])
                path = work / f'{day}_curated.csv'
                curated.to_csv(path, index=False)
                _, chains, _ = miner.run(path, work / f'{day}_final', day, bounds[day])
                folder = self.output_dir / day
                folder.mkdir(parents=True, exist_ok=True)
                ObservationStore.public(curated).to_csv(folder / 'observations.csv', index=False)
                TrafficStateBuilder(network).write(curated, chains, folder, day)
