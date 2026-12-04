"""Trajectory tables and multi-resolution traffic states."""
import json
import pandas as pd


class TrafficStateBuilder:
    def __init__(self, network):
        self.links = network[['from_intersection_id', 'to_intersection_id', 'length_m']].drop_duplicates().reset_index(drop=True)
        self.links.insert(0, 'link_id', [f'L{i + 1:04d}' for i in range(len(self.links))])
        self.ids = {(r.from_intersection_id, r.to_intersection_id): r.link_id for r in self.links.itertuples()}

    def write(self, observations, chain_file, output, day):
        points, summaries, samples = [], [], []
        for row in pd.read_csv(chain_file, dtype=str).itertuples():
            places = json.loads(row.place_sequence)
            if len(set(places)) < 2:
                continue
            times = pd.to_datetime(json.loads(row.pass_time_sequence), format='mixed')
            directions = json.loads(row.lane_dir_sequence)
            summaries.append([row.trip_id, row.plate_code, times[0], times[-1], places[0], places[-1], len(places)])
            for index, (place, direction, time) in enumerate(zip(places, directions, times), 1):
                points.append([row.trip_id, row.plate_code, index, place, direction, time])
            for index in range(len(places) - 1):
                samples.append([self.ids[(places[index], places[index + 1])], times[index], times[index + 1], (times[index + 1] - times[index]).total_seconds()])
        trips = pd.DataFrame(summaries, columns=['trajectory_id', 'vehicle_id', 'start_time', 'end_time', 'origin_id', 'destination_id', 'record_count'])
        point_table = pd.DataFrame(points, columns=['trajectory_id', 'vehicle_id', 'sequence_index', 'intersection_id', 'approach_direction', 'pass_time'])
        point_table['approach_direction'] = point_table.approach_direction.replace({'东': 'E', '西': 'W', '南': 'S', '北': 'N', '1': 'E', '2': 'W', '3': 'S', '4': 'N'})
        times = pd.DataFrame(samples, columns=['link_id', 'entry_time', 'exit_time', 'travel_time_s'])
        times.insert(0, 'sample_id', [f'{day}_{i + 1}' for i in range(len(times))])
        trips['duration_s'] = (pd.to_datetime(trips.end_time) - pd.to_datetime(trips.start_time)).dt.total_seconds()
        for frame, name in [(trips, 'trajectories'), (point_table, 'trajectory_points'), (times, 'travel_time_samples')]:
            frame.to_csv(output / f'{name}.csv', index=False)
        self.links.to_csv(output / 'links.csv', index=False)
        observations = observations.copy()
        observations['pass_time'] = pd.to_datetime(observations.pass_time, format='mixed')
        for minutes in (5, 15, 60):
            frequency = f'{minutes}min'
            folder = output / frequency
            folder.mkdir()
            flow = observations.assign(window_start=observations.pass_time.dt.floor(frequency)).groupby(['window_start', 'place_name', 'lane_dir']).size().rename('vehicle_count').reset_index()
            flow = flow.rename(columns={'place_name': 'intersection_id', 'lane_dir': 'approach_direction'})
            flow.approach_direction = flow.approach_direction.replace({'1': 'E', '2': 'W', '3': 'S', '4': 'N'})
            od = trips.assign(window_start=pd.to_datetime(trips.start_time).dt.floor(frequency)).groupby(['window_start', 'origin_id', 'destination_id']).size().rename('trajectory_count').reset_index()
            travel = times.assign(window_start=pd.to_datetime(times.entry_time).dt.floor(frequency)).groupby(['window_start', 'link_id']).travel_time_s.agg(sample_count='count', mean_travel_time_s='mean', median_travel_time_s='median', std_travel_time_s='std', min_travel_time_s='min', max_travel_time_s='max', p95_travel_time_s=lambda x: x.quantile(.95)).reset_index()
            for table, name in [(flow, 'traffic_flow'), (od, 'od'), (travel, 'travel_time')]:
                table.insert(1, 'window_end', table.window_start + pd.Timedelta(minutes=minutes))
                table.to_csv(folder / f'{name}.csv', index=False)
