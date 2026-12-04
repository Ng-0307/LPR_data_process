"""One-pass, neighbor-supported upper Hampel split of saddle-mined chains.

No record deletion and no recursive screening. Independent of public exports.
"""
import csv, json, heapq
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

def classify(t, v, n=20, scale=4.0):
    flags = np.zeros(len(t), bool)
    sufficient = flags.copy()
    for i in range(len(t)):
        lo = np.searchsorted(t, t[i] - 900000000000, 'left')
        hi = np.searchsorted(t, t[i] + 900000000000, 'right')
        if hi - lo - 1 < n:
            continue
        delta = np.abs(t[lo:hi] - t[i])
        other = np.arange(lo, hi) != i
        radius = 150000000000
        if ((delta <= radius) & other).sum() < n:
            radius = max(radius, np.partition(delta[other], n - 1)[n - 1])
        values = v[lo:hi][other & (delta <= radius)]
        med = np.median(values)
        mad = np.median(abs(values - med))
        sufficient[i] = True
        flags[i] = v[i] > med + scale * 1.4826 * mad
    return (flags, sufficient)

def split_file(chain_path, network_path, parameters):
    """Atomically replace chains only after point/edge conservation checks."""
    if parameters.get('recursive', False):
        raise ValueError('Only one simultaneous pass is supported')
    n = int(parameters['min_reference_samples'])
    scale = float(parameters['lambda'])
    assert n == 20 and scale == 4, 'Production setting fixed by approved experiment'
    net = pd.read_csv(network_path, dtype={'upstream_id': str, 'downstream_id': str, 'upstream_name': str, 'downstream_name': str})
    names = {**dict(zip(net.upstream_name, net.upstream_id)), **dict(zip(net.downstream_name, net.downstream_id))}
    edges = net[['upstream_id', 'downstream_id', 'distance']].drop_duplicates().sort_values(['upstream_id', 'downstream_id'])
    lengths = {(r.upstream_id, r.downstream_id): float(r.distance) for r in edges.itertuples()}
    samples = []
    point_count = 0
    original_chains = 0
    original_multi = 0
    with Path(chain_path).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            original_chains += 1
            places = json.loads(row['place_sequence'])
            times = [datetime.fromisoformat(x) for x in json.loads(row['pass_time_sequence'])]
            point_count += len(places)
            original_multi += len(set(places)) >= 2
            for k in range(len(places) - 1):
                pair = (names[places[k]], names[places[k + 1]])
                assert pair in lengths
                delta = times[k] - datetime(1970, 1, 1)
                ns = ((delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds) * 1000
                samples.append((row['trip_id'], k, pair, ns, (times[k + 1] - times[k]).total_seconds()))
    data = pd.DataFrame(samples, columns=['trip_id', 'position', 'link', 'time_ns', 'travel_time_s'])
    del samples
    observed_nodes = {v for pair in data.link for v in pair}
    internal = {k: d for k, d in lengths.items() if set(k) <= observed_nodes}
    assert all((k in internal for k in data.link))
    neighbors = {}
    ordered = list(lengths)
    rank = {k: i for i, k in enumerate(ordered)}
    for link in internal:
        dist = {link: 0.0}
        queue = [(0.0, link)]
        while queue:
            cost, k = heapq.heappop(queue)
            if cost != dist[k]:
                continue
            for other in internal:
                if other == k or not set(k) & set(other):
                    continue
                proposal = cost + (internal[k] + internal[other]) / 2
                if proposal < dist.get(other, float('inf')):
                    dist[other] = proposal
                    heapq.heappush(queue, (proposal, other))
        neighbors[link] = [k for _, _, k in sorted(((v, rank[k], k) for k, v in dist.items() if k != link))[:6]]
    groups = {k: g.sort_values(['time_ns'], kind='stable') for k, g in data.groupby('link')}
    cut = np.zeros(len(data), bool)
    evaluated = cut.copy()
    for link, g in groups.items():
        flags, valid = classify(g.time_ns.to_numpy(), g.travel_time_s.to_numpy(), n, scale)
        cut[g.index] = flags
        evaluated[g.index] = valid
    local_count = int(cut.sum())
    local_cut = cut.copy()
    borrowed = 0
    for link, g in groups.items():
        gray = g.loc[~evaluated[g.index]]
        if gray.empty:
            continue
        pool = pd.concat([groups[k].loc[~local_cut[groups[k].index]].assign(equivalent=groups[k].travel_time_s * lengths[link] / lengths[k]) for k in [link] + neighbors[link] if k in groups]).sort_values('time_ns', kind='stable')
        pt = pool.time_ns.to_numpy()
        pv = pool.equivalent.to_numpy()
        pi = pool.index.to_numpy()
        for row in gray.itertuples():
            lo = np.searchsorted(pt, row.time_ns - 900000000000, 'left')
            hi = np.searchsorted(pt, row.time_ns + 900000000000, 'right')
            other = pi[lo:hi] != row.Index
            if other.sum() < n:
                continue
            delta = abs(pt[lo:hi] - row.time_ns)
            radius = 150000000000
            if ((delta <= radius) & other).sum() < n:
                radius = max(radius, np.partition(delta[other], n - 1)[n - 1])
            values = pv[lo:hi][other & (delta <= radius)]
            med = np.median(values)
            mad = np.median(abs(values - med))
            evaluated[row.Index] = True
            borrowed += 1
            cut[row.Index] = row.travel_time_s > med + scale * 1.4826 * mad
    selected = data.loc[cut, ['trip_id', 'position', 'link', 'travel_time_s']]
    breaks = {k: set(g.position + 1) for k, g in selected.groupby('trip_id')}
    temp = Path(str(chain_path) + '.pending')
    written_points = written_edges = chains = multi = 0
    with Path(chain_path).open(encoding='utf-8-sig', newline='') as src, temp.open('w', encoding='utf-8-sig', newline='') as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            arrays = {k: json.loads(row[k]) for k in ['place_sequence', 'lane_dir_sequence', 'pass_time_sequence', 'distance_sequence_m', 'speed_sequence_kmh']}
            total = len(arrays['place_sequence'])
            bounds = [0] + sorted(breaks.get(row['trip_id'], set())) + [total]
            for part, (a, b) in enumerate(zip(bounds[:-1], bounds[1:]), 1):
                new = dict(row)
                for key, values in arrays.items():
                    new[key] = json.dumps(values[a:b - 1] if key in ['distance_sequence_m', 'speed_sequence_kmh'] else values[a:b], ensure_ascii=False)
                times = arrays['pass_time_sequence'][a:b]
                duration = (datetime.fromisoformat(times[-1]) - datetime.fromisoformat(times[0])).total_seconds()
                distance = sum(arrays['distance_sequence_m'][a:b - 1])
                new.update(trip_id=row['trip_id'] + (f'_H{part}' if len(bounds) > 2 else ''), start_time=times[0], end_time=times[-1], record_count=b - a, transition_count=b - a - 1, duration_s=round(duration, 3), total_distance_m=round(distance, 3), mean_speed_kmh=round(distance / duration * 3.6, 3) if duration > 0 else '')
                writer.writerow(new)
                written_points += b - a
                written_edges += b - a - 1
                chains += 1
                multi += len(set(arrays['place_sequence'][a:b])) >= 2
    assert written_points == point_count and written_edges == len(data) - int(cut.sum())
    assert chains - original_chains == int(cut.sum())
    summary = dict(parameters=parameters, samples_before=len(data), total_cuts=int(cut.sum()), same_link_cuts=local_count, neighbor_cuts=int(cut.sum()) - local_count, neighbor_evaluated=borrowed, unevaluated=int((~evaluated).sum()), samples_after=written_edges, records_preserved=written_points, chains_before=original_chains, chains_after=chains, multi_intersection_chains_before=original_multi, multi_intersection_chains_after=multi, recursive=False)
    temp.replace(chain_path)
    return summary
