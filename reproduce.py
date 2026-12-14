"""Recompute the NARA-CSI tables from aggregate simulations and window-level replay."""
from collections import defaultdict
from csv import DictReader, writer
from hashlib import sha256
from pathlib import Path
from statistics import mean
import argparse

ROOT = Path(__file__).resolve().parent
WINDOWS = set(range(543))
POLICIES = ('gate', 'correction', 'net')


def check(condition, message):
    if not condition:
        raise ValueError(message)


def data(name, strings=(), floats=()):
    with (ROOT / 'data' / (name + '.csv')).open(encoding='utf-8', newline='') as f:
        for row in DictReader(f):
            yield {k: v if k in strings else float(v) if k in floats else int(v)
                   for k, v in row.items()}


def f1(rows, predict):
    counts = [[0] * 6 for _ in range(6)]
    for r in rows:
        y, p = r['truth'], predict(r)
        check(0 <= y < 6 and 0 <= p < 6, 'Class outside 0..5')
        counts[y][p] += 1
    return mean(200 * counts[c][c] / (sum(counts[c]) + sum(row[c] for row in counts))
                for c in range(6))


def percentile(times, q):
    """Linear interpolation over all windows, including skipped calls."""
    i, fraction = divmod((len(times) - 1) * q, 100)
    return (times[i] + (times[i + 1] - times[i]) * fraction / 100) / 1000


def simulation():
    groups = defaultdict(dict)
    for r in data('simulation', ['ds', 'mode'], ['F', 'calls', 'bytes', 'wait95']):
        g = groups[r['ds'], r['mode']]
        check(r['rep'] not in g, 'Repeated simulation trajectory')
        g[r['rep']] = r
    rows = [['dataset', 'policy', 'macro_F1_pct', 'calls', 'uplink_kB', 'wait_P95_ms']]
    for (ds, mode), runs in sorted(groups.items(), reverse=True):
        check(set(runs) == set(range(21)), 'Incomplete simulation')
        f, calls, size, wait = [mean(v[k] for v in runs.values())
                                for k in ('F', 'calls', 'bytes', 'wait95')]
        rows.append([ds, mode, f'{f:.2f}', f'{calls:.1f}', f'{size/1000:.1f}', f'{wait:.2f}'])
    return rows


def hardware():
    passes = defaultdict(dict)
    for r in data('replay', ['group', 'policy']):
        g = passes[r['group'], r['policy'], r['order']]
        check(r['window'] not in g, 'Repeated replay window')
        check(r['call'] in (0, 1) and bool(r['call']) == (r['reply'] >= 0), 'Bad reply flag')
        label = r['reply'] if r['call'] and r['rtt_us'] <= 150000 else r['local']
        check(r['decision'] == label, 'Inconsistent device decision')
        g[r['window']] = r
    metrics = defaultdict(list)
    check(len(passes) == 38, 'Expected 38 passes')
    for (group, policy, order), windows in passes.items():
        check(windows.keys() == WINDOWS, 'Incomplete replay pass')
        rows = windows.values()
        times = sorted(r['elapsed_us'] for r in rows)
        calls = sum(r['call'] for r in rows)
        late = sum(r['rtt_us'] > 150000 for r in rows)
        metrics[group, policy].append([f1(rows, lambda r: r['decision']), calls, 2432 * calls,
                                       late, percentile(times, 95), percentile(times, 99)])
    table = [['group', 'policy', 'macro_F1_pct', 'calls', 'uplink_bytes', 'late', 'P95_ms', 'P99_ms']]
    for (group, policy), runs in sorted(metrics.items()):
        check(len(runs) == (5 if group in ('initial', 'matched') else 1), 'Bad pass count')
        f, calls, size, late, p95, p99 = map(mean, zip(*runs))
        table.append([group, policy, f'{f:.2f}', calls, size, late, f'{p95:.2f}', f'{p99:.2f}'])
    s2 = [['policy', 'calls', 'late', 'late_pct', 'wait95_ms', 'wait99_ms', 'deadline95_ms', 'deadline99_ms']]
    for policy in ('gate', 'priced', 'feedback'):
        wait, deadline = [passes[g, policy, 1] for g in ('wait', 'deadline')]
        for i in WINDOWS:
            check(all(wait[i][k] == deadline[i][k] for k in ('truth', 'local', 'call', 'decision')),
                  'Paired decisions differ')
        a, b = [metrics[g, policy][0] for g in ('wait', 'deadline')]
        check(a[:4] == b[:4], 'Wait and deadline outcomes differ')
        s2.append([policy, a[1], a[3], f'{100*a[3]/543:.2f}',
                   *[f'{x:.2f}' for x in a[4:] + b[4:]]])
    return passes, table, s2


def route(stream, policy):
    """Apply the online 20% rule to successive blocks. Ties request when quota remains."""
    selected = set()
    for start in range(0, len(stream), 100):
        block = stream[start:start + 100]
        quota = len(block) // 5
        for remaining, r in zip(range(len(block), 0, -1), block):
            rank = r[policy + '_rank']
            check(0 <= rank <= 1, 'Invalid rank')
            if quota and remaining * rank >= remaining - quota - 1e-5:
                selected.add(r['window'])
                quota -= 1
        check(quota == 0, 'Quota unspent in equal-budget comparison')
    return selected


def selection(passes):
    streams = defaultdict(list)
    for r in data('selection', floats=[p + '_rank' for p in POLICIES]):
        streams[r['order'], r['stream']].append(r)
    check(len(streams) == 20, 'Expected five orders and four streams')
    s1 = [['order', 'gate_pp', 'correction_pp', 'net_pp', 'shared', 'unique_per_policy']]
    rescored = [['order', 'policy', 'proxy_pct', 'average_pct', 'kernel_pct', 'fixes_vs_proxy', 'harms_vs_proxy']]
    summary = []
    for order in range(1, 6):
        selections = {p: set() for p in POLICIES}
        rows = []
        for k in range(4):
            stream = sorted(streams[order, k], key=lambda r: r['position'])
            check([r['position'] for r in stream] == list(range(len(stream))), 'Invalid order')
            rows.extend(stream)
            for policy in POLICIES:
                selections[policy].update(route(stream, policy))
        check(len(rows) == 543 and {r['window'] for r in rows} == WINDOWS, 'Bad selection windows')
        for server in ('average', 'kernel'):
            measured = passes['matched', server, order]
            for r in rows:
                i = r['window']
                m = measured[i]
                call = i in selections['net']
                check(m['call'] == call and m['local'] == r['local'] and m['truth'] == r['truth']
                      and m['decision'] == r[server if call else 'local'], 'Matched replay mismatch')
        gains = []
        for policy, ids in selections.items():
            check(len(ids) == 107, 'Unequal call count')
            proxy, avg, kernel = [f1(rows, lambda r: r[key if r['window'] in ids else 'local'])
                                  for key in ('proxy', 'average', 'kernel')]
            gains.append(kernel - proxy)
            changes = [(r['proxy'] == r['truth'], r['kernel'] == r['truth'])
                       for r in rows if r['window'] in ids]
            rescored.append([order, policy, f'{proxy:.6f}', f'{avg:.6f}', f'{kernel:.6f}',
                             changes.count((False, True)), changes.count((True, False))])
        shared = len(selections['gate'] & selections['net'])
        summary.append(gains + [shared, 107 - shared])
        s1.append([order, *[f'{x:.4f}' for x in gains], shared, 107 - shared])
    s1.append(['mean', *[format(mean(col), '.4f' if j < 3 else '.1f')
                        for j, col in enumerate(zip(*summary))]])
    return s1, rescored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    for line in (ROOT / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        check(sha256((ROOT / name).read_bytes()).hexdigest() == digest, 'Checksum failed for ' + name)
    passes, replay, s2 = hardware()
    s1, scores = selection(passes)
    tables = {'table_I': simulation(), 'table_II': replay, 'S1': s1, 'S2': s2, 'rescoring': scores}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        file = name + '.csv'
        with (args.out / file).open('w', encoding='utf-8', newline='') as f:
            writer(f, lineterminator='\n').writerows(rows)
        if name != 'rescoring':
            expected = (ROOT / 'reference' / file).read_text().splitlines()
            actual = (args.out / file).read_text().splitlines()
            check(actual == expected, 'Reference mismatch in ' + name)
        print(file, len(rows) - 1, 'rows')
    print('Verified Tables I, II, S1 and S2. All 1,629 paired decisions agree.')


if __name__ == '__main__':
    main()
