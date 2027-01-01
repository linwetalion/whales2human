"""Independent source reconstruction, Cholesky fits and merged-start recount."""
import contextlib
import io
import math
import sys
from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import match_latency_check as independent

SECOND = 10**9


def ns(s):
    return round(Decimal(s)*SECOND)


def rebuild(path):
    source = independent.load(path)
    keys, observed = independent.forward(source)
    lookup, tracks = {}, defaultdict(list)
    for line, r in enumerate(source, 2):
        if r['REC'][2:6] not in independent.DEV or line in (52, 129, 3514):
            continue
        start = ns(r['TsTo'])
        if r['REC'][2:6] == '106a' and start > 30625*SECOND:
            continue
        last, clock = start, start
        for j in range(1, int(r['nClicks'])):
            clock += ns(r[f'ICI{j}'])
            if clock-last >= 1_000_000:
                last = clock
        lookup[line] = dict(start=start, end=last, role=r['Whale'], rec=r['REC'])
        tracks[r['REC'], r['Whale']].append((start, last))
    selected_keys = [k for k in keys if k[3]]
    assert len(selected_keys) == len(observed) == 598
    for (a, p, pa, x, match), o in zip(selected_keys, observed):
        assert x == o['x'] and match == o['match']
        cue, recipient = lookup[a], lookup[p]
        o.update(a=a, p=p, rec=cue['rec'], role=recipient['role'],
                 u=cue['end'], decision=cue['end']+SECOND//2, target=lookup[x]['start'])
    fitted = []
    for date in sorted({o['date'] for o in observed}):
        train = [o for o in observed if o['date'] != date]
        test = [o for o in observed if o['date'] == date]
        b = independent.predict(independent.fit(train, None), test, None)
        f = independent.predict(independent.fit(train, 'match'), test, 'match')
        fitted.extend(dict(o, base=bp, full=fp) for o, bp, fp in zip(test, b, f))
    return fitted, tracks


def evaluate(rows, tracks):
    groups = defaultdict(list)
    for o in rows:
        groups[o['date']].append(o)
    gains, lows, highs = {}, [], []
    for d, items in groups.items():
        def g(o, z):
            return o['base']**2-o['full']**2+2*(o['full']-o['base'])*z
        gains[d] = mean(g(o, o['y']) for o in items)
        lows.append(mean(min(g(o, math.log(.5)), g(o, o['y'])) for o in items))
        highs.append(mean(max(g(o, math.log(.5)), g(o, o['y'])) for o in items))
    proposals = sorted(set((o['rec'], o['role'], o['decision']+1_000_000) for o in rows))
    candidates = []
    for rec, role, t in proposals:
        existing = tracks[rec, role]
        disjoint = all(t > end or t+40_000_000 < start for start, end in existing)
        relevant = any(o['rec'] == rec and o['role'] == role and
                       o['decision'] <= t < o['target'] for o in rows)
        if disjoint and relevant:
            candidates.append((rec, role, t))
    results, positive_rows = [], {}
    for rec, role, t in candidates:
        timeline = sorted([a for a, _ in tracks[rec, role]] + [t])
        dated, affected = defaultdict(list), []
        for o in rows:
            y = o['y']
            if (o['rec'], o['role']) == (rec, role):
                next_start = timeline[bisect_left(timeline, o['decision'])]
                assert next_start <= o['target']
                if next_start != o['target']:
                    y = math.log((next_start-o['u'])/SECOND)
                    affected.append((o['a'], o['p'], o['x'], o['match']))
            dated[o['date']].append((o['base']-y)**2-(o['full']-y)**2)
        score = mean(mean(v) for v in dated.values())
        dates = sum(mean(v) > 0 for v in dated.values())
        results.append((score, rec, role, t, len(affected), dates))
        if score > 0:
            positive_rows[rec, role, t] = (score, affected, dates)
    return dict(gain=mean(gains.values()), lower=mean(lows), upper=mean(highs),
                candidates=len(candidates), minimum=min(results), maximum=max(results),
                positive=len(positive_rows), positive_rows=positive_rows)


def check_positive(expected, witnesses):
    actual = {(w['rec'], w['role'], w['start_ns']): w for w in witnesses}
    assert len(actual) == len(witnesses) and actual.keys() == expected.keys()
    for key, (score, affected, dates) in expected.items():
        w = actual[key]
        assert abs(w['gain'] - score) < 1e-8 and w['positive_dates'] == dates, key
        rows = [(r['a'], r['p'], r['x'], r['match']) for r in w['affected']]
        assert w['changed'] == len(rows) and sorted(rows) == sorted(affected), key


def main():
    path = Path(sys.argv[1])
    rows, tracks = rebuild(path)
    result = evaluate(rows, tracks)
    # Only now import the scorer to compare the two independently computed paths.
    sys.path.insert(0, str(HERE))
    import analyze
    with contextlib.redirect_stdout(io.StringIO()):
        ops, primary_tracks, _ = analyze.reconstruct(path)
        primary_rows = analyze.forecasts(ops)
        primary = analyze.analyze(primary_rows, primary_tracks)
    key = lambda o: (o['a'], o['p'], o['x'])
    left, right = ({key(o): o for o in rs} for rs in (rows, primary_rows))
    assert len(rows) == len(primary_rows) == len(left) == len(right) == 598
    assert left.keys() == right.keys()
    assert all(left[k]['match'] == right[k]['match'] for k in left)
    check_positive(result['positive_rows'], primary['positive_candidates'])
    error = max(abs(left[k][name]-right[k][name]) for k in left for name in ('base', 'full'))
    assert error < 1e-7, error
    for name in ('gain', 'lower', 'upper'):
        assert abs(result[name]-primary['primary'][name]) < 1e-8, name
    for name in ('candidates', 'positive'):
        assert result[name] == primary[name], name
    for name in ('minimum', 'maximum'):
        value, rec, role, t, n, positive_dates = result[name]
        witness = primary[name]
        assert abs(value-witness['gain']) < 1e-8
        assert (rec, role, t, n) == (witness['rec'], witness['role'], witness['start_ns'], witness['changed'])
        assert positive_dates == witness['positive_dates']
        print(name, rec, 'role', role, 'start_ns', t, 'changed', n, f'gain={value:+.10f}')
    # Also check distinct-target bounds without reusing the scorer's selection.
    first = {}
    for o in rows:
        k = (o['rec'], o['x'])
        if k not in first or (o['decision'], o['a']) < (first[k]['decision'], first[k]['a']):
            first[k] = o
    secondary = evaluate(list(first.values()), tracks)
    assert len(first) == primary['distinct_target_fixed_fits']['n'] == 397
    for name in ('gain', 'lower', 'upper'):
        assert abs(secondary[name]-primary['distinct_target_fixed_fits'][name]) < 1e-8
    print('CHECK OK: 598 predictions; max difference', f'{error:.3g}',
          '; bounds, all-candidate extrema, signs and 397-target subset agree')


if __name__ == '__main__':
    main()
