"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one simulated snapshot per case file from the input directory
(/input/<id>.in) and writes a ranked shortlist of at most 10 eligible
game ids (visits < 25,000) predicted to reach 100,000 total visits
within 30 days, to /output/<id>.out as {"ranked": [...]}.

Method: two gradient-boosted tree ensembles fitted on the 12 public
practice snapshots (one classifier for breakout probability, one
regression for the 30-day visit gain, combined through a normal tail),
a week-level calibration that maps the snapshot's platform drift to
an expected breakout count (isotonic fit on the practice weeks), and
an exact expected-score choice of how many picks to return under the
contest's rank-weighted scoring. Fully deterministic, stdlib only.
"""
import bisect
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, 'model.json')) as fh:
    MODEL = json.load(fh)
KEYS = MODEL['keys']

DECAYS = [1.0, 0.98, 0.95, 0.92, 0.88]
S = {lam: sum(lam ** t for t in range(30)) for lam in DECAYS}
W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
DEN = [0.0] + [sum(W[:k]) for k in range(1, 11)]


def slope_of(dv):
    n = len(dv)
    ys = [math.log1p(x) for x in dv]
    mx_ = (n - 1) / 2.0
    my_ = sum(ys) / n
    sxx = sum((i - mx_) ** 2 for i in range(n))
    if sxx == 0:
        return 0.0
    return sum((i - mx_) * (y - my_) for i, y in enumerate(ys)) / sxx


def week_feats(games):
    nd = len(games[0]['daily_visits'])
    tot = [0] * nd
    for g in games:
        for d, val in enumerate(g['daily_visits']):
            tot[d] += val
    if nd >= 14:
        drift_tot = sum(tot[-7:]) / max(sum(tot[:7]), 1)
    else:
        h = nd // 2
        drift_tot = sum(tot[h:]) / max(sum(tot[:h]), 1)
    ratios = []
    for g in games:
        if g['visits'] >= 25000:
            f = sum(g['daily_visits'][:7])
            l = sum(g['daily_visits'][-7:])
            if f > 0:
                ratios.append(l / f)
    drift_est = float(statistics.median(ratios)) if ratios else 1.0
    return drift_tot, drift_est


def raw_feats(g):
    dv = g['daily_visits']
    n = len(dv)
    v = g['visits']
    need = 100000 - v
    m3 = sum(dv[-3:]) / 3
    m7 = sum(dv[-7:]) / 7 if n >= 7 else sum(dv) / n
    f7 = sum(dv[:7]) / 7 if n >= 7 else sum(dv) / n
    mall = sum(dv) / n
    mx = max(dv)
    sl = slope_of(dv)
    sl7 = slope_of(dv[-7:])
    slf = slope_of(dv[:7]) if n >= 7 else sl
    fav_r = g['favorites'] / v if v else 0.0
    var = sum((x - mall) ** 2 for x in dv) / n if mall > 0 else 0.0
    d = {
        'lv': math.log10(v + 1),
        'fav_r': fav_r * 10,
        'sess': g['avg_session_min'] / 10.0,
        'lage': math.log10(max(g['days_since_release'], 1)),
        'llast': math.log10(dv[-1] + 1),
        'lm3': math.log10(m3 + 1),
        'lm7': math.log10(m7 + 1),
        'slope': sl * 4,
        'lratio': math.log(max(m7 / f7, 0.05)) if f7 > 0 else 2.0,
        'spike': mx / mall if mall > 0 else 0.0,
        'cv': math.sqrt(var) / mall if mall > 0 else 0.0,
        'sl7': sl7 * 4,
        'slf': slf * 4,
        'accel': (sl7 - slf) * 4,
        'last_m7': dv[-1] / m7 if m7 > 0 else 0.0,
        'needlog': math.log(max(need / 30.0, 1) / max(m3, 1)),
        'zeros': sum(1 for x in dv if x == 0),
        'maxpos': dv.index(mx) / max(n - 1, 1),
    }
    for lam in DECAYS:
        d[f'proj{lam}'] = math.log10(max(m3, 1) * S[lam] / max(need, 1))
    return d


def build_features(games):
    drift_tot, drift_est = week_feats(games)
    elig = [g for g in games if g['visits'] < 25000]
    rf = {g['id']: raw_feats(g) for g in elig}
    for key in ['slope', 'lm3', 'llast', 'fav_r', 'sess']:
        vals = sorted(rf[g['id']][key] for g in elig)
        pos = {}
        for i, val in enumerate(vals):
            pos[val] = i / max(len(vals) - 1, 1)
        for g in elig:
            rf[g['id']]['pct_' + key] = pos[rf[g['id']][key]]
    X = []
    for g in elig:
        d = dict(rf[g['id']])
        d['drift_tot'] = (drift_tot - 1) * 3
        d['drift_est'] = (drift_est - 1) * 3
        d['slope_x_drift'] = d['slope'] * (drift_tot - 1) * 3
        d['needlog_x_drift'] = d['needlog'] * (drift_tot - 1)
        X.append([d[k] for k in KEYS])
    return elig, X, drift_tot, drift_est


def apply_trees(model, x):
    bins = [bisect.bisect_left(model['edges'][j], x[j]) for j in range(len(x))]
    total = model['init']
    for tree in model['trees']:
        node = tree
        while node[0] == 'N':
            node = node[3] if bins[node[1]] <= node[2] else node[4]
        total += model['lr'] * node[1]
    return total


def pava_step(blocks, x):
    val = blocks[0][1]
    for lo, v in blocks:
        if x >= lo:
            val = v
        else:
            break
    return val


def poisson_binomial_capped(probs, cap=12):
    dist = [0.0] * (cap + 1)
    dist[0] = 1.0
    for p in probs:
        nd = [d * (1 - p) for d in dist]
        for i in range(cap):
            nd[i + 1] += dist[i] * p
        dist = nd
    return dist


def best_k(p_sorted):
    dall = poisson_binomial_capped(p_sorted)
    best_e, best = dall[0], 0
    for k in range(1, min(10, len(p_sorted)) + 1):
        a = p_sorted[:k]
        drest = poisson_binomial_capped(p_sorted[k:])
        e = 0.0
        for mask in range(1 << k):
            prob = 1.0
            num = 0.0
            x = 0
            for i in range(k):
                if mask >> i & 1:
                    prob *= a[i]
                    num += W[i]
                    x += 1
                else:
                    prob *= (1 - a[i])
            if prob == 0.0:
                continue
            for yy in range(len(drest)):
                if drest[yy] == 0.0:
                    continue
                den = DEN[max(k, min(x + yy, 10))]
                e += prob * drest[yy] * (num / den)
        if e > best_e:
            best_e, best = e, k
    return best


def forecast(games):
    elig, X, drift_tot, drift_est = build_features(games)
    if not elig:
        return []
    probs = []
    sigma = MODEL['gain']['sigma']
    for g, x in zip(elig, X):
        f1 = apply_trees(MODEL['logloss'], x)
        p1 = 1.0 / (1.0 + math.exp(-f1))
        mu = apply_trees(MODEL['gain'], x)
        need = 100000 - g['visits']
        z = (math.log1p(need) - mu) / sigma
        p2 = 1.0 - 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        probs.append(0.5 * (p1 + p2))
    target = pava_step(MODEL['pava_est'], drift_est)
    if target <= 0.0:
        target = pava_step(MODEL['pava_tot'], drift_tot)
    sp = sum(probs)
    if sp > 1e-9 and target > 0.0:
        scale = min(max(target / sp, 0.25), 5.0)
        probs = [min(p * scale, 0.97) for p in probs]
    order = sorted(range(len(elig)), key=lambda i: -probs[i])
    p_sorted = [probs[i] for i in order]
    if len(elig) <= 10:
        # Tiny hand-written fields (the public example has a single eligible
        # game) sit outside the fitted regime: return the clearly rising
        # leaders instead of trusting the week-level calibration.
        picks = []
        top = p_sorted[0]
        for i in order:
            if len(picks) >= 3:
                break
            if probs[i] >= 0.5 * top and slope_of(elig[i]['daily_visits']) > 0.05:
                picks.append(elig[i]['id'])
        return picks
    k = best_k(p_sorted)
    return [elig[order[i]]['id'] for i in range(k)]


def main():
    in_dir = (os.environ.get('MAKEFUN_INPUT_DIR') or os.environ.get('INPUT_DIR')
              or '/input')
    out_dir = (os.environ.get('MAKEFUN_OUTPUT_DIR') or os.environ.get('OUTPUT_DIR')
               or '/output')
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith('.in'):
            continue
        with open(os.path.join(in_dir, name)) as fh:
            snap = json.load(fh)
        picks = forecast(snap['games'])
        out_name = name[:-3] + '.out'
        with open(os.path.join(out_dir, out_name), 'w') as fh:
            json.dump({'ranked': picks}, fh)
            fh.write('\n')


if __name__ == '__main__':
    sys.exit(main())
