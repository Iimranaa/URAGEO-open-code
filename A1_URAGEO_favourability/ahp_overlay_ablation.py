# -*- coding: utf-8 -*-
"""A1 · URAGEO favourability model (version v37), reference implementation of the statistical steps on synthetic layers.

Steps: (1) AHP weights from the pairwise-comparison matrix of the model (Table 2 of A1; geometric-mean method,
Saaty consistency ratio); (2) Monte-Carlo stability of the weights (each judgement moved by -1, 0 or +1 step of
the 1-9 scale, 5,000 draws); (3) reclassification of the seven layers into integer scores Rc from 0 to 4 (Table 1
of A1) and index I = sum(w * Rc) / sum(w); (4) top 10 % of the index (90th percentile), AUC against the pit
footprints and ablation of one layer; (5) variants V14 (previous weights) and V15 (F4 used as a mask); (6) share of
the pit footprints in the top 10 % and top 20 %, compared with a rigid-shift null model (whole pit group translated
at random within +/- 6 km; p = (k + 1)/(N + 1)).

Model v37: F4 is a binary host condition (4 where the host or a younger unit is mapped, 0 below the host);
weights F4 20.7, N110-150 32.2, F3 20.7, N70 11.2, F1 6.1, NS 6.1, N30 2.9 (CR 0.015).

IMPORTANT: the real factor rasters were built in ArcMap/QGIS (see the thesis and the ArcMap guides). Here the
layers are synthetic distance rasters, so that only the statistical machinery is reproduced; the numbers printed
are NOT those of the article.

Output: outputs/A1/ahp_overlay_results.json     Usage: python A1_URAGEO_favourability/ahp_overlay_ablation.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
import numpy as np
from gis_tools import *

# ---- 1. AHP (rows/columns F4, N110-150, F3, N70, F1, NS, N30; judgement of the row relative to the column)
names = ['F4', 'N110-150', 'F3', 'N70', 'F1', 'NS', 'N30']
A = np.array([[1, 1/2, 1, 2, 4, 4, 6],
              [2, 1, 2, 3, 5, 5, 7],
              [1, 1/2, 1, 2, 4, 4, 6],
              [1/2, 1/3, 1/2, 1, 2, 2, 4],
              [1/4, 1/5, 1/4, 1/2, 1, 1, 3],
              [1/4, 1/5, 1/4, 1/2, 1, 1, 3],
              [1/6, 1/7, 1/6, 1/4, 1/3, 1/3, 1]])
RI = {3: .58, 4: .90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41}
def ahp(A):
    n = len(A); gm = np.prod(A, axis=1) ** (1 / n); w = gm / gm.sum(); lam = np.linalg.eigvals(A).real.max(); ci = (lam - n) / (n - 1)
    return w, lam, ci, ci / RI[n]
w, lam, ci, cr = ahp(A)
res = {'weights_pct': {n: round(100 * float(x), 1) for n, x in zip(names, w)}, 'lambda_max': round(float(lam), 3),
       'CI': round(float(ci), 4), 'CR': round(float(cr), 4)}
# ---- 2. Monte-Carlo on the judgements
ladder = np.array([1/9, 1/8, 1/7, 1/6, 1/5, 1/4, 1/3, 1/2, 1, 2, 3, 4, 5, 6, 7, 8, 9]); rng = np.random.default_rng(7)
iu = np.triu_indices(7, 1); Wm = []; CRm = []
for _ in range(5000):
    B = np.ones((7, 7))
    for i, j in zip(*iu):
        k = int(np.abs(ladder - A[i, j]).argmin()) + int(rng.choice([-1, 0, 1])); k = min(max(k, 0), 16); B[i, j] = ladder[k]; B[j, i] = 1 / ladder[k]
    w_, _, _, c_ = ahp(B); Wm.append(w_); CRm.append(c_)
Wm = np.array(Wm); CRm = np.array(CRm)
res['monte_carlo'] = dict(n=5000, share_CR_below_0_10=float((CRm < .1).mean()),
                          share_N110_largest=float((Wm.argmax(1) == 1).mean()),
                          weights_pct_2_5_50_97_5={n: (100 * np.percentile(Wm[:, i], [2.5, 50, 97.5])).round(1).tolist() for i, n in enumerate(names)})
# ---- 3. reclassification (Table 1 of A1) and index on synthetic layers
D = load_layers(); S = load_sites()
F = {'F4': host_binary(D['host']),
     'N110-150': score04(D['N110-150']), 'F3': score04(D['Nodes'], (500, 1000, 2000, 4000)), 'N70': score04(D['N70']),
     'F1': score04(D['granite'], (20000, 40000, 60000, 80000)), 'NS': score04(D['NS']), 'N30': score04(D['N30'])}
wd = dict(zip(names, w))
def overlay(weights=wd, drop=None, mask_f4=False):
    ws = {k: v for k, v in weights.items() if k != drop and not (mask_f4 and k == 'F4')}; t = sum(ws.values())
    I = sum(ws[k] * F[k] for k in ws) / t
    return np.where(F['F4'] > 0, I, 0.0) if mask_f4 else I
pits = S[S.kind == 'pit']; pos = mask_of(pits); zone = np.ones_like(pos)            # calculation area = whole synthetic grid
full = overlay(); thr10 = float(np.quantile(full, 0.90))
res['index'] = dict(mean=round(float(full.mean()), 3), p90_threshold=round(thr10, 3),
                    classes_0_4_pct=[round(100 * float(((full >= a) & (full < a + .8)).mean()), 1) for a in (0, .8, 1.6, 2.4, 3.2)])
res['auc_full_index'] = round(auc(full, pos, ~pos), 3)
res['ablation_auc'] = {k: round(auc(overlay(drop=k), pos, ~pos), 3) for k in names}
# ---- 5. variants: V14 previous weights, V15 F4 as a mask; overlap of the top 10 %
prev = dict(zip(names, [.285, .285, .183, .104, .058, .058, .028]))
top = full >= thr10
def overlap(I): return round(100 * float((top & (I >= np.quantile(I, .9))).sum() / top.sum()), 1)
res['variants_top10_overlap_pct'] = {'V14_previous_weights': overlap(overlay(prev)), 'V15_F4_mask': overlap(overlay(mask_f4=True))}
# ---- 6. share of pit area in the top 10 % / 20 %, rigid-shift null (whole pit group, +/- 6 km)
units = np.argwhere(pos)
def share(I, q, shift):
    thr = np.quantile(I, 1 - q); r = units[:, 0] + shift[0]; c = units[:, 1] + shift[1]
    if r.min() < 0 or c.min() < 0 or r.max() >= H or c.max() >= W: return None
    return float((I[r, c] >= thr).mean() * 100)
rng = np.random.default_rng(42); m = int(6000 / PX); res['pit_share_null'] = {}
for nm, I in {'full': full, 'without_F4': overlay(drop='F4')}.items():
    for q in (0.10, 0.20):
        obs = share(I, q, (0, 0)); nul = []
        while len(nul) < 2000:
            v = share(I, q, (int(rng.integers(-m, m + 1)), int(rng.integers(-m, m + 1))))
            if v is not None: nul.append(v)
        nul = np.array(nul)
        res['pit_share_null'][f'{nm}_top{int(q*100)}'] = dict(obs=round(obs, 1), null_mean=round(float(nul.mean()), 1),
                                                             p95=round(float(np.percentile(nul, 95)), 1), p=round(float((np.sum(nul >= obs) + 1) / (len(nul) + 1)), 4))
o = OUT / 'A1'; o.mkdir(parents=True, exist_ok=True)
json.dump(res, open(o / 'ahp_overlay_results.json', 'w'), indent=1, default=float)
print('weights (%)', res['weights_pct'], 'CR', res['CR'])
print('MC: N110-150 largest in', round(100 * res['monte_carlo']['share_N110_largest'], 1), '% of draws')
print('AUC full', res['auc_full_index'], '| variants', res['variants_top10_overlap_pct']); print(res['pit_share_null'])
