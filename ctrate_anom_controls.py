"""Controls for the zero-shot CT-RATE abnormality result (ctrate_anom.py), from the same residual maps.

  C1 positives vs the all-normal scans only (no label at all)
  C2 multivariable logistic regression per label: label ~ surprise (z) + the other 17 labels + age + sex + scanner
     manufacturer + CTDIvol; coefficient of surprise (log-odds per SD) with a 1000x bootstrap CI
  C3 region specificity: AUROC of the label when the surprise is read in each organ region (heart, lungs,
     oesophagus + stomach, aorta), i.e. the matched region vs mismatched ones
Scores are the seed-averaged within-seed ranks of the top-10 % patch residual in a region, as in ctrate_anom.py.
  python ctrate_anom_controls.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 0)))
import paths as P
import csv, json, os, sys, warnings
import numpy as np
from scipy import ndimage
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import e2_residual as E
from ctrate_anom import CACHE, RES, LABELS, OUT, STRUCTURAL, TEXTURE, REGION, HEART, LUNG, HIATUS, AORTA, auc

META = os.path.join(P.CTRATE_ROOT, 'metadata/validation_metadata.csv')
TAGS = ['jepa_s0', 'jepa_s1', 'jepa_s2', 'hu_s0', 'hu_s1', 'hu_s2']
REGIONS = {'heart': HEART, 'lungs': LUNG, 'hiatus': HIATUS, 'aorta': AORTA}
MATCH = {c: next(k for k, v in REGIONS.items() if v == r) for c, r in REGION.items()}
warnings.filterwarnings('ignore')


def region_scores():
    cache = f'{OUT}/region_scores.json'
    if os.path.exists(cache):
        return json.load(open(cache))
    names = sorted(os.listdir(CACHE))
    S = {t: {r: [] for r in list(REGIONS) + ['body']} for t in TAGS}
    for n in names:
        tab, ct, body = E.patch_table(f'{CACHE}/{n}', 8)
        organ, bf = tab['organ'], tab['body_frac'] > 0.5
        masks = {k: ndimage.binary_dilation(np.isin(organ, list(v)), iterations=1) & bf for k, v in REGIONS.items()}
        masks['body'] = bf
        for t in TAGS:
            r = np.load(f'{RES}/{t}/{n}.npy'); ok = np.isfinite(r)
            for k, m in masks.items():
                v = r[m & ok]
                S[t][k].append(float(np.mean(np.sort(v)[-max(1, int(0.1 * len(v))):])) if len(v) > 5 else float('nan'))
    out = {'names': names, 'scores': S}
    json.dump(out, open(cache, 'w'))
    return out


def family_rank(S, fam, region):
    ranks = []
    for t in TAGS:
        if t.startswith(fam):
            v = np.array(S[t][region], float); v = np.nan_to_num(v, nan=np.nanmedian(v))
            ranks.append(np.argsort(np.argsort(v)) / len(v))
    return np.mean(ranks, 0)


def main():
    R = region_scores(); names = R['names']; S = R['scores']
    lab = {r['VolumeName'].replace('.nii.gz', ''): r for r in csv.DictReader(open(LABELS))}
    meta = {r['VolumeName'].replace('.nii.gz', ''): r for r in csv.DictReader(open(META))}
    cols = [c for c in next(iter(lab.values())) if c != 'VolumeName']
    Y = np.array([[int(lab[n][c]) for c in cols] for n in names])
    normal = Y.sum(1) == 0
    age = np.array([float(meta[n]['PatientAge'].rstrip('Y') or np.nan) if meta.get(n) else np.nan for n in names])
    sex = np.array([1.0 if meta.get(n, {}).get('PatientSex') == 'M' else 0.0 for n in names])
    man = [meta.get(n, {}).get('Manufacturer', 'NA') for n in names]
    mans = sorted(set(man)); M = np.array([[m == k for k in mans[1:]] for m in man], float)
    ctdi = np.array([float(meta[n]['CTDIvol']) if meta.get(n) and meta[n]['CTDIvol'] else np.nan for n in names])
    z = lambda v: (np.nan_to_num(v, nan=np.nanmean(v)) - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    cov = np.column_stack([z(age), sex, M, z(ctdi)])
    rng = np.random.RandomState(0)
    lines = [f'{len(names)} scans, {int(normal.sum())} all-normal; manufacturers {mans}\n']

    def reg_of(c):
        return MATCH.get(c, 'body')

    lines.append('=== C1: positives vs all-normal scans only (AUROC [95% CI]) ===')
    lines.append(f'{"label":36s} {"region":>7s} {"n+":>4s}   {"JEPA":>18s}   {"HU":>18s}')
    c1 = {}
    for c in STRUCTURAL + TEXTURE:
        j = cols.index(c); pos = Y[:, j] == 1
        for reg in (reg_of(c), 'body'):
            res = {}
            for F in ('jepa', 'hu'):
                s = family_rank(S, F, reg); a, b = s[pos], s[normal]
                bs = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(1000)]
                res[F] = (auc(a, b), *np.percentile(bs, [2.5, 97.5]))
            c1[(c, reg)] = res
            lines.append(f'{c:36s} {reg:>7s} {int(pos.sum()):4d}   ' + '   '.join(f'{res[F][0]:.3f} [{res[F][1]:.2f},{res[F][2]:.2f}]' for F in ('jepa', 'hu')))

    lines.append('\n=== C2: logistic regression, label ~ surprise(z) + other 17 labels + age + sex + manufacturer + CTDIvol ===')
    lines.append('coefficient of surprise = log-odds per SD [bootstrap 95% CI]; CI excluding 0 = signal beyond co-occurring findings and covariates')
    lines.append(f'{"label":36s} {"region":>7s}   {"JEPA":>22s}   {"HU":>22s}')
    c2 = {}
    for c in STRUCTURAL + TEXTURE:
        j = cols.index(c); y = Y[:, j]; others = np.delete(Y, j, axis=1)
        reg = reg_of(c); res = {}
        for F in ('jepa', 'hu'):
            s = z(family_rank(S, F, reg))
            X = np.column_stack([s, others, cov])
            fit = lambda X_, y_: LogisticRegression(C=1.0, max_iter=2000).fit(X_, y_).coef_[0, 0]
            b0 = fit(X, y); bs = []
            for _ in range(1000):
                ix = rng.randint(0, len(y), len(y))
                if 0 < y[ix].sum() < len(ix):
                    bs.append(fit(X[ix], y[ix]))
            res[F] = (b0, *np.percentile(bs, [2.5, 97.5]))
        c2[c] = res
        lines.append(f'{c:36s} {reg:>7s}   ' + '   '.join(f'{res[F][0]:+.2f} [{res[F][1]:+.2f},{res[F][2]:+.2f}]' for F in ('jepa', 'hu')))

    lines.append('\n=== C3: region specificity, AUROC (positives vs without the label) when read in each region; * = matched region ===')
    lines.append(f'{"label":36s} {"model":5s} ' + ' '.join(f'{k:>7s}' for k in list(REGIONS) + ['body']))
    for c in [x for x in STRUCTURAL + TEXTURE if x in REGION]:
        j = cols.index(c); y = Y[:, j]
        for F in ('jepa', 'hu'):
            vals = []
            for k in list(REGIONS) + ['body']:
                s = family_rank(S, F, k); a = auc(s[y == 1], s[y == 0])
                vals.append(f'{a:.3f}' + ('*' if k == MATCH[c] else ' '))
            lines.append(f'{c:36s} {F:5s} ' + ' '.join(f'{v:>7s}' for v in vals))
    txt = '\n'.join(lines); print(txt)
    open(f'{OUT}/controls.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
