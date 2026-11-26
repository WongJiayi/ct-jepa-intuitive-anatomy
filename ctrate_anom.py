"""Zero-shot real abnormalities on the 300 cached CT-RATE validation scans (held out from pretraining).

Is the frozen model's surprise (masked-patch residual, the VoE measure) higher in scans that carry a given abnormality?
Scan-level AUROC per CT-RATE label (positives vs the scans without that label), JEPA vs HU, 3 seeds each.
Score of a scan = mean residual of the top 10 % patches inside the region that label concerns (TotalSegmentator
organs of the cache, dilated by one patch), plus the same over the whole body.
Labels are grouped a priori into structural (organ size / shape / position / space-occupying) and density-texture.

  python ctrate_anom.py residual <tag> <ckpt> <shard> <n_shards>
  python ctrate_anom.py eval <tag> [<tag> ...]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 0)))
import paths as P
import csv, json, os, sys
from collections import defaultdict
import numpy as np
from scipy import ndimage

ROOT = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, ROOT)
import e2_residual as E

CACHE = os.path.join(P.CACHE, 'ctrate_1p5mm/valid')
RES = os.path.join(P.CACHE, 'ctrate_valid_res')
LABELS = os.path.join(P.CTRATE_ROOT, 'multi_abnormality_labels/valid_predicted_labels.csv')
OUT = os.path.join(ROOT, 'runs', 'ctrate_anom')
# TotalSegmentator ids used in this repo: spleen 1, liver 5, stomach 6, lung lobes 10-14, oesophagus 15, trachea 16,
# heart 51, aorta 52
HEART, AORTA, LUNG, HIATUS = {51}, {52}, {10, 11, 12, 13, 14}, {6, 15}
REGION = {'Cardiomegaly': HEART, 'Pericardial effusion': HEART, 'Coronary artery wall calcification': HEART,
          'Hiatal hernia': HIATUS, 'Arterial wall calcification': AORTA,
          'Pleural effusion': LUNG, 'Atelectasis': LUNG, 'Emphysema': LUNG, 'Lung nodule': LUNG, 'Lung opacity': LUNG,
          'Pulmonary fibrotic sequela': LUNG, 'Mosaic attenuation pattern': LUNG, 'Peribronchial thickening': LUNG,
          'Consolidation': LUNG, 'Bronchiectasis': LUNG, 'Interlobular septal thickening': LUNG}
STRUCTURAL = ['Cardiomegaly', 'Pericardial effusion', 'Hiatal hernia', 'Pleural effusion', 'Atelectasis']
TEXTURE = ['Emphysema', 'Mosaic attenuation pattern', 'Interlobular septal thickening', 'Lung opacity', 'Consolidation',
           'Peribronchial thickening', 'Bronchiectasis', 'Pulmonary fibrotic sequela', 'Lung nodule',
           'Arterial wall calcification', 'Coronary artery wall calcification']


def residual(tag, ck, shard, n_shards):
    os.makedirs(f'{RES}/{tag}', exist_ok=True)
    names = sorted(os.listdir(CACHE))[shard::n_shards]
    model = None
    for n in names:
        out = f'{RES}/{tag}/{n}.npy'
        if os.path.exists(out):
            continue
        if model is None:
            model, _ = E.load_model(ck)
        d = f'{CACHE}/{n}'
        tab, ct, body = E.patch_table(d, model.patch)
        sp = [1.5, 1.5, 1.5]
        np.save(out, E.residual_map(model, model.enc, ct, body, sp, 64, None))
    print(f'{tag} shard {shard} done', flush=True)


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


def boot(pos, neg, rng, nb=2000):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return np.percentile([auc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(nb)], [2.5, 97.5])


def evaluate(tags):
    os.makedirs(OUT, exist_ok=True)
    lab = {r['VolumeName'].replace('.nii.gz', ''): r for r in csv.DictReader(open(LABELS))}
    names = sorted(n for n in os.listdir(CACHE) if all(os.path.exists(f'{RES}/{t}/{n}.npy') for t in tags))
    cols = [c for c in next(iter(lab.values())) if c != 'VolumeName']
    score = defaultdict(dict)                           # (tag, label or 'body') -> name -> score
    for n in names:
        tab, ct, body = E.patch_table(f'{CACHE}/{n}', 8)
        organ, bf = tab['organ'], tab['body_frac'] > 0.5
        masks = {}
        for c in cols:
            reg = REGION.get(c)
            if reg is None:
                continue
            key = frozenset(reg)
            if key not in masks:
                masks[key] = ndimage.binary_dilation(np.isin(organ, list(reg)), iterations=1) & bf
        for t in tags:
            r = np.load(f'{RES}/{t}/{n}.npy')
            ok = np.isfinite(r)
            top = lambda m: float(np.mean(np.sort(r[m & ok])[-max(1, int(0.1 * (m & ok).sum())):])) if (m & ok).sum() > 5 else np.nan
            score[(t, 'body')][n] = top(bf)
            for c in cols:
                if c in REGION:
                    score[(t, c)][n] = top(masks[frozenset(REGION[c])])
    rng = np.random.RandomState(0)
    fam = lambda t: 'JEPA' if t.startswith('jepa') else 'HU'
    rows = []
    print(f'{len(names)} scans; AUROC (positives vs scans without the label), seed-averaged score per scan; [95% CI]\n')
    print(f'{"label":36s} {"n+":>4s} {"group":10s} {"region":>8s}   {"JEPA":>18s}   {"HU":>18s}   JEPA-HU')
    for c in STRUCTURAL + TEXTURE + [x for x in cols if x not in STRUCTURAL + TEXTURE]:
        y = np.array([int(lab[n][c]) for n in names])
        for regname in ([c, 'body'] if c in REGION else ['body']):
            vals = {}
            for F in ('JEPA', 'HU'):
                ts = [t for t in tags if fam(t) == F]
                # seed average of within-seed ranks (residual scales differ between seeds)
                ranks = []
                for t in ts:
                    v = np.array([score[(t, regname)][n] for n in names], float)
                    ranks.append(np.argsort(np.argsort(np.nan_to_num(v, nan=np.nanmedian(v)))) / len(v))
                vals[F] = np.mean(ranks, 0)
            res = {F: (auc(vals[F][y == 1], vals[F][y == 0]), *boot(vals[F][y == 1], vals[F][y == 0], rng)) for F in vals}
            g = 'structural' if c in STRUCTURAL else 'texture' if c in TEXTURE else 'other'
            rows.append({'label': c, 'region': 'organ' if regname != 'body' else 'body', 'group': g, 'n_pos': int(y.sum()),
                         **{F: res[F] for F in res}})
            print(f'{c:36s} {int(y.sum()):4d} {g:10s} {"organ" if regname != "body" else "body":>8s}   '
                  + '   '.join(f'{res[F][0]:.3f} [{res[F][1]:.2f},{res[F][2]:.2f}]' for F in ('JEPA', 'HU'))
                  + f'   {res["JEPA"][0] - res["HU"][0]:+.3f}')
    json.dump(rows, open(f'{OUT}/results.json', 'w'), indent=1)
    for g in ('structural', 'texture'):
        for reg in ('organ', 'body'):
            R = [r for r in rows if r['group'] == g and r['region'] == reg]
            if R:
                print(f'\nmean over {g:10s} ({reg}): JEPA {np.mean([r["JEPA"][0] for r in R]):.3f}  HU {np.mean([r["HU"][0] for r in R]):.3f}  '
                      f'JEPA>HU in {sum(r["JEPA"][0] > r["HU"][0] for r in R)}/{len(R)}')


if __name__ == '__main__':
    if sys.argv[1] == 'residual':
        residual(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else:
        evaluate(sys.argv[2:])
