"""External zero-shot abnormality detection on NLST LDCT (the 1187 Zenodo-subject scans, US 2002-2004 scanners),
labels from the NLST CT abnormality table (nlst_ctab, radiologist-coded per screening exam), no new images.
Uses the residual maps already computed by nlst/zeroshot.py for the 12 mm models (3 seeds x {JEPA, HU}).

Per scan: score = mean of the top 10 % patch residuals in the lungs (hull-based lung mask) and in the whole body;
seed-averaged within-seed ranks per family. AUROC per abnormality code (positives vs scans without it; every scan
here carries a nodule, so there is no all-normal group), bootstrap CI, plus a logistic regression controlling for
the other codes, age and sex.
  PYTHONPATH=<idc-index dir> python nlst/nlst_anom.py
"""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from idc_index import index
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zeroshot as Z

TAGS = ['jepa_s0', 'jepa_s1', 'jepa_s2', 'hu_s0', 'hu_s1', 'hu_s2']
if len(sys.argv) > 2:                  # nlst_anom.py <suffix> <tag> <tag> ...: other models (e.g. the scaling runs)
    SUFFIX, TAGS = sys.argv[1], sys.argv[2:]
else:
    SUFFIX = ''
CODES = {54: 'Atelectasis', 55: 'Pleural thickening/effusion', 56: 'Hilar/mediastinal adenopathy or mass',
         57: 'Chest wall abnormality', 58: 'Consolidation', 59: 'Emphysema', 60: 'Significant cardiovascular abnormality',
         61: 'Reticular opacities / fibrosis / scar', 62: '>=6 nodules not suspicious', 63: 'Other significant, above diaphragm',
         52: 'Micronodules (<4 mm)', 53: 'Benign calcified nodules'}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nlst_anom' + (f'_{SUFFIX}' if SUFFIX else ''))


def scan_scores(n):
    d = f'{Z.PREP}/{n}'
    bf, lf, _ = Z.patch_info(d, 8)
    masks = {'lungs': (bf > 0.5) & (lf > 0.3), 'body': bf > 0.5}
    out = {}
    for t in TAGS:
        r = np.load(f'{d}/res_{t}.npy'); ok = np.isfinite(r); out[t] = {}
        for k, m in masks.items():
            v = np.sort(r[m & ok]); out[t][k] = float(v[-max(1, int(0.1 * len(v))):].mean()) if len(v) > 5 else float('nan')
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    c = index.IDCClient(); c.fetch_index('clinical_index')
    ct = c.get_clinical_table('nlst_ctab'); pr = c.get_clinical_table('nlst_prsn')
    ct['pid'] = ct['pid'].astype(str); ct['study_yr'] = ct['study_yr'].astype(int)
    names = sorted(n for n in os.listdir(Z.PREP) if all(os.path.exists(f'{Z.PREP}/{n}/res_{t}.npy') for t in TAGS))
    key = lambda n: (n.split('_')[0], int(n.split('_')[1][1:]))                  # 100004_T0 -> ('100004', 0)
    have = {(p, y): set(g['sct_ab_desc'].dropna().astype(int)) for (p, y), g in ct.groupby(['pid', 'study_yr'])}
    Y = np.array([[int(code in have.get(key(n), set())) for code in CODES] for n in names])
    pr['pid'] = pr['pid'].astype(str); prs = pr.set_index('pid')
    age = np.array([float(prs.loc[key(n)[0], 'age']) if key(n)[0] in prs.index else np.nan for n in names])
    sex = np.array([float(prs.loc[key(n)[0], 'gender'] == 1) if key(n)[0] in prs.index else np.nan for n in names])
    print(f'{len(names)} scans; {int((Y.sum(1) == 0).sum())} with none of these codes')
    cache = f'{OUT}/scores.json'
    if os.path.exists(cache):
        S = json.load(open(cache))
    else:
        from multiprocessing import Pool
        with Pool(24) as p:
            per = p.map(scan_scores, names)
        S = {t: {k: [x[t][k] for x in per] for k in ('lungs', 'body')} for t in TAGS}
        json.dump(S, open(cache, 'w'))

    def fam(F, reg):
        rk = []
        for t in TAGS:
            if ('jepa' in t) == (F == 'jepa'):             # family by name (jepa_s0, sc_b_jepa, ...)
                v = np.nan_to_num(np.array(S[t][reg], float), nan=np.nanmedian(S[t][reg]))
                rk.append(np.argsort(np.argsort(v)) / len(v))
        return np.mean(rk, 0)

    auc = Z.auc; rng = np.random.RandomState(0)
    z = lambda v: (np.nan_to_num(v, nan=np.nanmean(v)) - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    cov = np.column_stack([z(age), np.nan_to_num(sex, nan=0.5)])
    lines = [f'{len(names)} NLST scans (external: US LDCT 2002-2004); labels = nlst_ctab codes\n',
             f'{"abnormality":40s} {"n+":>4s} {"region":>6s}   {"JEPA AUROC [CI]":>20s}   {"HU AUROC [CI]":>20s}   '
             f'{"JEPA logit/SD [CI]":>22s}   {"HU logit/SD [CI]":>22s}']
    rows = []
    for j, (code, name) in enumerate(CODES.items()):
        y = Y[:, j]
        if y.sum() < 10:
            continue
        others = np.delete(Y, j, axis=1)
        for reg in ('lungs', 'body'):
            res = {}
            for F in ('jepa', 'hu'):
                s = fam(F, reg); a, b = s[y == 1], s[y == 0]
                bs = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(1000)]
                X = np.column_stack([z(s), others, cov])
                fit = lambda X_, y_: LogisticRegression(C=1.0, max_iter=2000).fit(X_, y_).coef_[0, 0]
                cb = []
                for _ in range(500):
                    ix = rng.randint(0, len(y), len(y))
                    if 0 < y[ix].sum() < len(ix):
                        cb.append(fit(X[ix], y[ix]))
                res[F] = (auc(a, b), *np.percentile(bs, [2.5, 97.5]), fit(X, y), *np.percentile(cb, [2.5, 97.5]))
            rows.append({'code': code, 'name': name, 'n_pos': int(y.sum()), 'region': reg, **res})
            lines.append(f'{name:40s} {int(y.sum()):4d} {reg:>6s}   '
                         + '   '.join(f'{res[F][0]:.3f} [{res[F][1]:.2f},{res[F][2]:.2f}]' for F in ('jepa', 'hu')) + '   '
                         + '   '.join(f'{res[F][3]:+.2f} [{res[F][4]:+.2f},{res[F][5]:+.2f}]' for F in ('jepa', 'hu')))
    json.dump(rows, open(f'{OUT}/results.json', 'w'), indent=1)
    txt = '\n'.join(lines); print(txt); open(f'{OUT}/summary.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    main()
