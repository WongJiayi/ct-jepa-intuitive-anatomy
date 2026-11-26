"""Task-level abnormality detection: our zero-shot surprise (JEPA / HU masked-patch residual, full CT-RATE, seed 0)
vs unsupervised baselines trained on normal CT only (3D AE, 3D DAE, PatchCore with WRN50 / JEPA / HU features) and
the semi-supervised probe (2000 normals + k labelled abnormal scans). Same protocol for every method:

  CT-RATE valid (300): all-normal vs >= 1 of the 18 labels (lungs and body score), mean per-label AUROC over the
    18 labels (organ-region score; body for labels without a region), structural / texture means, Spearman with the
    number of labels
  NLST (1187, zero-shot, no retraining): per nlst_ctab code AUROC (lungs and body score) and the log-odds per SD
    after adjusting for the other codes, age and sex (as nlst/nlst_anom.py)
Map methods: score = mean of the top 10 % patch values in the region. Semi-sup: the classifier score, draw-averaged
within-draw ranks, for every region.
  HOME=$PWD/.idc_data XDG_DATA_HOME=$PWD/.idc_data PYTHONPATH=$PWD/.idcpkg python baselines/eval_bl.py [ctrate|nlst ...]
"""
import csv, json, os, sys, warnings
import numpy as np
from multiprocessing import Pool
from scipy import ndimage
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, f'{ROOT}/nlst'); sys.path.insert(0, f'{ROOT}/baselines')
import ctrate_anom as A
from feats import OUT as FEATS, NLST_PREP
warnings.filterwarnings('ignore')

OURS = ['sc_s_jepa', 'sc_s_hu', 'sc_b_jepa', 'sc_b_hu']
MAPS = OURS + ['bl_ae', 'bl_dae', 'pc_wrn', 'pc_sc_s_jepa', 'pc_sc_s_hu', 'pc_sc_b_jepa', 'pc_sc_b_hu']
SEMI_FX = ['wrn', 'sc_s_jepa', 'sc_s_hu', 'sc_b_jepa', 'sc_b_hu']
KS = (10, 50, 100, 1000)
OUTD = f'{ROOT}/runs/baselines'
auc = A.auc
top = lambda v: float(np.sort(v)[-max(1, int(0.1 * len(v))):].mean()) if len(v) > 5 else float('nan')


def rank(v):
    v = np.asarray(v, float); v = np.nan_to_num(v, nan=np.nanmedian(v))
    return np.argsort(np.argsort(v)) / len(v)


def ctrate_scan(n):
    tab, ct, body = A.E.patch_table(f'{A.CACHE}/{n}', 8); organ, bf = tab['organ'], tab['body_frac'] > 0.5
    ms = {'lungs': np.isin(organ, list(A.LUNG)) & bf, 'body': bf}
    for key, v in {'heart': A.HEART, 'lungs_d': A.LUNG, 'hiatus': A.HIATUS, 'aorta': A.AORTA}.items():
        ms[key] = ndimage.binary_dilation(np.isin(organ, list(v)), iterations=1) & bf
    out = {}
    for t in MAPS:
        f = f'{A.RES}/{t}/{n}.npy'
        if os.path.exists(f):
            r = np.load(f); ok = np.isfinite(r); out[t] = {k: top(r[m & ok]) for k, m in ms.items()}
    return out


def nlst_scan(n):
    import zeroshot as Z
    d = f'{NLST_PREP}/{n}'; bf, lf, _ = Z.patch_info(d, 8)
    ms = {'lungs': (bf > 0.5) & (lf > 0.3), 'body': bf > 0.5}
    out = {}
    for t in MAPS:
        f = f'{d}/res_{t}.npy'
        if os.path.exists(f):
            r = np.load(f); ok = np.isfinite(r); out[t] = {k: top(r[m & ok]) for k, m in ms.items()}
    return out


def scores(ds, names):
    cache = f'{OUTD}/scores_{ds}.json'
    S = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = [t for t in MAPS if t not in S]
    if todo:
        with Pool(24) as p:
            per = p.map(ctrate_scan if ds == 'ctrate' else nlst_scan, names)
        for t in todo:
            if all(t in x for x in per):
                S[t] = {k: [x[t][k] for x in per] for k in per[0][t]}
        json.dump(S, open(cache, 'w'))
    # semi-supervised probe: per k the draw-averaged within-draw rank, same score for every region
    for fx in SEMI_FX:
        f = f'{FEATS}/{fx}/semisup.json'
        if not os.path.exists(f):
            continue
        J = json.load(open(f)); order = {n: i for i, n in enumerate(J[f'{ds}_names'])}
        if not all(n in order for n in names):
            continue
        idx = [order[n] for n in names]
        for k in KS:
            if f'{ds}_k{k}' in J:
                s = np.mean([rank(np.array(d)[idx]) for d in J[f'{ds}_k{k}']], 0).tolist()
                S[f'ss_{fx}_k{k}'] = {'_draws': [auc_draw for auc_draw in J[f'{ds}_k{k}']], 'all': s}
                S[f'ss_{fx}_k{k}']['_idx'] = idx
    return S


def reg(S, t, r):
    return np.asarray(S[t]['all'] if 'all' in S[t] else S[t][r], float)


def ctrate():
    names = sorted(os.listdir(A.CACHE)); S = scores('ctrate', names)
    lab = {r['VolumeName'].replace('.nii.gz', ''): r for r in csv.DictReader(open(A.LABELS))}
    cols = [c for c in next(iter(lab.values())) if c != 'VolumeName']
    Y = np.array([[int(lab[n][c]) for c in cols] for n in names]); nab = Y.sum(1); anyab = nab > 0
    region = {c: {frozenset(A.HEART): 'heart', frozenset(A.LUNG): 'lungs_d', frozenset(A.HIATUS): 'hiatus',
                  frozenset(A.AORTA): 'aorta'}[frozenset(A.REGION[c])] if c in A.REGION else 'body' for c in cols}
    rng = np.random.RandomState(0)
    lines = [f'CT-RATE valid: {len(names)} scans, {int((~anyab).sum())} all-normal, {int(anyab.sum())} with >= 1 label\n',
             f'{"method":24s} {"any-abn lungs [CI]":>20s} {"any-abn body":>12s} {"18-lab organ":>12s} {"18-lab body":>11s} '
             f'{"struct":>7s} {"texture":>7s} {"rho(#lab)":>9s}']
    rows = {}
    for t in S:
        if t.startswith('_'):
            continue
        def ab(r):
            s = reg(S, t, r); a, b = s[anyab], s[~anyab]
            bs = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(1000)]
            return auc(a, b), *np.percentile(bs, [2.5, 97.5])
        al, ab_ = ab('lungs'), ab('body')
        per = {c: auc(reg(S, t, region[c])[Y[:, j] == 1], reg(S, t, region[c])[Y[:, j] == 0]) for j, c in enumerate(cols)}
        perb = [auc(reg(S, t, 'body')[Y[:, j] == 1], reg(S, t, 'body')[Y[:, j] == 0]) for j in range(len(cols))]
        rho = spearmanr(reg(S, t, 'body'), nab).correlation
        extra = ''
        if t.startswith('ss_'):                     # spread over the positive draws
            idx = S[t]['_idx']; da = [auc(np.array(d)[idx][anyab], np.array(d)[idx][~anyab]) for d in S[t]['_draws']]
            extra = f'   draws {np.mean(da):.3f}+-{np.std(da):.3f}'
        rows[t] = {'any_lungs': al, 'any_body': ab_, 'per_label': per, 'mean_organ': float(np.mean(list(per.values()))),
                   'mean_body': float(np.mean(perb)), 'structural': float(np.mean([per[c] for c in A.STRUCTURAL])),
                   'texture': float(np.mean([per[c] for c in A.TEXTURE])), 'rho': float(rho)}
        r = rows[t]
        lines.append(f'{t:24s} {al[0]:.3f} [{al[1]:.2f},{al[2]:.2f}] {ab_[0]:12.3f} {r["mean_organ"]:12.3f} {r["mean_body"]:11.3f} '
                     f'{r["structural"]:7.3f} {r["texture"]:7.3f} {rho:9.2f}{extra}')
    json.dump(rows, open(f'{OUTD}/ctrate_results.json', 'w'), indent=1)
    txt = '\n'.join(lines); print(txt); open(f'{OUTD}/ctrate_summary.txt', 'w').write(txt + '\n')


def nlst():
    from idc_index import index
    import zeroshot as Z
    from nlst_anom import CODES
    c = index.IDCClient(); c.fetch_index('clinical_index')
    ct = c.get_clinical_table('nlst_ctab'); pr = c.get_clinical_table('nlst_prsn')
    ct['pid'] = ct['pid'].astype(str); pr['pid'] = pr['pid'].astype(str); prs = pr.set_index('pid')
    names = sorted(os.listdir(NLST_PREP)); S = scores('nlst', names)
    key = lambda n: (n.split('_')[0], int(n.split('_')[1][1:]))
    have = {(p, y): set(g['sct_ab_desc'].dropna().astype(int)) for (p, y), g in ct.groupby(['pid', ct['study_yr'].astype(int)])}
    Y = np.array([[int(code in have.get(key(n), set())) for code in CODES] for n in names])
    age = np.array([float(prs.loc[key(n)[0], 'age']) if key(n)[0] in prs.index else np.nan for n in names])
    sex = np.array([float(prs.loc[key(n)[0], 'gender'] == 1) if key(n)[0] in prs.index else np.nan for n in names])
    z = lambda v: (np.nan_to_num(v, nan=np.nanmean(v)) - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    cov = np.column_stack([z(age), np.nan_to_num(sex, nan=0.5)])
    use = [j for j in range(len(CODES)) if Y[:, j].sum() >= 10]; cn = list(CODES.values())
    rng = np.random.RandomState(0); rows = {}
    for t in S:
        rows[t] = {}
        for r in ('lungs', 'body'):
            s = rank(reg(S, t, r)); res = {}
            for j in use:
                y = Y[:, j]; X = np.column_stack([z(s), np.delete(Y, j, 1), cov])
                fit = lambda X_, y_: LogisticRegression(C=1.0, max_iter=2000).fit(X_, y_).coef_[0, 0]
                cb = [fit(X[ix], y[ix]) for ix in (rng.randint(0, len(y), len(y)) for _ in range(300)) if 0 < y[ix].sum() < len(ix)]
                res[cn[j]] = (auc(s[y == 1], s[y == 0]), fit(X, y), *np.percentile(cb, [2.5, 97.5]))
            rows[t][r] = res
    lines = [f'NLST zero-shot: {len(names)} scans; codes with >= 10 positives: {len(use)}',
             'per method: mean AUROC over codes (lungs / body); # codes with adjusted log-odds CI > 0 (lungs / body)\n',
             f'{"method":24s} {"AUROC lungs":>11s} {"AUROC body":>10s} {"#sig lungs":>10s} {"#sig body":>9s}']
    for t, R in rows.items():
        m = {r: np.mean([v[0] for v in R[r].values()]) for r in R}; k = {r: sum(v[2] > 0 for v in R[r].values()) for r in R}
        lines.append(f'{t:24s} {m["lungs"]:11.3f} {m["body"]:10.3f} {k["lungs"]:10d} {k["body"]:9d}')
    lines.append('\nper code AUROC (lungs), * = adjusted CI > 0')
    ts = list(rows)
    lines.append(f'{"code":36s} {"n+":>4s} ' + ' '.join(f'{t[-12:]:>12s}' for t in ts))
    for j in use:
        lines.append(f'{cn[j][:36]:36s} {int(Y[:, j].sum()):4d} ' + ' '.join(
            f'{rows[t]["lungs"][cn[j]][0]:11.3f}' + ('*' if rows[t]['lungs'][cn[j]][2] > 0 else ' ') for t in ts))
    json.dump(rows, open(f'{OUTD}/nlst_results.json', 'w'), indent=1)
    txt = '\n'.join(lines); print(txt); open(f'{OUTD}/nlst_summary.txt', 'w').write(txt + '\n')


if __name__ == '__main__':
    os.makedirs(OUTD, exist_ok=True)
    for ds in sys.argv[1:] or ['ctrate', 'nlst']:
        {'ctrate': ctrate, 'nlst': nlst}[ds]()
