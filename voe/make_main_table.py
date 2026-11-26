"""Main task table (CVPR table*, two columns): CT-RATE valid (in-domain) + NLST (external, zero-shot, the three findings
pre-specified by the CT-RATE multivariable control) + VoE (rib removal, appearance), every cell with a 95 % bootstrap CI
(scans resampled for CT-RATE / NLST, cases for VoE; semi-supervised k < 1000: mean over the 10 positive draws, the same
resample applied to every draw). Best / second best among the label-free methods in bold / underlined.
Reads the cached evaluation outputs only (runs/baselines/with_l, baselines/semisup.py, voe/*.json).
  HOME=$PWD/.idc_data XDG_DATA_HOME=$PWD/.idc_data PYTHONPATH=$PWD/.idcpkg python voe/make_main_table.py -> voe/main_table.tex
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import csv, json, os, sys
import numpy as np
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, ROOT)
import ctrate_anom as A
FEATS = os.path.join(P.CACHE, 'baseline_feats')
NLST_PREP = os.path.join(P.DATA, 'nlst_zenodo16792855/zs_prep')
NB = 1000
rng = np.random.RandomState(0)


def auc(s, y):
    """AUROC with ties = 0.5, via ranks."""
    y = np.asarray(y, bool); n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def fill(v):
    v = np.asarray(v, float); return np.nan_to_num(v, nan=np.nanmedian(v))


# ---------------- methods ----------------
GROUPS = [
    ('unsup', 'Unsupervised anomaly detection (trained on normal scans only)', [
        ('3D AE', 'bl_ae'), ('3D DAE~\\cite{kascenas2022denoising}', 'bl_dae'),
        ('PatchCore~\\cite{roth2022towards} (ImageNet WRN-50)', 'pc_wrn')]),
    ('ours', 'Masked-prediction surprise, no labels', [
        ('HU reconstruction, ViT-S', 'sc_s_hu'), ('HU reconstruction, ViT-B', 'sc_b_hu'), ('HU reconstruction, ViT-L', 'sc_l_hu_resume'),
        ('\\textbf{JEPA (ours)}, ViT-S', 'sc_s_jepa'), ('\\textbf{JEPA (ours)}, ViT-B', 'sc_b_jepa'), ('\\textbf{JEPA (ours)}, ViT-L', 'sc_l_jepa_resume')]),
]
# appendix table: semi-supervised probe (normals + k labelled abnormal scans) on frozen features, label-free references
SEMI_FX = [('ImageNet WRN-50', 'wrn'), ('HU, ViT-S', 'sc_s_hu'), ('HU, ViT-B', 'sc_b_hu'), ('JEPA, ViT-S', 'sc_s_jepa'), ('JEPA, ViT-B', 'sc_b_jepa')]
SEMI_K = (10, 50, 100, 1000)
SEMI_REF = [('PatchCore (ImageNet WRN-50)', 'pc_wrn'), ('JEPA surprise, ViT-B', 'sc_b_jepa'), ('JEPA surprise, ViT-L', 'sc_l_jepa_resume')]
TAGS = [t for _, _, rows in GROUPS for _, t in rows] + [f'ss_{fx}_k{k}' for _, fx in SEMI_FX for k in SEMI_K]


def semi(t, ds, names):
    """list of draws (score vectors aligned to names) of a semi-supervised row."""
    fx, k = t[3:].rsplit('_k', 1)
    J = json.load(open(f'{FEATS}/{fx}/semisup.json')); o = {n: i for i, n in enumerate(J[f'{ds}_names'])}
    idx = [o[n] for n in names]
    return [np.array(d)[idx] for d in J[f'{ds}_k{k}']]


# ---------------- CT-RATE ----------------
def ctrate():
    names = sorted(os.listdir(A.CACHE))
    S = json.load(open('runs/baselines/with_l/scores_ctrate.json'))
    lab = {r['VolumeName'].replace('.nii.gz', ''): r for r in csv.DictReader(open(A.LABELS))}
    cols = [c for c in next(iter(lab.values())) if c != 'VolumeName']
    Y = np.array([[int(lab[n][c]) for c in cols] for n in names]).astype(bool); anyab = Y.any(1)
    reg = {c: {frozenset(A.HEART): 'heart', frozenset(A.LUNG): 'lungs_d', frozenset(A.HIATUS): 'hiatus', frozenset(A.AORTA): 'aorta'}[frozenset(A.REGION[c])]
           if c in A.REGION else 'body' for c in cols}
    boots = [rng.randint(0, len(names), len(names)) for _ in range(NB)]
    out = {}
    for t in TAGS:
        if t.startswith('ss_'):
            draws = semi(t, 'ctrate', names)
            get = lambda ix, r: None
            f_any = lambda ix: np.mean([auc(d[ix], anyab[ix]) for d in draws])
            f_lab = lambda ix: np.mean([np.nanmean([auc(d[ix], Y[ix, j]) for j in range(len(cols))]) for d in draws])
        else:
            sc = {r: fill(v) for r, v in S[t].items()}
            f_any = lambda ix: auc(sc['lungs'][ix], anyab[ix])
            f_lab = lambda ix: np.nanmean([auc(sc[reg[c]][ix], Y[ix, j]) for j, c in enumerate(cols)])
        full = np.arange(len(names))
        out[t] = {'any': (f_any(full), *np.nanpercentile([f_any(ix) for ix in boots], [2.5, 97.5])),
                  'lab': (f_lab(full), *np.nanpercentile([f_lab(ix) for ix in boots[:300]], [2.5, 97.5]))}
        print('ctrate', t, out[t], flush=True)
    return out


# ---------------- NLST ----------------
NL_CODES = [(55, 'Pleural thickening/effusion'), (58, 'Consolidation'), (59, 'Emphysema')]


def nlst():
    from idc_index import index
    c = index.IDCClient(); c.fetch_index('clinical_index')
    ct = c.get_clinical_table('nlst_ctab'); ct['pid'] = ct['pid'].astype(str)
    names = sorted(os.listdir(NLST_PREP))
    key = lambda n: (n.split('_')[0], int(n.split('_')[1][1:]))
    have = {(p, y): set(g['sct_ab_desc'].dropna().astype(int)) for (p, y), g in ct.groupby(['pid', ct['study_yr'].astype(int)])}
    Y = np.array([[code in have.get(key(n), set()) for code, _ in NL_CODES] for n in names])
    S = json.load(open('runs/baselines/with_l/scores_nlst.json'))
    sig = {**json.load(open('runs/baselines/nlst_results.json')), **json.load(open('runs/baselines/with_l/nlst_results.json'))}
    boots = [rng.randint(0, len(names), len(names)) for _ in range(NB)]
    out = {}
    for t in TAGS:
        draws = semi(t, 'nlst', names) if t.startswith('ss_') else [fill(S[t]['lungs'])]
        out[t] = []
        for j, (code, cname) in enumerate(NL_CODES):
            f = lambda ix: np.mean([auc(d[ix], Y[ix, j]) for d in draws])
            s_ = sig.get(t, {}).get('lungs', {}).get(cname)
            out[t].append((f(np.arange(len(names))), *np.nanpercentile([f(ix) for ix in boots], [2.5, 97.5]), bool(s_ and s_[2] > 0)))
        print('nlst', t, out[t], flush=True)
    return out, Y.sum(0)


# ---------------- VoE ----------------
def voe_rows(block, t):
    pre = 'scale' if t.startswith('sc_') else 'bl'
    f = f'voe/{pre}_{block}_{t}.json'
    if not os.path.exists(f):
        return None
    R = json.load(open(f))
    if block == 'final':
        null = {r['case']: r['edit_mean'] for r in R if r['cond'] == 'null'}
        for r in R:
            r['null_mean'] = null[r['case']]
    return R


def voe():
    RIBS = ['remove_rib_R6', 'remove_rib_L4', 'remove_rib_R9']
    APP = ['app_noise', 'app_noise60', 'app_shift', 'app_blur', 'app_sharp']
    out = {}
    for t in TAGS:
        rib, fin = voe_rows('ribfinal', t), voe_rows('final', t)
        if rib is None or fin is None:
            continue
        def pairs(R, c):
            d = {r['case']: (r['edit_mean'], r['null_mean']) for r in R if r['cond'] == c}
            return np.array(list(d.values()))
        P = {c: pairs(rib, c) for c in RIBS}; Q = {c: pairs(fin, c) for c in APP}
        a2 = lambda x: auc(np.r_[x[:, 0], x[:, 1]], np.r_[np.ones(len(x)), np.zeros(len(x))])   # edited vs unedited, unpaired
        f_rib = lambda ixs: np.mean([a2(P[c][ixs[c]]) for c in RIBS])
        f_app = lambda ixs: np.mean([abs(a2(Q[c][ixs[c]]) - 0.5) for c in APP])
        full = {c: np.arange(len(v)) for c, v in {**P, **Q}.items()}
        bs = [{c: rng.randint(0, len(v), len(v)) for c, v in {**P, **Q}.items()} for _ in range(NB)]
        out[t] = {'rib': (f_rib(full), *np.percentile([f_rib(b) for b in bs], [2.5, 97.5])),
                  'app': (f_app(full), *np.percentile([f_app(b) for b in bs], [2.5, 97.5]))}
        print('voe', t, out[t], flush=True)
    return out


# ---------------- LaTeX ----------------
def main():
    cache = 'runs/baselines/main_table_stats.json'
    if os.path.exists(cache) and '--recompute' not in sys.argv:
        D = json.load(open(cache)); npos = D['npos']
    else:
        (nl, npos) = nlst()
        D = {'ct': ctrate(), 'nl': nl, 'voe': voe(), 'npos': [int(x) for x in npos]}
        json.dump(D, open(cache, 'w'), indent=1, default=float)
    ct, nl, vo = D['ct'], D['nl'], D['voe']
    # columns: (getter, higher_is_better)
    colf = [(lambda t: ct[t]['any'], True), (lambda t: ct[t]['lab'], True)] + \
           [((lambda j: lambda t: nl[t][j])(j), True) for j in range(3)] + \
           [(lambda t: vo[t]['rib'] if t in vo else None, True), (lambda t: vo[t]['app'] if t in vo else None, False)]
    free = [t for g, _, rows in GROUPS if g != 'semi' for _, t in rows]
    rank = []
    for f, hi in colf:
        v = sorted([(f(t)[0], t) for t in free if f(t) is not None], reverse=hi)
        rank.append({v[0][1]: 'best', v[1][1]: 'second'})

    def cell(x, r, digits=3):
        if x is None:
            return '--'
        m, lo, hi = x[:3]
        s = f'{m:.{digits}f}'
        s = {'best': f'\\textbf{{{s}}}', 'second': f'\\underline{{{s}}}'}.get(r, s)
        star = '$^{\\ast}$' if len(x) > 3 and x[3] else ''
        return f'\\makecell{{{s}{star}\\\\[-1pt] {{\\tiny [{lo:.2f}, {hi:.2f}]}}}}'

    L = [r'% requires \usepackage{booktabs,makecell,multirow,colortbl,xcolor,graphicx}',
         r'\begin{table*}[t]', r'\centering', r'\setlength{\tabcolsep}{6pt}', r'\renewcommand{\arraystretch}{1.15}',
         r'\caption{\textbf{Abnormality detection in-domain, out-of-domain, and under controlled violations.} '
         r'\emph{CT-RATE} validation (300 scans, 41 with none of the 18 findings): AUROC of all-normal vs.\ $\geq$1 finding (score read in the lungs) and mean per-finding AUROC over the 18 findings (score read in the organ region of each finding). '
         rf'\emph{{NLST}} (1187 low-dose screening CTs from 2002--2004, every model applied without retraining): AUROC for the three findings that carried an independent signal in the CT-RATE multivariable control, fixed before looking at NLST (pleural thickening/effusion $n$={npos[0]}, consolidation $n$={npos[1]}, emphysema $n$={npos[2]}; score read in the lungs); '
         r'$^{\ast}$\,significant after adjusting for the other findings, age and sex. '
         r'\emph{VoE}: case-level AUROC of edited vs.\ unedited held-out scans inside the edit, averaged over three single-rib removals ($\uparrow$), and the mean $|\mathrm{AUROC}-0.5|$ over five appearance perturbations (noise $\sigma$=20/60\,HU, +40\,HU, blur, sharpen; $\downarrow$, 0 = appearance ignored). '
         r'Brackets: 95\% bootstrap CI (scans or cases resampled). Map-based methods score a region by the mean of its top 10\% patches. '
         r'Masked-prediction models are pre-trained on unlabelled CT-RATE training scans; the unsupervised baselines on 2000 CT-RATE training scans without any finding. A semi-supervised reference with $k$ labelled abnormal scans is in Table~\ref{tab:semisup}. '
         r'\textbf{Bold} / \underline{underlined}: best / second best among label-free methods.}', r'\label{tab:main}',
         r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{l cc ccc cc}', r'\toprule',
         r'\multirow{2}{*}{Method} & \multicolumn{2}{c}{CT-RATE (in-domain)} & \multicolumn{3}{c}{NLST (external, zero-shot)} & \multicolumn{2}{c}{Violation of expectation} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}',
         r' & normal vs.\ abnormal & 18-finding mean & effusion & consolidation & emphysema & ribs removed $\uparrow$ & appearance $\downarrow$ \\',
         r'\midrule']
    for g, title, rows in GROUPS:
        L.append(rf'\multicolumn{{8}}{{l}}{{\cellcolor{{gray!12}}\textit{{{title}}}}} \\')
        for name, t in rows:
            shade = ''
            cells = [cell(f(t), rank[i].get(t) if g != 'semi' else None, 2 if i >= 5 else 3) for i, (f, _) in enumerate(colf)]
            L.append(f'{shade}{name} & ' + ' & '.join(cells) + r' \\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L += [r'\end{tabular}}', r'\end{table*}']
    open('voe/main_table.tex', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[-30:]))
    semi_table(ct, nl, npos, cell)


def semi_table(ct, nl, npos, cell):
    L = [r'\begin{table*}[t]', r'\centering', r'\setlength{\tabcolsep}{6pt}', r'\renewcommand{\arraystretch}{1.15}',
         r'\caption{\textbf{Semi-supervised reference.} A logistic-regression probe (standardised, PCA-256, L2, $C$ by 3-fold CV) on pooled frozen features '
         r'(mean over body and lung patches), trained on the 2000 CT-RATE training scans without any finding plus $k$ labelled abnormal training scans (any of the 18 findings); '
         r'$k<1000$: mean over 10 random draws of the positives, CI from resampling the evaluation scans with every draw. Same evaluation as Table~\ref{tab:main}; '
         rf'NLST findings: pleural thickening/effusion ($n$={npos[0]}), consolidation ($n$={npos[1]}), emphysema ($n$={npos[2]}). The probe outputs one score per scan, so it has no VoE map. '
         r'Bottom rows: label-free methods from Table~\ref{tab:main} for comparison.}', r'\label{tab:semisup}',
         r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{l c cc ccc}', r'\toprule',
         r'\multirow{2}{*}{Features} & \multirow{2}{*}{$k$} & \multicolumn{2}{c}{CT-RATE (in-domain)} & \multicolumn{3}{c}{NLST (external, zero-shot)} \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-7}',
         r' & & normal vs.\ abnormal & 18-finding mean & effusion & consolidation & emphysema \\', r'\midrule']
    for name, fx in SEMI_FX:
        for i, k in enumerate(SEMI_K):
            t = f'ss_{fx}_k{k}'
            first = rf'\multirow{{{len(SEMI_K)}}}{{*}}{{{name}}}' if i == 0 else ''
            L.append(f'{first} & {k} & ' + ' & '.join([cell(ct[t]['any'], None), cell(ct[t]['lab'], None)] + [cell(nl[t][j], None) for j in range(3)]) + r' \\')
        L.append(r'\midrule')
    L.append(r'\multicolumn{7}{l}{\cellcolor{gray!12}\textit{Label-free (Table~\ref{tab:main})}} \\')
    for name, t in SEMI_REF:
        L.append(f'{name} & 0 & ' + ' & '.join([cell(ct[t]['any'], None), cell(ct[t]['lab'], None)] + [cell(nl[t][j], None) for j in range(3)]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    open('voe/semisup_table.tex', 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L[-12:]))


if __name__ == '__main__':
    main()
