"""Main table (CVPR table*): intuitive-anatomy benchmark. Controlled violations on 100 held-out CT-RATE scans (VoE) +
real abnormalities on CT-RATE valid, for our masked-prediction models (HU / JEPA x S / B / L) and the unsupervised
anomaly-detection baselines (3D AE, 3D DAE, PatchCore). Every cell: point estimate and 95 % bootstrap CI (cases
resampled per condition for VoE, scans for CT-RATE). Last column: mean rank over the eight metric columns.
Reads voe/*.json and runs/baselines/main_table_stats.json (voe/make_main_table.py).
  python voe/make_voe_table.py  ->  voe/voe_table.tex
"""
import json, os
import numpy as np
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
NB = 2000
rng = np.random.RandomState(0)
GROUPS = [
    ('Unsupervised anomaly detection (trained on normal scans only)', [
        ('3D AE', 'bl_ae'), ('3D DAE~\\cite{kascenas2022denoising}', 'bl_dae'), ('PatchCore~\\cite{roth2022towards} (ImageNet WRN-50)', 'pc_wrn')]),
    ('Masked prediction in pixel space (HU reconstruction)', [
        ('HU reconstruction, ViT-S', 'sc_s_hu'), ('HU reconstruction, ViT-B', 'sc_b_hu'), ('HU reconstruction, ViT-L', 'sc_l_hu_resume')]),
    ('Masked prediction in latent space', [
        ('\\textbf{JEPA (ours)}, ViT-S', 'sc_s_jepa'), ('\\textbf{JEPA (ours)}, ViT-B', 'sc_b_jepa'), ('\\textbf{JEPA (ours)}, ViT-L', 'sc_l_jepa_resume')]),
]
TAGS = [t for _, rows in GROUPS for _, t in rows]
# (trained without a curated normal-only set, native 3D, no data outside CT-RATE, parameters used at test time)
META = {'bl_ae': (0, 1, 1, '27M'), 'bl_dae': (0, 1, 1, '29M'), 'pc_wrn': (0, 0, 0, '25M$^{\\ddagger}$'),
        'sc_s_hu': (1, 1, 1, '27M'), 'sc_b_hu': (1, 1, 1, '91M'), 'sc_l_hu_resume': (1, 1, 1, '309M'),
        'sc_s_jepa': (1, 1, 1, '27M'), 'sc_b_jepa': (1, 1, 1, '91M'), 'sc_l_jepa_resume': (1, 1, 1, '309M')}
CK, XK = r'\textcolor{green!55!black}{\ding{51}}', r'\textcolor{red!70!black}{\ding{55}}'
# (key, header, block/conditions, kind): 'auc' = mean AUROC (higher better); 'dev' = mean |AUROC - 0.5| (lower better)
COLS = [
    ('r6', 'R6', [('ribfinal', 'remove_rib_R6')], 'auc'),
    ('r9', 'R9', [('ribfinal', 'remove_rib_R9')], 'auc'),
    ('l4', 'L4', [('ribfinal', 'remove_rib_L4')], 'auc'),
    ('flr', 'flip L--R', [('final', 'heart_flip_lr')], 'auc'),
    ('fud', 'flip U--D', [('final', 'heart_flip_ud')], 'auc'),
    ('s12', '$\\times$1.2', [('editsfinal', 'heart_scale_1.2')], 'auc'),
    ('s13', '$\\times$1.3', [('editsfinal', 'heart_scale_1.3')], 'auc'),
    ('s15', '$\\times$1.5', [('editsfinal', 'heart_scale_1.5')], 'auc'),
    ('app', 'appearance', [('final', c) for c in ('app_noise', 'app_noise60', 'app_shift', 'app_blur', 'app_sharp')], 'dev'),
    ('sham', 'sham edits', [('editsfinal', c) for c in ('sham_heart_resample', 'sham_swap_trachea_esoph', 'sham_rib_R6', 'sham_rib_L4', 'sham_rib_R9')], 'dev'),
]


def rows_of(block, t):
    R = json.load(open(f"voe/{'scale' if t.startswith('sc_') else 'bl'}_{block}_{t}.json"))
    if block == 'final':
        null = {r['case']: r['edit_mean'] for r in R if r['cond'] == 'null'}
        for r in R:
            r['null_mean'] = null[r['case']]
    return R


def auc2(x):
    """x (n,2) = (edited, unedited) per case -> unpaired AUROC edited vs unedited (ties 0.5)."""
    s = np.r_[x[:, 0], x[:, 1]]; n = len(x); r = rankdata(s)
    return (r[:n].sum() - n * (n + 1) / 2) / (n * n)


def stats():
    out = {}
    for t in TAGS:
        R = {b: rows_of(b, t) for b in ('final', 'ribfinal', 'editsfinal')}
        out[t] = {}
        for key, _, conds, kind in COLS:
            P = [np.array([(r['edit_mean'], r['null_mean']) for r in R[b] if r['cond'] == c]) for b, c in conds]
            f = (lambda ps: np.mean([auc2(p) for p in ps])) if kind == 'auc' else (lambda ps: np.mean([abs(auc2(p) - 0.5) for p in ps]))
            bs = [f([p[rng.randint(0, len(p), len(p))] for p in P]) for _ in range(NB)]
            out[t][key] = (f(P), *np.percentile(bs, [2.5, 97.5]))
    ct = json.load(open('runs/baselines/main_table_stats.json'))['ct']
    for t in TAGS:
        out[t]['any'] = tuple(ct[t]['any']); out[t]['lab'] = tuple(ct[t]['lab'])
    return out


def main():
    S = stats()
    keys = [k for k, *_ in COLS] + ['any', 'lab']
    lower = {k for k, _, _, kind in COLS if kind == 'dev'}
    rank = {t: [] for t in TAGS}
    for k in keys:
        v = np.array([S[t][k][0] for t in TAGS]); r = rankdata(v if k in lower else -v, method='min')
        for t, x in zip(TAGS, r):
            rank[t].append(x)
    S_rank = {t: float(np.mean(rank[t])) for t in TAGS}
    order = {}
    for k in keys + ['rank']:
        dg = 1 if k == 'rank' else (3 if k in ('any', 'lab', 'sham', 'app') else 2)       # rank on the printed value, so equal prints get equal marks
        vals = [(round(S_rank[t] if k == 'rank' else S[t][k][0], dg), t) for t in TAGS]
        low = k in lower or k == 'rank'
        vs = sorted(vals, reverse=not low)
        best = vs[0][0]; second = next(x for x, _ in vs if x != best)
        order[k] = {t: ('best' if abs(x - best) < 5e-4 else 'second' if abs(x - second) < 5e-4 else None) for x, t in vals}

    def cell(k, t, d):
        m, lo, hi = S[t][k]
        s = f'{m:.{d}f}'
        s = {'best': f'\\textbf{{{s}}}', 'second': f'\\underline{{{s}}}'}.get(order[k][t], s)
        return f'\\makecell{{{s}\\\\[-1pt] {{\\tiny [{lo:.{d}f}, {hi:.{d}f}]}}}}'

    L = [r'% requires \usepackage{booktabs,makecell,multirow,colortbl,xcolor,graphicx,pifont}',
         r'\begin{table*}[t]', r'\centering', r'\setlength{\tabcolsep}{5pt}', r'\renewcommand{\arraystretch}{1.15}',
         r'\caption{\textbf{Intuitive-anatomy benchmark.} Violation of expectation on 100 held-out CT-RATE scans: case-level AUROC of edited vs.\ unedited scans, '
         r'with the score read inside the edited region. \emph{Anatomical violations} ($\uparrow$): removal of a single rib (right 6, right 9, left 4), left--right and up--down heart flip, '
         r'and heart enlargement by 1.2 / 1.3 / 1.5. \emph{Specificity} ($\downarrow$, mean $|\mathrm{AUROC}-0.5|$, 0 = no reaction): '
         r'five appearance perturbations that keep the anatomy intact (noise $\sigma$=20/60\,HU, +40\,HU, blur, sharpen) and five sham edits (heart resampling, trachea--oesophagus sham, three rib shams) that run the editing pipeline '
         r'without changing the anatomy. \emph{Real abnormalities} ($\uparrow$): CT-RATE validation (300 scans), all-normal vs.\ $\geq$1 of 18 findings (lungs) and the mean '
         r'per-finding AUROC (organ region of each finding). Brackets: 95\% bootstrap CI. Rank: mean rank over the 12 metrics (lower is better). '
         r'\emph{No normal set}: trained on all unlabelled scans, without a curated normal-only training set (which itself needs labels or reports). \emph{3D}: native volumetric model (PatchCore scores 2D axial slices). \emph{In-domain}: no data outside CT-RATE ($^{\ddagger}$PatchCore uses an ImageNet WRN-50 up to layer 3, plus a memory bank of $10^5$ patch features). Params: parameters used at test time. '
         r'\textbf{Bold} / \underline{underlined}: best / second best.}', r'\label{tab:voe}',
         r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{l ccc c ccc cc ccc cc cc c}', r'\toprule',
         r'\multirow{2}{*}{Method} & \multirow{2}{*}{\makecell{No normal\\set}} & \multirow{2}{*}{3D} & \multirow{2}{*}{\makecell{In-\\domain}} & \multirow{2}{*}{Params} & \multicolumn{3}{c}{Rib removed $\uparrow$} & \multicolumn{2}{c}{Heart flipped $\uparrow$} & \multicolumn{3}{c}{Heart enlarged $\uparrow$} & \multicolumn{2}{c}{Specificity $\downarrow$} & \multicolumn{2}{c}{Real abnormalities $\uparrow$} & \multirow{2}{*}{Rank $\downarrow$} \\',
         r'\cmidrule(lr){6-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}\cmidrule(lr){14-15}\cmidrule(lr){16-17}',
         ' & & & & & ' + ' & '.join(h for _, h, _, _ in COLS) + r' & normal vs.\ abn. & 18-finding & \\', r'\midrule']
    for title, rows in GROUPS:
        L.append(rf'\multicolumn{{18}}{{l}}{{\cellcolor{{gray!12}}\textit{{{title}}}}} \\')
        for name, t in rows:
            cells = [cell(k, t, 3 if k in ('any', 'lab', 'sham', 'app') else 2) for k in keys]
            rk = f'{S_rank[t]:.1f}'
            rk = {'best': f'\\textbf{{{rk}}}', 'second': f'\\underline{{{rk}}}'}.get(order['rank'][t], rk)
            m = META[t]; meta = ' & '.join([CK if x else XK for x in m[:3]] + [m[3]])
            L.append(f'{name} & {meta} & ' + ' & '.join(cells) + f' & {rk} \\\\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L += [r'\end{tabular}}', r'\end{table*}']
    open('voe/voe_table.tex', 'w').write('\n'.join(L) + '\n')
    json.dump({t: {**{k: list(v) for k, v in S[t].items()}, 'rank': S_rank[t]} for t in TAGS}, open('runs/baselines/voe_table_stats.json', 'w'), indent=1)
    for t in TAGS:
        print(f'{t:18s}', ' '.join(f'{S[t][k][0]:.3f}' for k in keys), f'rank {S_rank[t]:.2f}')


if __name__ == '__main__':
    main()
