"""NLST external table: capability-matched JEPA vs HU at each size, zero-shot, every NLST finding with >= 10 positives,
grouped a priori into diffuse / structural findings and nodule-type findings (12 mm patches: small nodules are below
the model's resolution, cf. the lesion experiments). Cells: AUROC (lungs score) of JEPA and HU and the paired
difference with a 95 % bootstrap CI (same resampled scans for both models).
  HOME=$PWD/.idc_data XDG_DATA_HOME=$PWD/.idc_data PYTHONPATH=$PWD/.idcpkg python voe/make_nlst_table.py -> voe/nlst_table.tex"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import json, os, sys
import numpy as np
from scipy.stats import rankdata
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
PREP = os.path.join(P.DATA, 'nlst_zenodo16792855/zs_prep')
DIFFUSE = [(59, 'Emphysema'), (61, 'Reticular opacities / fibrosis / scar'), (55, 'Pleural thickening / effusion'),
           (60, 'Significant cardiovascular abnormality'), (56, 'Hilar / mediastinal adenopathy or mass'), (58, 'Consolidation'),
           (54, 'Atelectasis'), (63, 'Other significant abnormality above diaphragm')]
NODULE = [(52, 'Micronodules ($<$4\\,mm)'), (53, 'Benign calcified nodules'), (62, '$\\geq$6 non-suspicious nodules')]
SIZES = [('ViT-S', 'sc_s_jepa', 'sc_s_hu'), ('ViT-B', 'sc_b_jepa', 'sc_b_hu'), ('ViT-L', 'sc_l_jepa_resume', 'sc_l_hu_resume')]


def auc(s, y):
    r = rankdata(s); n1, n0 = y.sum(), (~y).sum(); return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    from idc_index import index
    c = index.IDCClient(); c.fetch_index('clinical_index'); ct = c.get_clinical_table('nlst_ctab'); ct['pid'] = ct['pid'].astype(str)
    names = sorted(os.listdir(PREP)); key = lambda n: (n.split('_')[0], int(n.split('_')[1][1:]))
    have = {(p, y): set(g['sct_ab_desc'].dropna().astype(int)) for (p, y), g in ct.groupby(['pid', ct['study_yr'].astype(int)])}
    S = json.load(open('runs/baselines/with_l/scores_nlst.json'))
    fill = lambda v: np.nan_to_num(np.array(v, float), nan=np.nanmedian(v))
    rng = np.random.RandomState(0); B = [rng.randint(0, len(names), len(names)) for _ in range(2000)]
    res = {}
    for code, _ in DIFFUSE + NODULE:
        y = np.array([code in have.get(key(n), set()) for n in names])
        res[code] = {'n': int(y.sum())}
        for sz, j, h in SIZES:
            a, b = fill(S[j]['lungs']), fill(S[h]['lungs'])
            bs = [auc(a[ix], y[ix]) - auc(b[ix], y[ix]) for ix in B if 0 < y[ix].sum() < len(ix)]
            res[code][sz] = (auc(a, y), auc(b, y), auc(a, y) - auc(b, y), *np.percentile(bs, [2.5, 97.5]))
    json.dump(res, open('runs/baselines/nlst_table_stats.json', 'w'), indent=1)

    def row(code, name):
        r = res[code]; cells = []
        for sz, _, _ in SIZES:
            ja, ha, d, lo, hi = r[sz]
            js = f'\\textbf{{{ja:.3f}}}' if ja > ha else f'{ja:.3f}'
            hs = f'\\textbf{{{ha:.3f}}}' if ha > ja else f'{ha:.3f}'
            ds = f'{d:+.3f}'; ds = f'\\textbf{{{ds}}}$^{{\\ast}}$' if lo > 0 else (f'{ds}$^{{\\dagger}}$' if hi < 0 else ds)
            cells += [js, hs, f'\\makecell{{{ds}\\\\[-1pt] {{\\tiny [{lo:+.2f}, {hi:+.2f}]}}}}']
        return f'{name} & {r["n"]} & ' + ' & '.join(cells) + r' \\'

    def summary(group):
        cells = []
        for sz, _, _ in SIZES:
            w = sum(res[c][sz][2] > 0 for c, _ in group); s = sum(res[c][sz][3] > 0 for c, _ in group)
            cells += [rf'\multicolumn{{3}}{{c}}{{JEPA $>$ HU in {w}/{len(group)} ({s} sig.)}}']
        return r'\textit{summary} & & ' + ' & '.join(cells) + r' \\'

    L = [r'% requires \usepackage{booktabs,makecell,multirow,colortbl,xcolor,graphicx}',
         r'\begin{table*}[t]', r'\centering', r'\setlength{\tabcolsep}{4pt}', r'\renewcommand{\arraystretch}{1.15}',
         r'\caption{\textbf{External zero-shot evaluation on NLST.} 1187 low-dose screening CTs (2002--2004, US scanners), radiologist-coded findings with $\geq$10 positives; '
         r'no model is retrained or re-calibrated. For each capability-matched pair (same architecture, data and budget; only the prediction target differs) the AUROC of the '
         r'masked-prediction surprise (top 10\% patches in the lungs) and the paired difference JEPA$-$HU with a 95\% bootstrap CI (same resampled scans for both models). '
         r'$^{\ast}$\,CI above 0; $^{\dagger}$\,CI below 0. Findings are grouped a priori: diffuse and structural findings, and nodule-type findings, which lie below the 12\,mm patch resolution.}',
         r'\label{tab:nlst}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{l c ccc ccc ccc}', r'\toprule',
         r'\multirow{2}{*}{NLST finding} & \multirow{2}{*}{$n^{+}$} & ' + ' & '.join(rf'\multicolumn{{3}}{{c}}{{{sz}}}' for sz, _, _ in SIZES) + r' \\',
         r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}',
         r' & & ' + ' & '.join(['JEPA', 'HU', '$\\Delta$'] * 3) + r' \\', r'\midrule',
         r'\multicolumn{11}{l}{\cellcolor{gray!12}\textit{Diffuse and structural findings}} \\']
    L += [row(c, n) for c, n in DIFFUSE] + [summary(DIFFUSE), r'\midrule',
          r'\multicolumn{11}{l}{\cellcolor{gray!12}\textit{Nodule-type findings}} \\'] + [row(c, n) for c, n in NODULE] + [summary(NODULE)]
    L += [r'\bottomrule', r'\end{tabular}}', r'\end{table*}']
    open('voe/nlst_table.tex', 'w').write('\n'.join(L) + '\n'); print('ok')


if __name__ == '__main__':
    main()
