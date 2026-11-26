"""Table 1 (capability matching), full-data models: segmentation probes (Dice %) and E0 confusion (%) for JEPA / HU at
ViT-S (3 seeds, mean +- s.d.), ViT-B and ViT-L (resumed). Reads runs/<run>/probe_v2.json and runs/e0/<run>.json.
  python voe/make_capability_table.py -> voe/capability_table.tex
"""
import json, os
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
RUNS = {('S', 'JEPA'): ['full_s_jepa', 'full_s_jepa_s2', 'full_s_jepa_s3'], ('S', 'HU'): ['full_s_hu', 'full_s_hu_s1', 'full_s_hu_s2'],
        ('B', 'JEPA'): ['full_b_jepa:ps'], ('B', 'HU'): ['full_b_hu:ps'],
        ('L', 'JEPA'): ['full_l_jepa_resume:ps'], ('L', 'HU'): ['full_l_hu_resume:ps']}
# 'run:ps' = one pre-trained encoder, probes and E0 refitted with probe seeds 0/1/2 (runs/run_probe_seeds.py)
PARAMS = {'S': '27M', 'B': '91M', 'L': '309M'}
E0 = [('thoracic_vertebrae_T1_T12', 'thoracic vert.'), ('ribs', 'ribs'), ('paired_LR', 'left/right'), ('other', 'other')]


def vals(r, s=None):
    pf = f'runs/{r}/probe_v2.json' if s is None else f'runs/{r}/probe_v2_ps{s}.json'
    ef = f'runs/e0/{r}.json' if not s else f'runs/e0/{r}_ps{s}.json'
    p = json.load(open(pf)); e = json.load(open(ef))['groups']
    return [p['ml_linear']['mean_dice'] * 100, p['dense_ep']['mean_dice'] * 100] + [e[k]['confusion_pooled'] * 100 for k, _ in E0]


def main():
    S = {k: np.array([vals(r[:-3], i) for r in rs for i in (0, 1, 2)] if rs[0].endswith(':ps') else [vals(r) for r in rs]) for k, rs in RUNS.items()}
    L = [r'% requires \usepackage{booktabs,multirow}',
         r'\begin{table}[t]', r'\centering', r'\setlength{\tabcolsep}{3.2pt}',
         r'\caption{\textbf{Capability matching.} The two models of each pair share architecture, data (19.6k unlabelled CT-RATE scans) and training budget and differ only in the prediction target. '
         r'Frozen-encoder segmentation probes (mean Dice over the 94 TotalSegmentator structures present in the 300 validation scans, \%, $\uparrow$) and E0 confusion between neighbouring structures of the same kind (\%, $\downarrow$). '
         r'Bold: better of the pair; $\Delta$: advantage of JEPA over HU in points (positive = JEPA better, for both Dice and confusion). Mean $\pm$ s.d.: ViT-S over 3 pre-training seeds, ViT-B/L over 3 probe seeds (encoder fixed). ViT-B/L probes use 18/24 attention heads of width 128 in the Dense-EP head (8 for ViT-S).}',
         r'\label{tab:capability}', r'\resizebox{\columnwidth}{!}{%', r'\begin{tabular}{ll cc cccc}', r'\toprule',
         r' & & \multicolumn{2}{c}{Probe Dice $\uparrow$} & \multicolumn{4}{c}{E0 confusion $\downarrow$} \\',
         r'\cmidrule(lr){3-4}\cmidrule(lr){5-8}',
         r'Size & Target & ML-linear & Dense EP & ' + ' & '.join(n for _, n in E0) + r' \\', r'\midrule']
    for size in ('S', 'B', 'L'):
        for i, tgt in enumerate(('HU', 'JEPA')):
            a = S[(size, tgt)]; o = S[(size, 'JEPA' if tgt == 'HU' else 'HU')]
            cells = []
            for j in range(a.shape[1]):
                m = a[:, j].mean(); better = (m > o[:, j].mean()) if j < 2 else (m < o[:, j].mean())
                s = f'{m:.1f}' + (f' {{\\scriptsize$\\pm$ {a[:, j].std(ddof=1):.1f}}}' if len(a) > 1 else '')
                cells.append(f'\\textbf{{{s}}}' if better else s)
            first = rf'\multirow{{2}}{{*}}{{ViT-{size} ({PARAMS[size]})}}' if i == 0 else ''
            name = 'pixel (HU)' if tgt == 'HU' else 'latent (JEPA)'
            L.append(f'{first} & {name} & ' + ' & '.join(cells) + r' \\')
        jm, hm = S[(size, 'JEPA')].mean(0), S[(size, 'HU')].mean(0)
        d = [jm[j] - hm[j] if j < 2 else hm[j] - jm[j] for j in range(len(jm))]       # JEPA advantage: + = JEPA better
        L.append(r' & \textit{$\Delta$ (JEPA adv.)} & ' + ' & '.join(f'\\textit{{{v:+.1f}}}' for v in d) + r' \\')
        L.append(r'\midrule')
    L[-1] = r'\bottomrule'
    L += [r'\end{tabular}}', r'\end{table}']
    open('voe/capability_table.tex', 'w').write('\n'.join(L) + '\n')
    for k, a in S.items():
        print(k, np.round(a.mean(0), 1), np.round(a.std(0, ddof=1), 1) if len(a) > 1 else '')


if __name__ == '__main__':
    main()
