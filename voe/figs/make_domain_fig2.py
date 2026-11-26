"""Domain-shift figure with the headline metric: all-normal vs abnormal scans, CT-RATE (in-domain, 300 validation scans,
>= 1 of 18 findings) -> NLST (external, zero-shot, 1187 scans, >= 1 coded non-nodule finding vs none), score in the lungs,
95 % bootstrap CI. (a) slopegraph; (b) rank in each domain and the two-domain mean rank.
Inputs: runs/baselines/main_table_stats.json (CT-RATE), runs/baselines/nlst_anyabn.json (NLST).
  python voe/figs/make_domain_fig2.py -> voe/figs/domain_shift_anyabn.{pdf,png}
"""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); os.chdir(ROOT)

INK, MUTED, GRID = '#3F345B', '#6f6788', '#e9e6f0'
J = {'S': '#A99BC9', 'B': '#7D6CA6', 'L': '#4B3D72'}          # JEPA, light -> dark with size
H = {'S': '#E6B3D2', 'B': '#D08AB6', 'L': '#A8618F'}          # HU, light -> dark with size
BASE, BASE_TXT = '#b5b5b5', '#7a7a7a'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': MUTED, 'axes.linewidth': 0.8})

M = [('AE', 'bl_ae', BASE, 's', 1.2), ('DAE', 'bl_dae', BASE, '^', 1.2), ('PatchCore', 'pc_wrn', BASE, 'D', 1.2),
     ('HU-S', 'sc_s_hu', H['S'], 'o', 1.3), ('HU-B', 'sc_b_hu', H['B'], 'o', 1.3), ('HU-L', 'sc_l_hu_resume', H['L'], 'o', 1.5),
     ('JEPA-S', 'sc_s_jepa', J['S'], 'o', 1.5), ('JEPA-B', 'sc_b_jepa', J['B'], 'o', 1.8), ('JEPA-L', 'sc_l_jepa_resume', J['L'], 'o', 2.8)]
ct = json.load(open('runs/baselines/main_table_stats.json'))['ct']
nl = json.load(open('runs/baselines/nlst_anyabn.json'))['non-nodule (54-63)']
A = {t: ct[t]['any'] for _, t, *_ in M}; B = {t: nl[t]['lungs'] for _, t, *_ in M}
rank = lambda D: {t: r for r, t in enumerate(sorted(D, key=lambda t: -D[t][0]), 1)}
ra, rb = rank(A), rank(B)
mean_rank = {t: (ra[t] + rb[t]) / 2 for t in A}

fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 3.1), gridspec_kw={'width_ratios': [2.1, 1], 'wspace': 0.32})

# (a) per abnormal scan: fraction of normal scans it outranks (its mean is the AUROC); two violins per method
R = json.load(open('runs/baselines/anyabn_case_ranks.json'))
rng = np.random.RandomState(0); W = 0.34
for i, (name, t, col, mk, lw) in enumerate(M):
    for k, (ds, st, off) in enumerate((('ctrate', A[t], -0.2), ('nlst', B[t], 0.2))):
        v = np.array(R[ds][t]); x = i + off
        vp = a.violinplot(v, [x], widths=W, showextrema=False, bw_method=0.3)
        for bd in vp['bodies']:
            bd.set_facecolor(col); bd.set_edgecolor(col); bd.set_linewidth(0.5)
            bd.set_alpha(0.16 if ds == 'ctrate' else 0.34)
        a.scatter(x + rng.uniform(-W * 0.3, W * 0.3, len(v)), v, s=1.0, color=col, alpha=0.35 if ds == 'ctrate' else 0.5, lw=0, zorder=2)
        a.errorbar(x, st[0], yerr=[[st[0] - st[1]], [st[2] - st[0]]], fmt='o', ms=5 if t != 'sc_l_jepa_resume' else 6,
                   mfc='white' if ds == 'ctrate' else col, mec=INK if t.startswith('sc_') else BASE_TXT, mew=1.2,
                   color=INK if t.startswith('sc_') else BASE_TXT, elinewidth=1.0, capsize=0, zorder=4)
    a.text(i, 1.085, f'{A[t][0]:.2f}', ha='center', va='bottom', fontsize=5.8, color=MUTED)
    a.text(i, 1.045, f'{B[t][0]:.2f}', ha='center', va='bottom', fontsize=5.8, color=INK if t.startswith('sc_') else BASE_TXT,
           fontweight='bold' if t == 'sc_l_jepa_resume' else 'normal')
for x0, x1, lab in ((-0.5, 2.5, 'anomaly detection'), (2.5, 5.5, 'pixel prediction'), (5.5, 8.5, 'latent prediction (ours)')):
    a.text((x0 + x1) / 2, -0.165, lab, ha='center', va='top', fontsize=6.6, color=INK, transform=a.get_xaxis_transform())
    if x0 > 0:
        a.axvline(x0, color=GRID, lw=0.8, zorder=0)
a.axvspan(5.5, 8.5, color=J['S'], alpha=0.07, zorder=0)
a.axhline(0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
a.set_xlim(-0.55, 8.55); a.set_ylim(-0.02, 1.13)
a.set_xticks(range(len(M))); a.set_xticklabels([n.replace('PatchCore', 'Patch-\nCore') for n, *_ in M], fontsize=6.3)
for tl, (n, t, *_) in zip(a.get_xticklabels(), M):
    tl.set_color(INK if t.startswith('sc_') else BASE_TXT)
    if t == 'sc_l_jepa_resume':
        tl.set_fontweight('bold')
a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
a.set_ylabel('abnormal scan ranked above\nnormal scans (fraction)', color=INK, fontsize=7.5)
a.grid(axis='y', color=GRID, lw=0.6, zorder=0)
for s_ in ('top', 'right'):
    a.spines[s_].set_visible(False)
a.tick_params(colors=MUTED, labelcolor=INK, labelsize=7)
a.legend(handles=[Line2D([], [], ls='', marker='o', ms=5, mfc='white', mec=INK, mew=1.2, label='CT-RATE (in-domain)'),
                  Line2D([], [], ls='', marker='o', ms=5, mfc=INK, mec=INK, label='NLST (external, zero-shot)'),
                  Line2D([], [], color=INK, lw=1.0, label='AUROC, 95% CI')],
         frameon=False, fontsize=6.5, loc='upper center', ncol=3, labelcolor=INK, handletextpad=0.3, columnspacing=1.4, bbox_to_anchor=(0.5, -0.25))
a.text(-0.62, 1.085, 'CT-RATE', ha='right', va='bottom', fontsize=5.8, color=MUTED)
a.text(-0.62, 1.045, 'NLST', ha='right', va='bottom', fontsize=5.8, color=INK)
a.set_title('a   Normal vs. abnormal scans, in-domain and external', loc='left', pad=22, fontsize=9, fontweight='bold', color=INK)

# (b) rank in each domain + two-domain mean rank (dumbbell, sorted)
order = sorted(A, key=lambda t: (mean_rank[t], ra[t]))
lookup = {t: (name, col) for name, t, col, *_ in M}
for i, t in enumerate(order[::-1]):
    name, col = lookup[t]
    b.plot([ra[t], rb[t]], [i, i], color=GRID, lw=3.2, zorder=1, solid_capstyle='round')
    b.plot(ra[t], i, ls='', marker='o', ms=6.2, mfc='white', mec=col if t.startswith('sc_') else BASE_TXT, mew=1.5, zorder=3)
    b.plot(rb[t], i, ls='', marker='o', ms=6.2, mfc=col if t.startswith('sc_') else BASE, mec='white', mew=1.0, zorder=3)
    b.text(-0.35, i, f'{mean_rank[t]:.1f}', va='center', ha='center', fontsize=7, color=INK,
           fontweight='bold' if t == order[0] else 'normal')
b.text(-0.35, len(order) - 0.55, 'mean\nrank', va='bottom', ha='center', fontsize=6.5, color=MUTED, linespacing=0.9)
b.set_yticks(range(len(order))); b.set_yticklabels([lookup[t][0] for t in order[::-1]], fontsize=7)
for tl, t in zip(b.get_yticklabels(), order[::-1]):
    tl.set_color(INK if t.startswith('sc_') else BASE_TXT)
    if t == order[0]:
        tl.set_fontweight('bold')
b.set_xlim(9.5, -0.9); b.set_xticks(range(1, 10))
b.set_xlabel('rank (1 = best)', color=INK)
b.grid(axis='x', color=GRID, lw=0.6, zorder=0)
for s in ('top', 'right', 'left'):
    b.spines[s].set_visible(False)
b.tick_params(axis='y', length=0); b.tick_params(colors=MUTED, labelcolor=INK, labelsize=7)
b.legend(handles=[Line2D([], [], ls='', marker='o', ms=6, mfc='white', mec=INK, mew=1.4, label='CT-RATE'),
                  Line2D([], [], ls='', marker='o', ms=6, mfc=INK, mec='white', label='NLST')],
         frameon=False, fontsize=6.5, loc='upper left', labelcolor=INK, handletextpad=0.2, ncol=1, bbox_to_anchor=(0.0, 1.0))
b.set_title('b   Rank in each domain', loc='left', pad=22, fontsize=9, fontweight='bold', color=INK)
for ext in ('pdf', 'png'):
    fig.savefig(f'{HERE}/domain_shift_anyabn.{ext}', dpi=300, bbox_inches='tight')
print({lookup[t][0]: (ra[t], rb[t], mean_rank[t]) for t in order})
