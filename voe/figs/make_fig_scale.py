"""MIDL Fig. 5 side panel: scale (ViT-S/B/L, full CT-RATE, seed 0; ViT-L after continued training).
Numbers from EXPERIMENTS.md overview (2026-09-30): VoE rib removal R6/L4/R9 (voe/bl_voe_summary.txt) and CT-RATE all-normal vs
>=1 finding, lungs (runs/baselines/with_l/ctrate_summary.txt).  python voe/figs/make_fig_scale.py -> voe/figs/fig_scale.{pdf,png}"""
import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
JEPA, HU, INK, MUTED, GRID = '#6A5A8F', '#D08AB6', '#3F345B', '#6f6788', '#e9e6f0'
S = ['S\n22M', 'B\n91M', 'L\n309M']
RIB = {'JEPA': [(0.85, 0.78, 0.72), (0.97, 0.91, 0.82), (0.97, 0.89, 0.91)], 'HU': [(0.10, 0.32, 0.03), (0.10, 0.23, 0.07), (0.12, 0.33, 0.04)]}
CTR = {'JEPA': [0.725, 0.752, 0.783], 'HU': [0.638, 0.619, 0.662]}
fig, axs = plt.subplots(1, 2, figsize=(4.4, 3.45))   # aspect matched to domain_shift_anyabn at 0.56 / 0.42 width
for ax, (title, D, mean) in zip(axs, [('Rib removed (3 ribs)', RIB, True), ('CT-RATE: any finding', CTR, False)]):
    for F, col in (('JEPA', JEPA), ('HU', HU)):
        y = [np.mean(v) for v in D[F]] if mean else D[F]
        if mean:
            lo = [min(v) for v in D[F]]; hi = [max(v) for v in D[F]]
            ax.fill_between(range(3), lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(range(3), y, '-o', color=col, ms=5, mec='white', mew=0.8, lw=1.6, label=F if F == 'JEPA' else 'HU twin')
    ax.axhline(0.5, color=MUTED, ls='--', lw=0.8); ax.set_xticks(range(3)); ax.set_xticklabels(S, fontsize=7)
    ax.set_ylim(0, 1.0); ax.set_title(title, fontsize=8, loc='left', color=INK, fontweight='bold')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7, length=0); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
axs[0].set_ylabel('AUROC', fontsize=7.5, color=INK); axs[0].legend(fontsize=6.5, frameon=False, loc='center right')
fig.tight_layout()
for ext in ('pdf', 'png'): fig.savefig(f'{HERE}/fig_scale.{ext}', dpi=250, facecolor='white')
print('saved')
