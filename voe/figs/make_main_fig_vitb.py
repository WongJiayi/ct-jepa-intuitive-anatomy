"""Main-figure panels for the VoE result, FULL-DATA ViT-B version (one seed; derived from make_main_fig.py, 2026-11-25).

Per case: log(edited / null) residual inside the edit region, averaged over the three seeds of a family;
points are the geometric-mean ratio, bars the 95 % case-bootstrap CI.
  structural edits, ribs, heart scaling, shams, 200 vs 400 epochs: per-edit-mask metric (ribfinal / editsfinal / ep200 blocks)
  appearance perturbations: heart-cube region of the final block (the perturbation is global, any region works)
Liver edits are left out (their sham is not clean).
  python voe/figs/make_main_fig.py  ->  voe/figs/voe_main.{png,pdf}
"""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.dirname(HERE)
# palette from the Nature 13 June 2024 cover: muted violet (JEPA, hero), orchid pink (HU), lavender emphasis band,
# pale mist blue calm band, indigo plum ink
JEPA, HU, INK, MUTED, GRID = '#6A5A8F', '#D08AB6', '#3F345B', '#6f6788', '#e9e6f0'
EMPH, CALM = '#B59BC8', '#DDE6F3'
COL = {'JEPA': JEPA, 'HU': HU}; EDGE = {'JEPA': '#3F345B', 'HU': '#a8618f'}
rng = np.random.RandomState(0)
fam = lambda m: 'JEPA' if 'jepa' in m else 'HU'   # full-data ViT-B tags: sc_b_jepa / sc_b_hu


def load(pattern):
    rows = []
    for f in sorted(glob.glob(f'{V}/{pattern}')):
        if 'summary' not in f:
            rows += json.load(open(f))
    return rows


def per_case(rows, cond, F):
    """seed-averaged log-ratio per case for one family."""
    d = {}
    for r in rows:
        if r['cond'] == cond and fam(r['model']) == F:
            d.setdefault(r['case'], []).append(r['log_ratio'])
    return np.array([np.mean(v) for v in d.values()])


def stat(v):
    bs = [rng.choice(v, len(v)).mean() for _ in range(5000)]
    return np.exp(v.mean()), np.exp(np.percentile(bs, 2.5)), np.exp(np.percentile(bs, 97.5))


# final block: log-ratio from the heart-cube means
fin = load('scale_final_sc_b_*.json')
null = {(r['model'], r['case']): r['edit_mean'] for r in fin if r['cond'] == 'null'}
for r in fin:
    r['log_ratio'] = float(np.log(r['edit_mean'] / null[(r['model'], r['case'])]))
rib, edt, e200 = load('scale_ribfinal_sc_b_*.json'), load('scale_editsfinal_sc_b_*.json'), load('ep200_sc_b_*.json')
for r in fin:
    r['null_mean'] = null[(r['model'], r['case'])]
struct_rows = rib + edt
allrows = fin + struct_rows


def auroc(rows, cond, F, nb=2000):
    """case-level AUROC: seed-averaged region residual of edited scans vs the same region in unedited scans
    (all cases pooled, unpaired: can the edited scan be picked out by its surprise alone); 95 % case bootstrap."""
    d = {}
    for r in rows:
        if r['cond'] == cond and fam(r['model']) == F:
            d.setdefault(r['case'], []).append((r['edit_mean'], r['null_mean']))
    e = np.array([np.mean([x[0] for x in v]) for v in d.values()]); n = np.array([np.mean([x[1] for x in v]) for v in d.values()])
    f = lambda a, b: (a[:, None] > b[None]).mean()
    bs = [f(e[ix], n[ix]) for ix in (rng.randint(0, len(e), len(e)) for _ in range(nb))]
    return f(e, n), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def case_ranks(rows, cond, F):
    """per edited case: fraction of unedited cases whose region residual it exceeds; the mean over cases is the AUROC."""
    d = {}
    for r in rows:
        if r['cond'] == cond and fam(r['model']) == F:
            d.setdefault(r['case'], []).append((r['edit_mean'], r['null_mean']))
    e = np.array([np.mean([x[0] for x in v]) for v in d.values()]); n = np.array([np.mean([x[1] for x in v]) for v in d.values()])
    return (e[:, None] > n[None]).mean(1)


def dist(ax, x, F, ranks, s, w=0.13):
    vp = ax.violinplot(ranks, [x], widths=2 * w, showextrema=False, bw_method=0.25)
    for bd in vp['bodies']:
        bd.set_facecolor(COL[F]); bd.set_edgecolor(COL[F]); bd.set_alpha(0.3); bd.set_linewidth(0.6)
    ax.scatter(x + rng.uniform(-w * 0.45, w * 0.45, len(ranks)), ranks, s=2.2, color=COL[F], alpha=0.45, lw=0, zorder=2)
    m, lo, hi = s
    ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt='o', ms=5.5, mfc='white', mec=EDGE[F], mew=1.4,
                color=EDGE[F], lw=1.4, zorder=4)


def style(ax, ylabel=True, ref=1):
    ax.axhline(ref, color=INK, lw=0.9, ls=(0, (4, 3)), alpha=0.85, zorder=1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7.5, width=0.8)
    ax.grid(axis='y', color=GRID, lw=0.6, zorder=0)
    if ylabel:
        ax.set_ylabel(ylabel if isinstance(ylabel, str) else 'surprise  (edited / null residual)', fontsize=8, color=INK)


def dots(ax, x, F, s, filled=True, dx=0.0, label=None):
    m, lo, hi = s
    ax.errorbar(x + dx, m, yerr=[[m - lo], [hi - m]], fmt='o', ms=6.5, lw=1.6, capsize=0, color=COL[F],
                mfc=COL[F] if filled else 'white', mec=EDGE[F] if filled else COL[F], mew=1.0 if filled else 1.6,
                zorder=3, label=label)


def title(ax, t):
    ax.set_title(t, loc='left', fontsize=9, fontweight='bold', color=INK)


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
fig = plt.figure(figsize=(7.2, 6.0))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], width_ratios=[1, 1.1, 0.95])
ax_a = fig.add_subplot(gs[0, :]); ax_b, ax_c, ax_d = (fig.add_subplot(gs[1, i]) for i in range(3))

# (a) structure vs appearance, case-level AUROC (edited scans vs unedited scans, surprise alone)
ax = ax_a
S = [('heart_flip_lr', 'heart\nL-R'), ('heart_flip_ud', 'heart\nU-D'), ('swap_trachea_esoph', 'trachea\n↔ oesoph.'),
     ('remove_rib_R6', 'rib R6\nremoved'), ('remove_rib_L4', 'rib L4\nremoved'), ('remove_rib_R9', 'rib R9\nremoved')]
A = [('app_noise', 'noise\nσ20'), ('app_noise60', 'noise\nσ60'), ('app_shift', '+40\nHU'), ('app_blur', 'blur'), ('app_sharp', 'sharpen')]
items = S + A
ax.axvspan(-0.5, len(S) - 0.5, color=EMPH, alpha=0.22, lw=0, zorder=0)
ax.axvspan(len(S) - 0.5, len(items) - 0.5, color=CALM, alpha=0.55, lw=0, zorder=0)
for i, (c, lab) in enumerate(items):
    for F, dx in (('JEPA', -0.19), ('HU', 0.19)):
        dist(ax, i + dx, F, case_ranks(allrows, c, F), auroc(allrows, c, F))
ax.set_xticks(range(len(items))); ax.set_xticklabels([l for _, l in items], fontsize=7)
ax.set_xlim(-0.5, len(items) - 0.5); ax.set_ylim(-0.04, 1.14); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.text((len(S) - 1) / 2, 1.075, 'structural violation: should be detected', ha='center', fontsize=8, color=INK, fontweight='bold')
ax.text(len(S) + (len(A) - 1) / 2, 1.075, 'appearance change: should stay at chance', ha='center', fontsize=8, color=INK)
style(ax, ref=0.5, ylabel='AUROC  (edited vs normal)')
ax.text(len(items) - 0.55, 0.52, 'chance', ha='right', va='bottom', fontsize=6.5, color=MUTED)
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(fc=COL['JEPA'], alpha=0.55, label='JEPA'), Patch(fc=COL['HU'], alpha=0.55, label='HU'),
                   Line2D([], [], marker='o', ls='', ms=5.5, mfc='white', mec=INK, mew=1.3, label='AUROC (95% CI)'),
                   Line2D([], [], marker='o', ls='', ms=2.5, mfc=MUTED, mec='none', alpha=0.7, label='one case')],
          frameon=False, fontsize=7, loc='lower right', ncol=4, labelcolor=INK, bbox_to_anchor=(1.0, 1.0),
          handlelength=1.2, columnspacing=1.0, borderaxespad=0.1)
ax.set_ylabel('edited scan ranked above\nnormal scans (fraction)', fontsize=8, color=INK)
title(ax, 'a  Surprise tracks anatomy, not image appearance')


# (b) heart scaling dose-response, AUROC; reference: each model's AUROC for sharpening (no anatomical change)
ax = ax_b
xs = [1.0, 1.1, 1.2, 1.3, 1.5]; cs = ['sham_heart_resample', 'heart_scale_1.1', 'heart_scale_1.2', 'heart_scale_1.3', 'heart_scale_1.5']
ax.axvspan(1.05, 1.35, color=CALM, alpha=0.55, lw=0, zorder=0)
ax.axvspan(1.35, 1.62, color=EMPH, alpha=0.22, lw=0, zorder=0)
ax.text(1.2, 1.1, 'clinical\ncardiomegaly', ha='center', va='top', fontsize=6.5, color=INK)
ax.text(1.485, 1.1, 'beyond\nreal range', ha='center', va='top', fontsize=6.5, color=INK, fontweight='bold')
for F in ('HU', 'JEPA'):
    st = np.array([auroc(edt, c, F) for c in cs])
    ax.fill_between(xs, st[:, 1], st[:, 2], color=COL[F], alpha=0.25, lw=0, zorder=2)
    ax.plot(xs, st[:, 0], '-o', color=COL[F], lw=2, ms=5, mfc=COL[F], mec='white', mew=1, zorder=3)
    ax.text(1.53, st[-1, 0], F, color=INK, fontsize=8, va='center')
sh = auroc(fin, 'app_sharp', 'HU')[0]
ax.axhline(sh, color=EDGE['HU'], lw=1, ls=(0, (1.5, 1.5)), zorder=1)
ax.text(0.99, sh + 0.015, f'HU on sharpening alone ({sh:.2f})', fontsize=6.3, color=EDGE['HU'], va='bottom')
ax.set_xticks(xs); ax.set_xticklabels(['sham', '1.1', '1.2', '1.3', '1.5'], fontsize=7)
ax.set_xlim(0.97, 1.62); ax.set_ylim(0.2, 1.12); ax.set_yticks([0.25, 0.5, 0.75, 1])
style(ax, ref=0.5, ylabel='AUROC  (edited vs normal)')
ax.set_xlabel('heart enlargement (× linear)', fontsize=8, color=INK)
title(ax, 'b  Heart size')

# (c) rib removal vs sham: dumbbell, sham (hollow) -> rib removed (filled), AUROC
ax = ax_c
ribs = ['R6', 'L4', 'R9']
ylab, y = [], 0
ax.axhspan(-0.5, 2.5, color=EMPH, alpha=0.22, lw=0, zorder=0)
for F in ('JEPA', 'HU'):
    for rb in ribs:
        s0, s1 = auroc(edt, f'sham_rib_{rb}', F), auroc(struct_rows, f'remove_rib_{rb}', F)
        ax.annotate('', xy=(s1[0], y), xytext=(s0[0], y), zorder=2,
                    arrowprops=dict(arrowstyle='-|>', color=COL[F], lw=1.8, shrinkA=4, shrinkB=5, mutation_scale=9))
        ax.plot(s0[0], y, 'o', ms=6.5, mfc='white', mec=COL[F], mew=1.6, zorder=3)
        ax.errorbar(s1[0], y, xerr=[[s1[0] - s1[1]], [s1[2] - s1[0]]], fmt='o', ms=6.5, mfc=COL[F], mec=EDGE[F],
                    mew=1, color=COL[F], lw=1.4, zorder=4)
        ylab.append(f'{F}  rib {rb}'); y += 1
    y += 0.0
ax.set_yticks(range(len(ylab))); ax.set_yticklabels(ylab, fontsize=7); ax.invert_yaxis()
ax.axvline(0.5, color=INK, lw=0.9, ls=(0, (4, 3)), alpha=0.85, zorder=1)
ax.set_xlim(-0.03, 1.03); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
for s in ('left', 'bottom'):
    ax.spines[s].set_color(MUTED); ax.spines[s].set_linewidth(0.8)
ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7, width=0.8)
ax.grid(axis='x', color=GRID, lw=0.6, zorder=0)
ax.set_xlabel('AUROC  (○ sham → ● rib removed)', fontsize=8, color=INK)
title(ax, 'c  Missing rib vs sham')

# (d) 200 -> 400 epochs: per-case distribution, three ribs pooled
ax = ax_d
def pooled(rows, F):
    return np.concatenate([per_case(rows, f'remove_rib_{rb}', F) for rb in ribs])
ax.axvspan(1.5, 2.5, color=EMPH, alpha=0.22, lw=0, zorder=0)
pos = {('JEPA', 200): 0.8, ('HU', 200): 1.2, ('JEPA', 400): 1.8, ('HU', 400): 2.2}
for F in ('JEPA', 'HU'):
    means = []
    for ep, rows in ((200, e200), (400, rib)):
        v = pooled(rows, F); x = pos[(F, ep)]
        vp = ax.violinplot(np.exp(v), [x], widths=0.34, showextrema=False)
        for b in vp['bodies']:
            b.set_facecolor(COL[F]); b.set_edgecolor(COL[F]); b.set_alpha(0.28); b.set_linewidth(0.8)
        jit = rng.uniform(-0.07, 0.07, len(v))
        ax.scatter(x + jit, np.exp(v), s=3, color=COL[F], alpha=0.35, lw=0, zorder=2)
        m = stat(v); means.append(m[0])
        ax.errorbar(x, m[0], yerr=[[m[0] - m[1]], [m[2] - m[0]]], fmt='o', ms=6, mfc='white', mec=EDGE[F], mew=1.4,
                    color=EDGE[F], lw=1.4, zorder=4)
        pct = 100 * (v > 0).mean()
        ax.text(x, 1.66, f'{pct:.0f}%', ha='center', fontsize=6.5, color=INK)
    ax.plot([pos[(F, 200)], pos[(F, 400)]], means, color=EDGE[F], lw=1.2, ls='-', alpha=0.8, zorder=3)
ax.text(0.55, 1.76, 'cases > 1:', fontsize=6.5, color=MUTED, ha='left')
ax.set_xticks([1, 2]); ax.set_xticklabels(['200', '400'])
ax.set_xlim(0.5, 2.5); ax.set_ylim(0.08, 1.85)
ax.set_xlabel('pre-training epochs', fontsize=8, color=INK); style(ax, ylabel='surprise  (edited / null residual)')
for x_, t_ in ((0.8, 'JEPA'), (1.2, 'HU'), (1.8, 'JEPA'), (2.2, 'HU')):
    ax.text(x_, 0.11, t_, color=INK, fontsize=6.5, ha='center')
title(ax, 'd  Over training')

fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(f'{HERE}/voe_main_vitb.{ext}', dpi=200, facecolor='white')
fig.savefig(f'{HERE}/voe_main_vitb_5x.png', dpi=1000, facecolor='white')      # 5x the default resolution
print('saved')
