"""MIDL figure: controlled JEPA design comparison (ViT-B, same data / budget / predictor / masking).
(a) RankMe over pre-training (train logs), (b) VoE structural AUROC, (c) specificity (appearance + sham, mean |AUROC-0.5|),
(d) capability (seg probes ML-linear / Dense EP, E0 rib confusion). Panels with missing evaluations show 'pending'.
  python voe/figs/make_fig_variants.py  ->  voe/figs/fig_variants.{pdf,png}"""
import json, os, glob
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); V = os.path.dirname(HERE); R = os.path.join(os.path.dirname(V), 'runs')
INK, MUTED, GRID = '#3F345B', '#6f6788', '#e9e6f0'
M = [  # label, run dir, VoE tag, colour (JEPA violet / HU pink as in the other figures; variants from the validated categorical palette)
    ('CT-JEPA (ours)', 'full_b_jepa', 'sc_b_jepa', '#6A5A8F'),
    ('EMA teacher', 'midl_b_ema', 'sc_b_ema', '#1baf7a'),
    ('crop SIGReg', 'midl_b_lejepa', 'sc_b_lejepa', '#eda100'),
    ('EMA + VICReg', 'midl_b_cjepa', 'sc_b_cjepa', '#2a78d6'),
    ('HU twin', 'full_b_hu', 'sc_b_hu', '#D08AB6')]
STRUCT = [('remove_rib_R6', 'rib R6', 'ribfinal'), ('remove_rib_L4', 'rib L4', 'ribfinal'), ('remove_rib_R9', 'rib R9', 'ribfinal'),
          ('heart_flip_lr', 'heart L-R', 'ribfinal'), ('heart_scale_1.3', 'heart x1.3', 'editsfinal')]
APP = ['app_noise', 'app_noise60', 'app_shift', 'app_blur', 'app_sharp']
SHAM = ['sham_heart_resample', 'sham_swap_trachea_esoph', 'sham_rib_R6', 'sham_rib_L4', 'sham_rib_R9']


def rows(block, tag):
    f = f'{V}/scale_{block}_{tag}.json'
    return json.load(open(f)) if os.path.exists(f) else None


def auc(rs, cond, key_null='null_mean'):
    v = [(r[key_null], r['edit_mean']) for r in rs if r['cond'] == cond]
    if not v: return np.nan
    v = np.array(v); return roc_auc_score(np.r_[np.zeros(len(v)), np.ones(len(v))], np.r_[v[:, 0], v[:, 1]])


def final_auc(rs, cond):                 # final block: null rows hold the unedited value, compare per case
    null = {r['case']: r['edit_mean'] for r in rs if r['cond'] == 'null'}
    v = np.array([(null[r['case']], r['edit_mean']) for r in rs if r['cond'] == cond and r['case'] in null])
    return roc_auc_score(np.r_[np.zeros(len(v)), np.ones(len(v))], np.r_[v[:, 0], v[:, 1]]) if len(v) else np.nan


def style(ax, t):
    ax.set_title(t, fontsize=8.5, loc='left', color=INK, fontweight='bold')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=7, length=0); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)


fig, axs = plt.subplots(1, 4, figsize=(11, 2.7), gridspec_kw=dict(width_ratios=[1.1, 1.6, 0.8, 1.2]))
# (a) RankMe over training
ax = axs[0]
for lab, run, tag, col in M:
    f = f'{R}/{run}/log.jsonl'
    if not os.path.exists(f): continue
    L = [json.loads(l) for l in open(f)]; e = np.array([d['epoch'] for d in L]); rk = np.array([d['rankme'] for d in L])
    ee = np.unique(e); rr = [rk[e == x].mean() for x in ee]
    ax.plot(ee, rr, color=col, lw=1.4, label=lab)
ax.set_xlabel('pre-training epoch', fontsize=7.5, color=INK); ax.set_ylabel('RankMe (effective dim.)', fontsize=7.5, color=INK)
style(ax, 'a  Representation rank'); ax.set_xlim(0, 400)
# (b) structural AUROC
ax = axs[1]; w = 0.16; x0 = np.arange(len(STRUCT))
for i, (lab, run, tag, col) in enumerate(M):
    vals = []
    for cond, _, blk in STRUCT:
        rs = rows(blk, tag); vals.append(auc(rs, cond) if rs else np.nan)
    ax.scatter(x0 + (i - 2) * w, vals, s=22, color=col, edgecolor='white', lw=0.6, zorder=3)
    if all(np.isnan(vals)): ax.text(x0[0] + (i - 2) * w, 0.05 + 0.07 * i, f'{lab}: pending', fontsize=6, color=col)
ax.axhline(0.5, color=MUTED, ls='--', lw=0.8); ax.set_ylim(0, 1.03); ax.set_xticks(x0); ax.set_xticklabels([s[1] for s in STRUCT], fontsize=7)
ax.set_ylabel('AUROC edited vs normal', fontsize=7.5, color=INK); style(ax, 'b  Anatomical violations ($\\uparrow$)')
# (c) specificity
ax = axs[2]
for i, (lab, run, tag, col) in enumerate(M):
    fin, edt = rows('final', tag), rows('editsfinal', tag)
    if fin and edt:
        s = np.mean([abs(final_auc(fin, c) - 0.5) for c in APP] + [abs(auc(edt, c) - 0.5) for c in SHAM])
        ax.bar(i, s, color=col, width=0.7)
    else:
        ax.text(i, 0.01, 'pending', rotation=90, fontsize=6, color=col, ha='center', va='bottom')
ax.set_xticks(range(len(M))); ax.set_xticklabels([m[0].split(' (')[0] for m in M], rotation=45, ha='right', fontsize=6.5)
ax.set_ylabel('mean |AUROC$-$0.5|', fontsize=7.5, color=INK); style(ax, 'c  Appearance + sham ($\\downarrow$)')
# (d) capability
ax = axs[3]; keys = ['ML-linear\nDice', 'Dense EP\nDice', 'E0 rib\nconfusion ($\\downarrow$)']; w = 0.16; x0 = np.arange(3)
for i, (lab, run, tag, col) in enumerate(M):
    pf, ef = f'{R}/{run}/probe_v2.json', f'{R}/e0/{run}.json'
    if os.path.exists(pf) and os.path.exists(ef):
        p, e = json.load(open(pf)), json.load(open(ef))['groups']
        ax.bar(x0 + (i - 2) * w, [p['ml_linear']['mean_dice'] * 100, p['dense_ep']['mean_dice'] * 100, e['ribs']['confusion_pooled'] * 100],
               width=w, color=col, label=lab)
ax.set_xticks(x0); ax.set_xticklabels(keys, fontsize=7); ax.set_ylabel('%', fontsize=7.5, color=INK); style(ax, 'd  General capability')
h = [plt.Line2D([], [], color=c, lw=0, marker='o', ms=6) for _, _, _, c in M]
fig.legend(h, [m[0] for m in M], loc='lower center', ncol=5, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ('pdf', 'png'): fig.savefig(f'{HERE}/fig_variants.{ext}', dpi=250, facecolor='white')
print('saved')
