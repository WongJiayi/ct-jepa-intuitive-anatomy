"""Every VoE condition used in the paper, one zoomed tile each, 3 x 7 grid for a two-column figure* (liver edits left out).
Groups: unedited | structural violations | shams (same pipeline, plausible anatomy) | appearance changes.
  python voe/figs/make_gallery.py  ->  voe/figs/voe_gallery.{png,pdf}
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 2)))
import paths as P
import os, sys
import numpy as np, nibabel as nib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from common import *

PIL = os.path.join(P.CACHE, 'voe_pilot2')
INK, REAL, SHAM = '#3F345B', '#D08AB6', '#7FA4C8'
GROUP = {'unedited': '#e9e6f0', 'structural violation': '#B59BC8', 'sham (same pipeline)': '#DDE6F3', 'appearance change': '#8FB79B'}
A, H, R = 'train_10056_a_2', 'train_10056_a_2', 'train_12733_a_2'
SOFT, LUNG, BONE = (-150, 250), (-1000, 300), (-250, 900)
# group, condition, case, mask to overlay (None = no mask), anchor mask for slice + zoom, view axis, window, label
TILES = [
    ('unedited', 'null', H, None, 'sham_heart_resample', 0, SOFT, 'unedited'),
    ('structural violation', 'heart_flip_lr', H, 'heart_flip_lr', 'sham_heart_resample', 0, SOFT, 'heart\nmirrored L-R'),
    ('structural violation', 'heart_flip_ud', H, 'heart_flip_ud', 'sham_heart_resample', 0, SOFT, 'heart\nflipped U-D'),
    ('structural violation', 'swap_trachea_esoph', A, 'swap_trachea_esoph', 'swap_trachea_esoph', 0, LUNG, 'trachea ↔\noesophagus'),
    ('structural violation', 'remove_rib_R6', R, 'remove_rib_R6', 'remove_rib_R6', 1, BONE, 'rib R6\nremoved'),
    ('structural violation', 'remove_rib_L4', A, 'remove_rib_L4', 'remove_rib_L4', 1, BONE, 'rib L4\nremoved'),
    ('structural violation', 'remove_rib_R9', A, 'remove_rib_R9', 'remove_rib_R9', 1, BONE, 'rib R9\nremoved'),
    ('structural violation', 'heart_scale_1.1', H, 'heart_scale_1.1', 'heart_scale_1.5', 0, SOFT, 'heart\n×1.1'),
    ('structural violation', 'heart_scale_1.2', H, 'heart_scale_1.2', 'heart_scale_1.5', 0, SOFT, 'heart\n×1.2'),
    ('structural violation', 'heart_scale_1.3', H, 'heart_scale_1.3', 'heart_scale_1.5', 0, SOFT, 'heart\n×1.3'),
    ('structural violation', 'heart_scale_1.5', H, 'heart_scale_1.5', 'heart_scale_1.5', 0, SOFT, 'heart\n×1.5'),
    ('sham (same pipeline)', 'sham_heart_resample', H, 'sham_heart_resample', 'heart_scale_1.5', 0, SOFT, 'heart\nresampled'),
    ('sham (same pipeline)', 'sham_swap_trachea_esoph', A, 'sham_swap_trachea_esoph', 'swap_trachea_esoph', 0, LUNG, 'trachea +\noesoph. in place'),
    ('sham (same pipeline)', 'sham_rib_R6', R, 'sham_rib_R6', 'remove_rib_R6', 1, BONE, 'intercostal\nfill (R6)'),
    ('sham (same pipeline)', 'sham_rib_L4', A, 'sham_rib_L4', 'remove_rib_L4', 1, BONE, 'intercostal\nfill (L4)'),
    ('sham (same pipeline)', 'sham_rib_R9', A, 'sham_rib_R9', 'remove_rib_R9', 1, BONE, 'intercostal\nfill (R9)'),
    ('appearance change', 'app_noise', H, None, 'sham_heart_resample', 0, SOFT, 'noise\nσ20 HU'),
    ('appearance change', 'app_noise60', H, None, 'sham_heart_resample', 0, SOFT, 'noise\nσ60 HU'),
    ('appearance change', 'app_shift', H, None, 'sham_heart_resample', 0, SOFT, '+40 HU\nshift'),
    ('appearance change', 'app_blur', H, None, 'sham_heart_resample', 0, SOFT, 'blur\nσ1'),
    ('appearance change', 'app_sharp', H, None, 'sham_heart_resample', 0, SOFT, 'sharpen'),
]
C = {}


def vol(n, c):
    if (n, c) not in C:
        C[(n, c)] = nii_to_mp4(np.asarray(nib.load(f'{PIL}/{n}/{c}.nii.gz').dataobj, dtype=np.float32), 'linear')[0]
    return C[(n, c)]


def mask(n, c):
    k = (n, c, 'm')
    if k not in C:
        C[k] = nii_to_mp4(np.asarray(nib.load(f'{PIL}/{n}/{c}_mask.nii.gz').dataobj, dtype=np.float32), 'nearest')[0] > 0.5
    return C[k]


def view(n, anchor, axis, sham_for_rib=None):
    """slice index and square zoom window around the anchor mask (ribs: coronal slice shared with the sham band)."""
    m = mask(n, anchor)
    if axis == 1:
        other = mask(n, sham_for_rib) if sham_for_rib else m
        k = int(np.argmax(m.sum((0, 2)) * other.sum((0, 2))))
        m2 = m[:, k] | other[:, k]
    else:
        k = int(np.argmax(m.sum((1, 2)))); m2 = m[k]
    yy, xx = np.where(m2)
    c0, c1 = (yy.min() + yy.max()) // 2, (xx.min() + xx.max()) // 2
    h = max(int(max(np.ptp(yy), np.ptp(xx)) / 2 + 12), 26)
    return k, (c0, c1, h)


def crop(img, win, fill):
    """square crop, padded with `fill` where the window leaves the volume."""
    c0, c1, h = win
    return np.pad(img, h, constant_values=fill)[c0:c0 + 2 * h, c1:c1 + 2 * h]


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
NC = 7; NR = (len(TILES) + NC - 1) // NC
fig, grid = plt.subplots(NR, NC, figsize=(7.2, 1.3 * NR))
axs = grid.ravel()
for i, (g, c, n, mc, anchor, axis, (lo, hi), lab) in enumerate(TILES):
    rib = c.split('_')[-1] if 'rib' in c else None
    k, win = view(n, anchor, axis, f'sham_rib_{rib}' if rib else None)
    img = vol(n, c)[:, k] if axis == 1 else vol(n, c)[k]
    ax = axs[i]; ax.imshow(crop(img, win, -1024), cmap='gray', vmin=lo, vmax=hi, interpolation='bilinear')
    if mc is not None:
        m = crop(mask(n, mc)[:, k] if axis == 1 else mask(n, mc)[k], win, False)
        col = SHAM if g.startswith('sham') else REAL
        rgba = np.zeros(m.shape + (4,)); rgba[m] = to_rgba(col, 0.36); ax.imshow(rgba, interpolation='nearest')
        ax.contour(m.astype(float), [0.5], colors=[col], linewidths=0.9)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(GROUP[g]); s.set_linewidth(1.8)
    ax.set_xlabel(lab, fontsize=6.5, color=INK, linespacing=1.05, labelpad=2)
fig.subplots_adjust(left=0.005, right=0.995, top=0.935, bottom=0.07, wspace=0.04, hspace=0.46)
# group bar above each run of tiles of one group within a row
for r in range(NR):
    run = list(range(r * NC, min((r + 1) * NC, len(TILES))))
    segs, start = [], run[0]
    for a_, b_ in zip(run, run[1:] + [None]):
        if b_ is None or TILES[b_][0] != TILES[a_][0]:
            segs.append((start, a_)); start = b_
    for s0, s1 in segs:
        g = TILES[s0][0]; p0, p1 = axs[s0].get_position(), axs[s1].get_position()
        fig.patches.append(plt.Rectangle((p0.x0, p0.y1 + 0.012), p1.x1 - p0.x0, 0.03, transform=fig.transFigure,
                                         color=GROUP[g], alpha=0.8, lw=0))
        fig.text((p0.x0 + p1.x1) / 2, p0.y1 + 0.027, g if g != 'unedited' else 'null', ha='center', va='center',
                 fontsize=7, color=INK, fontweight='bold')
for ext in ('png', 'pdf'):
    fig.savefig(f'{HERE}/voe_gallery.{ext}', dpi=220, facecolor='white')
print('saved')
