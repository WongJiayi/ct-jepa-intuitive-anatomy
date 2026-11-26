"""Stimulus figure: real edit vs its sham (one held-out case per row), full slice + zoomed detail.
Columns: overview (null, zoom box) | null (zoom) | real edit (zoom, edit mask) | sham (zoom, sham mask).
  python voe/figs/make_sham_fig.py  ->  voe/figs/sham_edits.{png,pdf}
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 2)))
import paths as P
import os, sys
import numpy as np, nibabel as nib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Rectangle
from scipy import ndimage
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from common import *

PIL = os.path.join(P.CACHE, 'voe_pilot2')
INK, REAL, SHAM, BOX = '#3F345B', '#D08AB6', '#7FA4C8', '#6A5A8F'
C = {}


def vol(c, n):
    if (n, c) not in C:
        C[(n, c)] = nii_to_mp4(np.asarray(nib.load(f'{PIL}/{n}/{c}.nii.gz').dataobj, dtype=np.float32), 'linear')[0]
    return C[(n, c)]


def mask(c, n):
    k = (n, c + '_m')
    if k not in C:
        C[k] = nii_to_mp4(np.asarray(nib.load(f'{PIL}/{n}/{c}_mask.nii.gz').dataobj, dtype=np.float32), 'nearest')[0] > 0.5
    return C[k]


def overlay(ax, m, color, alpha=0.38):
    rgba = np.zeros(m.shape + (4,)); rgba[m] = to_rgba(color, alpha)
    ax.imshow(rgba, interpolation='nearest')
    ax.contour(m.astype(float), [0.5], colors=[color], linewidths=1.1)


ROWS = [  # case, real edit, sham, window (HU), title
    ('train_10056_a_2', 'swap_trachea_esoph', 'sham_swap_trachea_esoph', (-1000, 300), 'Trachea ↔ oesophagus'),
    ('train_10056_a_2', 'heart_scale_1.3', 'sham_heart_resample', (-150, 250), 'Heart ×1.3'),
    ('train_12733_a_2', 'remove_rib_R6', 'sham_rib_R6', (-250, 900), 'Rib R6 removed'),
]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
fig, axs = plt.subplots(len(ROWS), 4, figsize=(7.2, 1.9 * len(ROWS) + 0.3))
for i, (n, real, sham, (lo, hi), name) in enumerate(ROWS):
    nul = vol('null', n); mr, ms = mask(real, n), mask(sham, n)
    u = mr | ms
    ax_ = 1 if 'rib' in real else 0                    # ribs: coronal, so the rib and its cranio-caudal sham band share a slice
    cut = lambda a, k: a[:, k] if ax_ == 1 else a[k]
    z = int(np.argmax((mr.sum((0, 2)) * ms.sum((0, 2))) if ax_ == 1 else u.sum((1, 2))))
    m2 = cut(mr, z) | cut(ms, z)
    yy, xx = np.where(m2)
    c0, c1 = (yy.min() + yy.max()) // 2, (xx.min() + xx.max()) // 2
    half = int(max(yy.max() - yy.min(), xx.max() - xx.min()) / 2 + 14)
    half = max(half, 24)
    sl = (slice(max(c0 - half, 0), c0 + half), slice(max(c1 - half, 0), c1 + half))
    kw = dict(cmap='gray', vmin=lo, vmax=hi, interpolation='bilinear')
    ax = axs[i, 0]; ax.imshow(cut(nul, z), **kw)
    ax.add_patch(Rectangle((sl[1].start, sl[0].start), sl[1].stop - sl[1].start, sl[0].stop - sl[0].start,
                           fill=False, ec=BOX, lw=1.4))
    ax.set_ylabel(name, fontsize=8.5, color=INK, fontweight='bold')
    for j, (c, m, col, t) in enumerate((('null', None, None, 'unedited'), (real, mr, REAL, 'real edit'),
                                        (sham, ms, SHAM, 'sham (same pipeline)')), start=1):
        ax = axs[i, j]; ax.imshow(cut(vol(c, n), z)[sl], **kw)
        if m is not None:
            overlay(ax, cut(m, z)[sl], col)
        if j == 3 and 'rib' in real:                   # sham: the rib itself is untouched, show where it is
            ax.contour(cut(mr, z)[sl].astype(float), [0.5], colors=[REAL], linewidths=1.1, linestyles='--')
            yy_, xx_ = np.where(cut(mr, z)[sl])
            ax.annotate('rib intact', xy=(xx_.mean(), yy_.max()), xytext=(4, cut(mr, z)[sl].shape[0] - 6),
                        fontsize=7, color=INK, fontweight='bold', va='bottom', bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5),
                        arrowprops=dict(arrowstyle='-', color=REAL, lw=0.9))
            ax.text(4, 6, 'soft-tissue band\nfilled like the rib', fontsize=6.5, color=INK, va='top', fontweight='bold',
                    bbox=dict(fc='white', ec='none', alpha=0.75, pad=1.5))
        if i == 0:
            ax.set_title(t, fontsize=8.5, color=INK)
    if i == 0:
        axs[i, 0].set_title('overview', fontsize=8.5, color=INK)
    for ax in axs[i]:
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color('#d9d4e6')
    for s in axs[i, 1].spines.values():
        s.set_color(BOX); s.set_linewidth(1.4)
fig.tight_layout(h_pad=0.6, w_pad=0.4)
for ext in ('png', 'pdf'):
    fig.savefig(f'{HERE}/sham_edits.{ext}', dpi=220, facecolor='white')
print('saved')
