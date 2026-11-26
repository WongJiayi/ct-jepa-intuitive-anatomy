"""'Small image change, impossible anatomy': for four violations, the case whose edit changes the image least (slice SSIM)
among the cases the latent model (ViT-L) detects, shown before / after in full and zoomed, with the image-similarity
numbers and the surprise of the latent and the pixel model (ViT-L) for that case.
  python voe/figs/make_subtle_fig.py -> voe/figs/subtle_edits.{pdf,png}
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 2)))
import paths as P
import json, os, sys
import numpy as np, nibabel as nib
from scipy.ndimage import gaussian_filter
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); sys.path.insert(0, os.path.dirname(HERE))
os.chdir(ROOT)
from common import nii_to_mp4

PIL = os.path.join(P.CACHE, 'voe_pilot2')
INK, MUTED, JEPA, HU, EDGE = '#3F345B', '#6f6788', '#6A5A8F', '#C06FA3', '#E8B04B'
SOFT, LUNG, BONE = (-150, 250), (-1000, 300), (-250, 900)
WIDE = (-1000, 1000)                                                      # heart rows (user choice)
# condition, block, view axis (0 axial, 1 coronal), window, title, why it cannot occur
ROWS = [
    ('remove_rib_R6', 'ribfinal', 1, BONE, 'Right 6th rib removed',
     'A single rib\ncannot be absent\nbetween intact\nneighbours.'),
    ('swap_trachea_esoph', 'editsfinal', 0, LUNG, 'Trachea and oesophagus swapped',
     'The trachea\nalways lies\nanterior to the\noesophagus.'),
    ('heart_flip_lr', 'final', 0, WIDE, 'Heart mirrored left-right',
     'Isolated\ndextrocardia with\nnormal situs is\nexceedingly rare.'),
    ('heart_scale_1.2', 'editsfinal', 0, WIDE, 'Heart enlarged ×1.2',
     'A heart does\nnot grow\nuniformly, walls\nand all.'),
]
C = {}


def vol(n, c):
    if (n, c) not in C:
        C[(n, c)] = nii_to_mp4(np.asarray(nib.load(f'{PIL}/{n}/{c}.nii.gz').dataobj, dtype=np.float32), 'linear')[0]
    return C[(n, c)]


def mask(n, c):
    if (n, c, 'm') not in C:
        C[(n, c, 'm')] = nii_to_mp4(np.asarray(nib.load(f'{PIL}/{n}/{c}_mask.nii.gz').dataobj, dtype=np.float32), 'nearest')[0] > 0.5
    return C[(n, c, 'm')]


def sl(v, axis, k):
    return v[:, k] if axis == 1 else v[k]


def ssim(a, b, win):
    lo, hi = win; a = (np.clip(a, lo, hi) - lo) / (hi - lo); b = (np.clip(b, lo, hi) - lo) / (hi - lo)
    g = lambda x: gaussian_filter(x, 1.5)
    ma, mb = g(a), g(b); va, vb, cab = g(a * a) - ma ** 2, g(b * b) - mb ** 2, g(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(np.mean((2 * ma * mb + c1) * (2 * cab + c2) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))))


def psnr(a, b, win):
    lo, hi = win; a = (np.clip(a, lo, hi) - lo) / (hi - lo); b = (np.clip(b, lo, hi) - lo) / (hi - lo)
    return float(10 * np.log10(1 / max(np.mean((a - b) ** 2), 1e-12)))


def surprise(tag, block, cond):
    """per edited case: fraction of unedited scans whose region error it exceeds (the case-level term of the AUROC)."""
    f = f'voe/scale_{block}_{tag}.json'; R = json.load(open(f))
    if block == 'final':
        null = {r['case']: r['edit_mean'] for r in R if r['cond'] == 'null'}
        E = {r['case']: r['edit_mean'] for r in R if r['cond'] == cond}; N = np.array(list(null.values()))
    else:
        E = {r['case']: r['edit_mean'] for r in R if r['cond'] == cond}; N = np.array([r['null_mean'] for r in R if r['cond'] == cond])
    return {n: float(np.mean(N < e)) for n, e in E.items()}


def pick(cond, block, axis, win):
    """among cases the latent model ranks above >= 90 % of unedited scans, the one whose most-changed slice has the highest SSIM."""
    sj, sh = surprise('sc_l_jepa_resume', block, cond), surprise('sc_l_hu_resume', block, cond)
    med = 0.9
    best = None
    for n in sorted(sj):
        if sj[n] < med or not os.path.exists(f'{PIL}/{n}/{cond}_mask.nii.gz'):
            continue
        if 'rib' in cond:                                                     # ribs: coronal slice with the largest rib cross-section
            m = mask(n, cond); k = int(np.argmax(m.sum((0, 2))))
        else:                                                                 # others: slice with the most changed pixels
            d = np.abs(vol(n, cond) - vol(n, 'null')) > 20
            k = int(np.argmax(d.sum((0, 2)) if axis == 1 else d.sum((1, 2))))
        s = ssim(sl(vol(n, 'null'), axis, k), sl(vol(n, cond), axis, k), win)
        if best is None or s > best[1]:
            best = (n, s, k)
        C.clear()                                                       # keep memory flat while scanning cases
    n, s, k = best
    return n, k, sj[n], sh[n]


PICKS = f'{HERE}/subtle_picks.json'
def pick_cached(cond, block, axis, win):
    P = json.load(open(PICKS)) if os.path.exists(PICKS) else {}
    if cond not in P:
        P[cond] = pick(cond, block, axis, win); json.dump(P, open(PICKS, 'w'), indent=1)
    return P[cond]


def zoom_win(m2):
    yy, xx = np.where(m2); c0, c1 = (yy.min() + yy.max()) // 2, (xx.min() + xx.max()) // 2
    h = max(int(max(np.ptp(yy), np.ptp(xx)) / 2 + 14), 30); return c0, c1, h


def crop(img, w, fill):
    c0, c1, h = w; return np.pad(img, h, constant_values=fill)[c0:c0 + 2 * h, c1:c1 + 2 * h]


plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7})
fig = plt.figure(figsize=(7.16, 5.6))
gs = fig.add_gridspec(len(ROWS), 5, width_ratios=[1, 1, 1, 1, 0.86], wspace=0.025, hspace=0.035,
                      left=0.04, right=0.999, top=0.958, bottom=0.003)
info = []
for r, (cond, block, axis, win, title, why) in enumerate(ROWS):
    n, k, rj, rh = pick_cached(cond, block, axis, win)
    a, b = sl(vol(n, 'null'), axis, k), sl(vol(n, cond), axis, k); m2 = sl(mask(n, cond), axis, k)
    s, p = ssim(a, b, win), psnr(a, b, win); frac = 100 * float(np.mean(np.abs(b - a) > 20))
    dd = np.abs(b - a) > 20; dm = dd & m2; w = zoom_win(dm if dm.sum() > 20 else m2)
    imgs = [a, b, crop(a, w, -1024), crop(b, w, -1024)]
    for c, im in enumerate(imgs):
        ax = fig.add_subplot(gs[r, c]); ax.imshow(im, cmap='gray', vmin=win[0], vmax=win[1], interpolation='bilinear')
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#d8d4e2'); sp.set_linewidth(0.6)
        if c < 2:                                                       # zoom window drawn on the full slices
            c0, c1, h = w; ax.add_patch(plt.Rectangle((c1 - h, c0 - h), 2 * h, 2 * h, fill=False, ec=EDGE, lw=0.8, ls=(0, (3, 2))))
        if r == 0:
            ax.set_title(['before', 'after', 'before (zoom)', 'after (zoom)'][c], fontsize=8.8, color=INK, pad=2)
        if c == 0:
            ax.text(-0.05, 0.5, title.replace(' and ', ' &\n').replace(' removed', '\nremoved').replace(' mirrored', '\nmirrored').replace(' enlarged', '\nenlarged'), transform=ax.transAxes, rotation=90, ha='right', va='center', fontsize=8.2, linespacing=0.95, color=INK, fontweight='bold')
    ax = fig.add_subplot(gs[r, 4]); ax.axis('off')
    F, T = 7.6, ax.transAxes
    ax.text(0.0, 0.92, 'Image change', fontsize=F, color=MUTED, fontweight='bold', va='top', transform=T)
    ax.text(0.0, 0.83, f'SSIM {s:.3f}\nPSNR {p:.1f} dB\n{frac:.1f}% px\nchanged >20 HU', fontsize=F, color=INK, va='top', transform=T, linespacing=1.05)
    ax.text(0.0, 0.46, 'Anatomy', fontsize=F, color=MUTED, fontweight='bold', va='top', transform=T)
    ax.text(0.0, 0.37, why, fontsize=F, color=INK, va='top', transform=T, linespacing=1.05)
    info.append((cond, n, k, round(s, 4), round(p, 1), round(frac, 2), round(rj, 2), round(rh, 2)))
for ext in ('pdf', 'png'):
    fig.savefig(f'{HERE}/subtle_edits.{ext}', dpi=300, facecolor='white')
for x in info:
    print(x)
