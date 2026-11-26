"""More structural VoE edits (variant B: edit the already-refined null CT, feathered, no re-generation).

  swap_trachea_esoph : above the carina, trachea and oesophagus exchange positions slice by slice
                       (ordering violation; vacated tissue filled with the local mediastinal fat level)
  spleen_in_liver    : a sphere deep inside the liver replaced by a same-size sphere of spleen tissue
                       (organ-identity violation; the two differ by only ~10 HU)
  heart_scale_1.1/1.2/1.3/1.5 : heart enlarged (linear factor) about its centroid; 1.1-1.3 ~ clinical
                       cardiomegaly range (CTR ~0.5-0.6), 1.5 at the edge of anything real (dose-response)
  stomach_in_liver   : a sphere deep inside the liver replaced by stomach contents (lesion-like)
All in the mp4 world of the refined null (u8), then written to nii like the other conditions.
  python voe/make_edits_b.py [n_cases]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import json, os, sys
from multiprocessing import Pool
import numpy as np, nibabel as nib
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

PIL = os.path.join(P.CACHE, 'voe_pilot2')
LIVER, SPLEEN, STOMACH, HEART, TRACHEA, ESOPH = 5, 1, 6, 51, 16, 15
R = 9                                                    # sphere radius in voxels (~1.4 mm) -> ~25 mm diameter


def feather(mask, sigma=1.5):
    return np.clip(ndimage.gaussian_filter(mask.astype(np.float32), sigma), 0, 1)


def blend(base, new, mask):
    w = feather(mask)
    return np.clip(np.rint(base * (1 - w) + new * w), 0, 255).astype(np.uint8)


def deep_center(organ, r):
    """voxel deepest inside the organ, if the organ is at least r voxels thick there."""
    if organ.sum() < 1000:
        return None
    dt = ndimage.distance_transform_edt(organ)
    if dt.max() < r + 2:
        return None
    return np.array(np.unravel_index(dt.argmax(), dt.shape))


def sphere(center, r):
    zz, yy, xx = np.ogrid[:256, :256, :256]
    return ((zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2) <= r * r


def transplant(vol, segm, dst_label, src_label):
    cd, cs = deep_center(segm == dst_label, R), deep_center(segm == src_label, R)
    if cd is None or cs is None:
        return None, None
    shifted = np.roll(vol, tuple(cd - cs), axis=(0, 1, 2))           # source sphere moved onto the target centre
    m = sphere(cd, R)
    return blend(vol, shifted, m), m


def swap_trachea_esoph(vol, segm, sham=False):
    """sham=True: identical fill / feather / paste pipeline, but both organs pasted back in place (shift 0)."""
    out, edited = vol.astype(np.float32).copy(), np.zeros(vol.shape, bool)
    n = 0
    for d in range(256):
        t, e = segm[d] == TRACHEA, segm[d] == ESOPH
        if t.sum() < 20 or e.sum() < 20 or ndimage.label(t)[1] != 1:     # both present, trachea not yet split
            continue
        ct, ce = np.array(ndimage.center_of_mass(t)), np.array(ndimage.center_of_mass(e))
        sh = np.zeros(2, int) if sham else np.rint(ce - ct).astype(int)
        td, ed = ndimage.binary_dilation(t, iterations=2), ndimage.binary_dilation(e, iterations=2)
        union = td | ed
        shell = ndimage.binary_dilation(union, iterations=6) & ~ndimage.binary_dilation(union, iterations=3) & (vol[d] > 60)
        if shell.sum() < 20:
            continue
        sl = np.full(vol[d].shape, np.median(vol[d][shell]), np.float32)     # mediastinal fat level
        sl = vol[d] * (1 - feather(union[None])[0]) + sl * feather(union[None])[0]
        tv = np.roll(vol[d], tuple(sh), axis=(0, 1)); tm = np.roll(td, tuple(sh), axis=(0, 1))     # trachea -> oesophagus place
        ev = np.roll(vol[d], tuple(-sh), axis=(0, 1)); em = np.roll(ed, tuple(-sh), axis=(0, 1))   # oesophagus -> trachea place
        for v_, m_ in ((tv, tm), (ev, em)):
            w = feather(m_[None])[0]; sl = sl * (1 - w) + v_ * w
        out[d] = sl; edited[d] = union | tm | em; n += 1
    if n < 10:
        return None, None
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), edited


def scale_heart(vol, segm, s):
    h = segm == HEART
    if h.sum() < 5000:
        return None, None
    c = np.array(ndimage.center_of_mass(h))
    inv = np.eye(3) / s; off = c - inv @ c                           # output x samples input inv@x + off
    big = ndimage.affine_transform(vol.astype(np.float32), inv, offset=off, order=1, mode='nearest')
    hm = ndimage.affine_transform(h.astype(np.float32), inv, offset=off, order=0) > 0.5
    m = ndimage.binary_dilation(hm, iterations=1)
    return blend(vol, big, m), m | h


EDITS = {'swap_trachea_esoph': lambda v, s: swap_trachea_esoph(v, s),
         'spleen_in_liver': lambda v, s: transplant(v, s, LIVER, SPLEEN),
         'heart_scale_1.1': lambda v, s: scale_heart(v, s, 1.1),
         'heart_scale_1.2': lambda v, s: scale_heart(v, s, 1.2),
         'heart_scale_1.3': lambda v, s: scale_heart(v, s, 1.3),
         'heart_scale_1.5': lambda v, s: scale_heart(v, s, 1.5),
         'stomach_in_liver': lambda v, s: transplant(v, s, LIVER, STOMACH)}


def one(n):
    d = f'{PIL}/{n}'
    if not os.path.exists(f'{d}/null_u8.npy'):
        return f'{n}: no null yet'
    ctp, segp = paths(n); img = nib.load(ctp); s0 = depth_crop(img.shape[2])
    segm = nii_to_mp4(np.asarray(nib.load(segp).dataobj, dtype=np.uint8), 'nearest')[0].astype(np.uint8)
    nul = np.load(f'{d}/null_u8.npy'); msg = []
    for name, fn in EDITS.items():
        if os.path.exists(f'{d}/{name}_mask.nii.gz'):
            continue
        v, m = fn(nul, segm)
        if v is None:
            msg.append(f'{name}: n/a'); continue
        np.save(f'{d}/{name}_u8.npy', v); np.save(f'{d}/{name}_editmask.npy', m)
        arr, aff = mp4_to_nii(u8_to_hu(v), img.affine, img.shape, s0)
        nib.save(nib.Nifti1Image(arr.astype(np.int16), aff), f'{d}/{name}.nii.gz')
        marr, _ = mp4_to_nii(m.astype(np.float32), img.affine, img.shape, s0)
        nib.save(nib.Nifti1Image((marr > 0.5).astype(np.uint8), aff), f'{d}/{name}_mask.nii.gz')
        msg.append(f'{name}: {int(m.sum())} vox')
    return f'{n}: ' + ', '.join(msg)


if __name__ == '__main__':
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    names = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heldout_negatives.json')))[:k]
    with Pool(6) as p:
        for line in p.imap_unordered(one, names):
            print(line, flush=True)
