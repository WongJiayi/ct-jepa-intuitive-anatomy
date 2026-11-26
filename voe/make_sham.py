"""Sham edits: the same variant-B pipeline as the structural edits (fill, shift, resample, feathered blend),
but the result is anatomically plausible. If surprise(real edit) > surprise(sham) the effect is anatomy, not edit traces.

  sham_liver              : liver sphere replaced by liver tissue from another deep liver point
                            (pairs with spleen_in_liver / stomach_in_liver; same sphere, same centre)
  sham_heart_resample     : heart resampled with a half-voxel shift, no scaling, same blend
                            (pairs with heart_scale_*; controls interpolation + blend at the heart border)
  sham_swap_trachea_esoph : fat fill of the trachea/oesophagus region, both pasted back in place (shift 0)
  sham_rib_<rib>          : a rib-shaped band of intercostal soft tissue (the rib mask shifted cranio-caudally
                            off the bone) filled from its cranio-caudal neighbours exactly like remove_<rib>
Each sham is made only in cases where its real counterpart exists. Writes <name>.nii.gz and <name>_mask.nii.gz.
  python voe/make_sham.py
"""
import os, sys
from multiprocessing import Pool
import numpy as np, nibabel as nib
from scipy import ndimage
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from make_edits_b import PIL, LIVER, HEART, R, blend, sphere, deep_center, swap_trachea_esoph
from make_rib_removal import RIBS, BONE


def sham_liver(vol, segm):
    liv = segm == LIVER
    cd = deep_center(liv, R)
    if cd is None:
        return None, None
    dt = ndimage.distance_transform_edt(liv)
    cand = np.argwhere(dt >= R + 2)
    far = cand[np.linalg.norm(cand - cd, axis=1) >= 2 * R + 2]          # source sphere does not overlap the target
    if len(far) == 0:
        return None, None
    cs = far[np.argmax(dt[tuple(far.T)])]                              # deepest such point
    m = sphere(cd, R)
    return blend(vol, np.roll(vol, tuple(cd - cs), axis=(0, 1, 2)), m), m


def sham_heart_resample(vol, segm):
    h = segm == HEART
    if h.sum() < 5000:
        return None, None
    moved = ndimage.affine_transform(vol.astype(np.float32), np.eye(3), offset=(0.5, 0.5, 0.5), order=1, mode='nearest')
    m = ndimage.binary_dilation(h, iterations=1)
    return blend(vol, moved, m), m


def fill_from_neighbours(vol, m, bone):
    """same fill as make_rib_removal.patch_fill, for an arbitrary mask."""
    out = vol.copy(); todo = m.copy()
    for dz in [s * k for k in range(3, 25) for s in (1, -1)]:
        if not todo.any():
            break
        p = np.argwhere(todo); q = p.copy(); q[:, 0] = np.clip(q[:, 0] + dz, 0, 255)
        ok = ~bone[q[:, 0], q[:, 1], q[:, 2]]
        out[tuple(p[ok].T)] = vol[tuple(q[ok].T)]; todo[tuple(p[ok].T)] = False
    return out


def sham_rib(vol, segm, lab):
    rib = ndimage.binary_dilation(segm == lab, iterations=1)
    bone = ndimage.binary_dilation(np.isin(segm, list(BONE)), iterations=1)
    best = None
    for dz in [s * k for k in range(4, 13) for s in (1, -1)]:          # intercostal band next to the rib
        band = np.roll(rib, dz, axis=0) & ~bone & (vol > 60)             # soft tissue only (no lung, no bone)
        if best is None or band.sum() > best.sum():
            best = band
    if best is None or best.sum() < 0.5 * rib.sum():
        return None, None
    return fill_from_neighbours(vol, best, bone | best), best


def shams():
    out = {'sham_liver': (('spleen_in_liver', 'stomach_in_liver'), sham_liver),
           'sham_heart_resample': (('heart_scale_1.1',), sham_heart_resample),
           'sham_swap_trachea_esoph': (('swap_trachea_esoph',), lambda v, s: swap_trachea_esoph(v, s, sham=True))}
    for name, lab in RIBS.items():
        out[f'sham_{name}'] = ((f'remove_{name}',), lambda v, s, lab=lab: sham_rib(v, s, lab))
    return out


def one(n):
    d = f'{PIL}/{n}'
    ctp, segp = paths(n); img = nib.load(ctp); s0 = depth_crop(img.shape[2])
    segm = nii_to_mp4(np.asarray(nib.load(segp).dataobj, dtype=np.uint8), 'nearest')[0].astype(np.uint8)
    nul = np.load(f'{d}/null_u8.npy'); msg = []
    for name, (real, fn) in shams().items():
        if os.path.exists(f'{d}/{name}_mask.nii.gz') or not any(os.path.exists(f'{d}/{r}_mask.nii.gz') for r in real):
            continue
        v, m = fn(nul, segm)
        if v is None:
            msg.append(f'{name}: n/a'); continue
        arr, aff = mp4_to_nii(u8_to_hu(v), img.affine, img.shape, s0)
        nib.save(nib.Nifti1Image(arr.astype(np.int16), aff), f'{d}/{name}.nii.gz')
        marr, _ = mp4_to_nii(m.astype(np.float32), img.affine, img.shape, s0)
        nib.save(nib.Nifti1Image((marr > 0.5).astype(np.uint8), aff), f'{d}/{name}_mask.nii.gz')
        msg.append(f'{name}: {int(m.sum())} vox, mean |d| {np.abs(v.astype(int) - nul).mean() * 1e3:.2f}e-3')
    return f'{n}: ' + ', '.join(msg)


if __name__ == '__main__':
    cases = sorted(c for c in os.listdir(PIL) if os.path.exists(f'{PIL}/{c}/null_u8.npy'))
    if len(sys.argv) > 1:
        cases = cases[:int(sys.argv[1])]
    with Pool(8) as p:
        for line in p.imap_unordered(one, cases):
            print(line, flush=True)
