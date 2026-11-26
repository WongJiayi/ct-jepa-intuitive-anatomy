"""Rib removal (variant B): on the already-refined null CT, every voxel of one rib (dilated by 1)
is replaced by the voxel at the nearest cranio-caudal shift that is not bone, i.e. the adjacent
intercostal tissue. No re-generation: a second refinement pass puts the rib back.

Writes, per case dir of voe_pilot2: remove_<rib>.nii.gz and remove_<rib>_mask.nii.gz.
  python voe/make_rib_removal.py [n_cases]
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
RIBS = {'rib_R6': 109, 'rib_L4': 95, 'rib_R9': 112}              # TotalSegmentator: rib_right_6, rib_left_4, rib_right_9
BONE = set(range(25, 51)) | set(range(69, 79)) | set(range(91, 118))


def patch_fill(vol, segm, label):
    m = ndimage.binary_dilation(segm == label, iterations=1)
    bone = np.isin(segm, list(BONE)) | ndimage.binary_dilation(segm == label, iterations=2)
    out = vol.copy(); todo = m.copy()
    for dz in [s * k for k in range(3, 25) for s in (1, -1)]:
        if not todo.any():
            break
        p = np.argwhere(todo); q = p.copy(); q[:, 0] = np.clip(q[:, 0] + dz, 0, 255)
        ok = ~bone[q[:, 0], q[:, 1], q[:, 2]]
        out[tuple(p[ok].T)] = vol[tuple(q[ok].T)]; todo[tuple(p[ok].T)] = False
    return out, m, float(todo.sum() / max(m.sum(), 1))


def one(n):
    d = f'{PIL}/{n}'
    if not os.path.exists(f'{d}/null_u8.npy'):
        return f'{n}: no null yet'
    ctp, segp = paths(n); img = nib.load(ctp); s = depth_crop(img.shape[2])
    segm = nii_to_mp4(np.asarray(nib.load(segp).dataobj, dtype=np.uint8), 'nearest')[0].astype(np.uint8)
    nul = np.load(f'{d}/null_u8.npy'); msg = []
    for name, lab in RIBS.items():
        if os.path.exists(f'{d}/remove_{name}_mask.nii.gz'):
            continue
        if (segm == lab).sum() < 500:
            msg.append(f'{name} absent'); continue
        v, m, unfilled = patch_fill(nul, segm, lab)
        rib = segm == lab
        bone_before, bone_after = (u8_to_hu(nul[rib]) > 150).mean(), (u8_to_hu(v[rib]) > 150).mean()
        arr, aff = mp4_to_nii(u8_to_hu(v), img.affine, img.shape, s)
        nib.save(nib.Nifti1Image(arr.astype(np.int16), aff), f'{d}/remove_{name}.nii.gz')
        marr, _ = mp4_to_nii(m.astype(np.float32), img.affine, img.shape, s)
        nib.save(nib.Nifti1Image((marr > 0.5).astype(np.uint8), aff), f'{d}/remove_{name}_mask.nii.gz')
        json.dump({'bone_before': float(bone_before), 'bone_after': float(bone_after), 'unfilled': unfilled},
                  open(f'{d}/remove_{name}_qc.json', 'w'))
        msg.append(f'{name} bone {bone_before:.2f}->{bone_after:.2f}')
    return f'{n}: ' + ', '.join(msg)


if __name__ == '__main__':
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    names = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'heldout_negatives.json')))[:k]
    with Pool(12) as p:
        for line in p.imap_unordered(one, names):
            print(line, flush=True)
