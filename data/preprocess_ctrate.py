"""One-off CT-RATE v2 preprocessing into an uncompressed 1.5 mm cache.

Per selected scan it writes <out>/<split>/<name>/{ct.npy,seg.npy,body.npy}:
  ct   int16  HU, RAS orientation, resampled to ~1.5 mm isotropic, cropped to body bbox
  seg  uint8  TotalSegmentator `total` labels (nearest), same grid
  body uint8  body mask (HU > -500, largest CC, per-slice hole fill), same grid
and a manifest.jsonl row with shape, spacing and the RAS affine of the cropped grid.
Reading gz NIfTI is dominated by single-threaded gunzip (1-3 s/volume), so training
should only ever touch this cache (np.load(..., mmap_mode='r')).
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import argparse, glob, json, os, random, time, traceback
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

ROOT = P.CTRATE_ROOT
TARGET = 1.5      # mm
BODY_HU = -500
MARGIN = 3        # voxels kept around the body bbox


def load_no_chest():
    names = set()
    for f in ('no_chest_train.txt', 'no_chest_valid.txt'):
        with open(f'{ROOT}/metadata/{f}') as fh:
            names.update(os.path.basename(l.strip()) for l in fh if l.strip())
    return names


def select(split, n, seed):
    """One scan / one reconstruction per patient, so patient splits stay clean."""
    no_chest = load_no_chest()
    patients = sorted(glob.glob(f'{ROOT}/{split}_fixed/{split}_*'))
    random.Random(seed).shuffle(patients)
    jobs = []
    for p in patients:
        for f in sorted(glob.glob(f'{p}/*/*.nii.gz')):
            name = os.path.basename(f)
            seg = f.replace(f'{ROOT}/', f'{ROOT}/ts_seg/ts_total/')
            if name not in no_chest and os.path.exists(seg):
                jobs.append((split, f, seg))
                break
        if len(jobs) == n:
            break
    return jobs


def center_index(n_src, n_dst):
    return np.minimum(((np.arange(n_dst) + 0.5) * n_src / n_dst).astype(np.int64), n_src - 1)


def body_mask(ct):
    m = ct > BODY_HU
    lab, k = ndimage.label(m)
    if k == 0:
        return m
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    m = lab == sizes.argmax()
    for z in range(m.shape[2]):   # per-slice fill so lungs/trachea count as body
        m[:, :, z] = ndimage.binary_fill_holes(m[:, :, z])
    return m


def process(job, out):
    split, f, seg_f = job
    name = os.path.basename(f)[:-len('.nii.gz')]
    d = f'{out}/{split}/{name}'
    if os.path.exists(f'{d}/body.npy'):
        return None
    t0 = time.time()
    img = nib.as_closest_canonical(nib.load(f))
    seg = nib.as_closest_canonical(nib.load(seg_f))
    sp = np.array(img.header.get_zooms()[:3], dtype=np.float64)
    if not np.all(np.isfinite(sp)) or img.shape != seg.shape:
        return {'name': name, 'error': f'bad spacing {sp} or shape {img.shape} vs {seg.shape}'}
    ct = np.ascontiguousarray(np.asarray(img.dataobj, dtype=np.int16))
    lab = np.asarray(seg.dataobj, dtype=np.uint8)
    src = np.array(ct.shape)
    dst = np.maximum(np.round(src * sp / TARGET).astype(np.int64), 1)

    # integer average pooling first (anti-aliasing for 0.4-0.7 mm in-plane), then trilinear
    x = torch.from_numpy(ct).float()[None, None]
    k = [max(1, int(TARGET // s)) for s in sp]
    if max(k) > 1:
        x = F.avg_pool3d(x, kernel_size=k, stride=k)
    x = F.interpolate(x, size=tuple(dst.tolist()), mode='trilinear', align_corners=False)
    ct = x[0, 0].round().clamp(-1024, 3071).numpy().astype(np.int16)
    ix, iy, iz = (center_index(s, t) for s, t in zip(src, dst))
    lab = lab[np.ix_(ix, iy, iz)]

    body = body_mask(ct)
    nz = np.argwhere(body)
    lo = np.maximum(nz.min(0) - MARGIN, 0)
    hi = np.minimum(nz.max(0) + 1 + MARGIN, dst)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    ct, lab, body = ct[sl], lab[sl], body[sl].astype(np.uint8)

    # affine of the cropped output grid (voxel centers, RAS mm)
    out_sp = sp * src / dst
    aff = img.affine.copy()
    aff[:3, :3] = aff[:3, :3] / sp * out_sp
    aff[:3, 3] = img.affine[:3, :3] @ (0.5 * src / dst - 0.5) + img.affine[:3, 3] + aff[:3, :3] @ lo

    os.makedirs(d, exist_ok=True)
    np.save(f'{d}/ct.npy', ct)
    np.save(f'{d}/seg.npy', lab)
    np.save(f'{d}/body.npy', body)   # written last: marks the entry complete
    return {'name': name, 'split': split, 'src': f, 'shape': list(ct.shape),
            'spacing': out_sp.tolist(), 'src_spacing': sp.tolist(), 'affine': aff.tolist(),
            'body_frac': float(body.mean()), 'n_labels': int(len(np.unique(lab)) - 1),
            'sec': round(time.time() - t0, 2)}


def _run(args):
    job, out = args
    torch.set_num_threads(2)
    try:
        return process(job, out)
    except Exception:
        return {'name': os.path.basename(job[1]), 'error': traceback.format_exc(limit=2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(P.CACHE, 'ctrate_1p5mm'))
    ap.add_argument('--n_train', type=int, default=2000)
    ap.add_argument('--n_valid', type=int, default=300)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    jobs = select('train', a.n_train, a.seed) + select('valid', a.n_valid, a.seed)
    os.makedirs(a.out, exist_ok=True)
    print(f'{len(jobs)} volumes -> {a.out}', flush=True)
    t0, done = time.time(), 0
    with Pool(a.workers) as pool, open(f'{a.out}/manifest.jsonl', 'a') as man:
        for r in pool.imap_unordered(_run, [(j, a.out) for j in jobs]):
            done += 1
            if r is None:
                continue
            man.write(json.dumps(r) + '\n'); man.flush()
            if 'error' in r:
                print('ERROR', r['name'], r['error'], flush=True)
            if done % 50 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f'{done}/{len(jobs)}  {el/60:.1f} min  {done/el:.2f} vol/s', flush=True)


if __name__ == '__main__':
    main()
