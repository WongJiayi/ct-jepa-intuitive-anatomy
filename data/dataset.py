import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import os
"""Point-cloud view of the preprocessed CT-RATE cache (see preprocess_ctrate.py).

Each sample is a set of points inside the body mask:
  xyz   (N, 3) float32  mm relative to the body centroid, divided by COORD_SCALE
  hu    (N,)   float32  HU clipped to [-1000, 1000] and mapped linearly to [-1, 1]
  label (N,)   int64    TotalSegmentator label at the point (nearest voxel), 0 = none

mode='random': N points at continuous positions, uniform over the body, HU by trilinear
interpolation. mode='grid': voxel centers inside the body on a stride-s sub-grid
(stride 1 = 1.5 mm), variable N, for dense probe evaluation.
No orientation normalization and no left/right flips: laterality is part of the labels.
"""
import json

import numpy as np
import torch
from torch.utils.data import Dataset

CACHE = os.path.join(P.CACHE, 'ctrate_1p5mm')
COORD_SCALE = 300.0   # mm
HU_MIN, HU_MAX = -1000.0, 1000.0


def load_manifest(root=CACHE):
    with open(f'{root}/manifest.jsonl') as f:
        rows = [json.loads(l) for l in f]
    return {r['name']: r for r in rows if 'error' not in r}


def norm_hu(hu):
    return (np.clip(hu, HU_MIN, HU_MAX) - HU_MIN) / (HU_MAX - HU_MIN) * 2 - 1


def trilinear(vol, p):
    """vol (X,Y,Z), p (N,3) continuous voxel coords -> (N,) float32."""
    hi = np.array(vol.shape) - 1
    p = np.clip(p, 0, hi)
    i0 = np.minimum(np.floor(p).astype(np.int64), np.maximum(hi - 1, 0))
    i1 = np.minimum(i0 + 1, hi)
    w = (p - i0).astype(np.float32)
    out = np.zeros(len(p), np.float32)
    for dx in (0, 1):
        x = i1[:, 0] if dx else i0[:, 0]; wx = w[:, 0] if dx else 1 - w[:, 0]
        for dy in (0, 1):
            y = i1[:, 1] if dy else i0[:, 1]; wy = w[:, 1] if dy else 1 - w[:, 1]
            for dz in (0, 1):
                z = i1[:, 2] if dz else i0[:, 2]; wz = w[:, 2] if dz else 1 - w[:, 2]
                out += vol[x, y, z] * (wx * wy * wz)
    return out


class CTPointDataset(Dataset):
    def __init__(self, split='train', names=None, n_points=16384, mode='random', stride=1,
                 with_labels=False, root=CACHE):
        man = load_manifest(root)
        if names is None:
            names = sorted(n for n, r in man.items() if r['split'] == split)
        self.rows = [man[n] for n in names]
        self.root, self.n_points, self.mode, self.stride = root, n_points, mode, stride
        self.with_labels = with_labels

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        d = f"{self.root}/{r['split']}/{r['name']}"
        ct = np.load(f'{d}/ct.npy')
        body = np.load(f'{d}/body.npy')
        sp = np.asarray(r['spacing'], np.float32)
        idx = np.flatnonzero(body)
        # centroid from per-axis marginals: avoids unraveling millions of body voxels
        n = len(idx)
        centroid = np.array([(body.sum(axis=tuple(j for j in range(3) if j != a)) * np.arange(body.shape[a])).sum() / n
                             for a in range(3)], np.float32)

        if self.mode == 'random':
            pick = idx[np.random.randint(0, n, self.n_points)]
            p = np.stack(np.unravel_index(pick, body.shape), 1) + np.random.uniform(-0.5, 0.5, (self.n_points, 3))
            hu = trilinear(ct, p)
        else:
            s = self.stride
            vox = np.stack(np.unravel_index(idx, body.shape), 1)
            keep = np.all(vox % s == 0, 1) if s > 1 else slice(None)
            p = vox[keep].astype(np.float64)
            hu = ct.reshape(-1)[idx[keep]].astype(np.float32)

        out = {'xyz': torch.from_numpy(((p - centroid) * sp / COORD_SCALE).astype(np.float32)),
               'hu': torch.from_numpy(norm_hu(hu).astype(np.float32)),
               'name': r['name']}
        if self.with_labels:
            seg = np.load(f'{d}/seg.npy', mmap_mode='r')
            q = np.clip(np.rint(p).astype(np.int64), 0, np.array(seg.shape) - 1)
            out['label'] = torch.from_numpy(np.asarray(seg[q[:, 0], q[:, 1], q[:, 2]], np.int64))
        return out


def body_centroid(body):
    n = body.sum()
    return np.array([(body.sum(axis=tuple(j for j in range(3) if j != a)) * np.arange(body.shape[a])).sum() / n
                     for a in range(3)], np.float32)


class CTCropDataset(Dataset):
    """Dense crops for the voxel-token model (v1): every voxel of the 1.5 mm cache is used.

    Returns a crop^3 cube centered on a random body voxel; voxels outside the body mask
    (air, table, padding) are set to -1024 HU so nothing outside the patient is visible.
      vol (1,C,C,C) float16 normalized HU, body (C,C,C) uint8,
      origin (3,) voxel index of the crop corner in the full volume, centroid (3,) body
      centroid in voxels, spacing (3,) mm. Physical coordinates are built on the GPU.
    """
    def __init__(self, split='train', names=None, crop=128, with_seg=False, root=CACHE):
        man = load_manifest(root)
        if names is None:
            names = sorted(n for n, r in man.items() if r['split'] == split)
        self.rows = [man[n] for n in names]
        self.root, self.crop, self.with_seg = root, crop, with_seg

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        d = f"{self.root}/{r['split']}/{r['name']}"
        ct = np.load(f'{d}/ct.npy', mmap_mode='r')
        if os.path.exists(f'{d}/centers.npz'):
            # precomputed (data/precompute_centers.py): random body voxels + body centroid, so only the crop is read
            cz = np.load(f'{d}/centers.npz')
            body = np.load(f'{d}/body.npy', mmap_mode='r')
            center = cz['centers'][np.random.randint(len(cz['centers']))].astype(np.int64)
            centroid = cz['centroid'].astype(np.float32)
        else:
            body = np.load(f'{d}/body.npy')
            idx = np.flatnonzero(body)
            center = np.array(np.unravel_index(idx[np.random.randint(len(idx))], body.shape))
            centroid = body_centroid(body)
        C = self.crop
        lo = center - C // 2
        src = [slice(max(l, 0), min(l + C, s)) for l, s in zip(lo, body.shape)]
        dst = [slice(a.start - l, a.stop - l) for a, l in zip(src, lo)]
        vol = np.full((C, C, C), -1024, np.int16)
        bc = np.zeros((C, C, C), np.uint8)
        vol[tuple(dst)] = ct[tuple(src)]
        bc[tuple(dst)] = body[tuple(src)]
        vol[bc == 0] = -1024
        out = {'vol': torch.from_numpy(norm_hu(vol.astype(np.float32)).astype(np.float16))[None],
               'body': torch.from_numpy(bc),
               'origin': torch.tensor(lo, dtype=torch.float32),
               'centroid': torch.from_numpy(np.asarray(centroid, np.float32)),
               'spacing': torch.tensor(r['spacing'], dtype=torch.float32)}
        if self.with_seg:
            sc = np.zeros((C, C, C), np.uint8)
            sc[tuple(dst)] = np.load(f'{d}/seg.npy', mmap_mode='r')[tuple(src)]
            out['seg'] = torch.from_numpy(sc)
        return out
