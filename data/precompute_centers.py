"""Per cached volume, store 4096 uniformly drawn body voxels and the exact body centroid (centers.npz), so the
training loader reads only the crop instead of the whole body mask for every sample (the full 20k cache does not
fit in the page cache, and the full-mask read made training IO-bound).
  python data/precompute_centers.py <cache root> [workers]
"""
import os, sys, zlib
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import body_centroid

N = 4096


def one(d):
    out = f'{d}/centers.npz'
    if os.path.exists(out):
        return 0
    body = np.load(f'{d}/body.npy')
    idx = np.flatnonzero(body)
    pick = idx[np.random.default_rng(zlib.crc32(d.encode())).integers(0, len(idx), N)]
    centers = np.stack(np.unravel_index(pick, body.shape), 1).astype(np.int16)
    np.savez(out + '.tmp.npz', centers=centers, centroid=body_centroid(body))
    os.replace(out + '.tmp.npz', out)
    return 1


if __name__ == '__main__':
    root = sys.argv[1]; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    ds = [f'{root}/{s}/{n}' for s in ('train', 'valid') if os.path.isdir(f'{root}/{s}') for n in sorted(os.listdir(f'{root}/{s}'))]
    print(len(ds), 'volumes', flush=True)
    with Pool(nw) as p:
        done = 0
        for k, r in enumerate(p.imap_unordered(one, ds, chunksize=16)):
            done += r
            if (k + 1) % 2000 == 0:
                print(f'{k + 1}/{len(ds)}', flush=True)
    print('done', done, 'new', flush=True)
