"""Experiment 2: patch-level prediction-residual maps for lesion localization.

Each 128^3 crop (16^3 patches of 8^3 voxels) is split into K=8 non-overlapping 8^3-patch
blocks (64 mm, about the size of a training mask block); block g is masked in pass g, so
every patch is masked exactly once, and the 8 passes run as one batch.
  JEPA residual: 1 - cos(predictor output, LN'd target-encoder grid of the full crop,
                 trilinearly sampled) at --q_per_patch continuous points of each masked patch, averaged
                 (the training target is interpolated too; the raw token at its centre is not).
  HU residual:   predictor regresses normalized HU at --q_per_patch random voxels of each
                 masked patch; MSE averaged over the patch.
Whole volume via sliding crops (stride 64); each patch takes its value from the crop whose
centre is closest. Also writes, once per scan, a model-independent patch table (mean HU,
body fraction, majority TotalSegmentator label, per-finding voxel fraction) used by
e2_eval.py for labels, organ calibration and the intensity baseline.

  python e2_residual.py --ckpt runs/v1_rawpre_sr_l03/ckpt_last.pt --tag jepa_l03 --set rexg
  python e2_residual.py --ckpt runs/v1_hu_recon/ckpt_last.pt --tag hu --set neg_valid
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 0)))
import paths as P
import argparse, csv, json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from dataset import CACHE, body_centroid, norm_hu
from model import gather
from model_v1 import sample_grid, to_coords
from probe_v1 import tile_starts
from probe_v2 import load_model

REXG = os.path.join(P.CACHE, 'ctrate_1p5mm_rexg')
LABELS = os.path.join(P.CTRATE_ROOT, 'multi_abnormality_labels/valid_predicted_labels.csv')
OUT = os.environ.get('E2_OUT', os.path.join(P.CACHE, 'e2'))


def scan_list(which):
    """(name, dir) pairs: ReXGroundingCT eval scans, or all-negative cached valid scans."""
    if which == 'rexg':
        rows = [json.loads(l) for l in open(f'{REXG}/manifest.jsonl')]
        return [(r['name'], f"{REXG}/eval/{r['name']}", r['spacing']) for r in rows if 'error' not in r]
    lab = list(csv.reader(open(LABELS)))[1:]
    neg = {r[0][:-len('.nii.gz')] for r in lab if all(v in ('0', '0.0') for v in r[1:])}
    rows = [json.loads(l) for l in open(f'{CACHE}/manifest.jsonl')]
    return [(r['name'], f"{CACHE}/valid/{r['name']}", r['spacing']) for r in rows
            if r.get('split') == 'valid' and r['name'] in neg]


def pad_to(a, shape, value):
    return np.pad(a, [(0, s - n) for s, n in zip(shape, a.shape)], constant_values=value)


def patch_table(d, P=8):
    ct, body, seg = np.load(f'{d}/ct.npy'), np.load(f'{d}/body.npy'), np.load(f'{d}/seg.npy')
    fnd = np.load(f'{d}/findings.npy') if os.path.exists(f'{d}/findings.npy') else None
    shape = [max(128, -(-s // P) * P) for s in ct.shape]
    ct, body, seg = pad_to(ct, shape, -1024), pad_to(body, shape, 0), pad_to(seg, shape, 0)
    g = [s // P for s in shape]
    blk = lambda a: a.reshape(g[0], P, g[1], P, g[2], P).transpose(0, 2, 4, 1, 3, 5).reshape(*g, -1)
    b = blk(body).astype(np.float32)
    bf = b.mean(-1)
    hu = (blk(ct).astype(np.float32) * b).sum(-1) / np.maximum(b.sum(-1), 1)
    sb = blk(np.where(body > 0, seg, 0))
    # majority TS label among body voxels (0 = body but no labelled structure)
    labels = np.unique(sb)
    counts = np.stack([(sb == l).sum(-1) for l in labels], -1)
    counts[..., labels == 0] = counts[..., labels == 0] - (P ** 3 - b.sum(-1).astype(np.int64))[..., None]
    organ = labels[counts.argmax(-1)].astype(np.uint8)
    out = {'shape': np.array(shape), 'body_frac': bf, 'mean_hu': hu, 'organ': organ}
    if fnd is not None:
        fnd = pad_to(fnd, shape, 0)
        nf = int(fnd.max()).bit_length()
        out['finding_frac'] = np.stack([blk((fnd >> i) & 1).mean(-1) for i in range(nf)], 0) if nf else np.zeros((0, *g))
    return out, ct, body


@torch.no_grad()
def residual_map(model, enc, ct, body, sp, q_per_patch, rng):
    dev, C, P, G = 'cuda', model.crop, model.patch, model.g
    vol = torch.from_numpy(norm_hu(np.where(body > 0, ct, -1024).astype(np.float32))).to(dev)
    centroid = torch.from_numpy(body_centroid(body)).to(dev)[None]
    spacing = torch.tensor(sp, dtype=torch.float32, device=dev)[None]
    starts = [tile_starts(s, C) for s in ct.shape]
    gshape = [s // P for s in ct.shape]
    res = np.full(gshape, np.nan, np.float32)
    # patch -> nearest tile centre, per axis
    tile_of = [np.abs((np.arange(n) * P + P / 2)[:, None] - (np.array(st) + C / 2)[None]).argmin(1)
               for n, st in zip(gshape, starts)]
    # K=8 blocks of (G/2)^3 patches inside a crop; block id of every token (C-order x,y,z)
    ijk = model.ijk.long()
    half = G // 2
    block = (ijk[:, 0] // half) * 4 + (ijk[:, 1] // half) * 2 + (ijk[:, 2] // half)      # (T,)
    order = torch.argsort(block, stable=True)
    m_idx = order.view(8, -1)                                                               # (8, T/8)
    v_idx = torch.stack([order[block[order] != k] for k in range(8)])                        # (8, 7T/8)
    for ti, sx in enumerate(starts[0]):
        for tj, sy in enumerate(starts[1]):
            for tk, sz in enumerate(starts[2]):
                own = np.ix_(tile_of[0] == ti, tile_of[1] == tj, tile_of[2] == tk)
                if res[own].size == 0:
                    continue
                origin = torch.tensor([[sx, sy, sz]], dtype=torch.float32, device=dev)
                crop = vol[sx:sx + C, sy:sy + C, sz:sz + C][None, None]
                centers = to_coords(model.token_vox(origin), centroid, spacing)                # (1,T,3)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    tok = enc.tokens(crop)                                                      # (1,T,D)
                    tokB, cenB = tok.expand(8, -1, -1), centers.expand(8, -1, -1)
                    ctx = enc(gather(tokB, v_idx), gather(cenB, v_idx))
                    cell = gather(ijk[None].expand(8, -1, -1).float(), m_idx)                 # (8,T/8,3)
                    if model.target == 'latent':
                        # as in training: continuous query points inside the masked patch, target =
                        # trilinear interpolation of the LN'd target grid (predicting the raw token at its
                        # centre is not what the predictor was trained for and gives ~2x the error)
                        tgrid = F.layer_norm(enc(tok, centers).float(), (model.dim,)).transpose(1, 2) \
                            .reshape(1, model.dim, G, G, G)
                        qv = (cell[:, :, None] * P + torch.rand(8, cell.shape[1], q_per_patch, 3, device=dev) * P - 0.5).reshape(8, -1, 3)
                        q = to_coords(origin[:, None] + qv, centroid.expand(8, -1), spacing.expand(8, -1))
                        pred = model.pred(ctx, gather(cenB, v_idx), q).float()
                        tgt = sample_grid(tgrid.expand(8, -1, -1, -1, -1), (qv + 0.5) / P - 0.5)
                        r = (1 - F.cosine_similarity(pred, tgt, dim=-1)).view(8, -1, q_per_patch).mean(-1)
                    else:
                        off = torch.randint(0, P, (8, cell.shape[1], q_per_patch, 3), device=dev)
                        qv = (cell[:, :, None] * P + off).reshape(8, -1, 3)                     # voxel in crop
                        q = to_coords(origin[:, None] + qv, centroid.expand(8, -1), spacing.expand(8, -1))
                        pred = model.pred(ctx, gather(cenB, v_idx), q).float()[..., 0]
                        qi = qv.long()
                        tgt = crop[0, 0][qi[..., 0], qi[..., 1], qi[..., 2]]
                        r = ((pred - tgt) ** 2).view(8, -1, q_per_patch).mean(-1)
                full = torch.empty(G ** 3, device=dev)
                full[m_idx.reshape(-1)] = r.reshape(-1)
                full = full.view(G, G, G).cpu().numpy()
                # write the patches this crop owns
                gi, gj, gk = (np.nonzero(t == i)[0] for t, i in zip(tile_of, (ti, tj, tk)))
                res[np.ix_(gi, gj, gk)] = full[np.ix_(gi - sx // P, gj - sy // P, gk - sz // P)]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--set', choices=['rexg', 'neg_valid'], default='rexg')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--q_per_patch', type=int, default=64)
    a = ap.parse_args()
    torch.manual_seed(0); rng = np.random.RandomState(0)
    model, _ = load_model(a.ckpt)
    enc = model.enc                       # shared encoder (JEPA stop-grad target = same weights; HU: its only encoder)
    scans = scan_list(a.set)
    if a.limit:
        scans = scans[:a.limit]
    od = f'{OUT}/{a.set}'
    os.makedirs(f'{od}/table', exist_ok=True); os.makedirs(f'{od}/{a.tag}', exist_ok=True)
    t0 = time.time()
    for i, (name, d, sp) in enumerate(scans):
        if os.path.exists(f'{od}/{a.tag}/{name}.npy'):
            continue
        tab, ct, body = patch_table(d)
        if not os.path.exists(f'{od}/table/{name}.npz'):
            np.savez_compressed(f'{od}/table/{name}.npz', **tab)
        np.save(f'{od}/{a.tag}/{name}.npy', residual_map(model, enc, ct, body, sp, a.q_per_patch, rng))
        if i % 10 == 0:
            print(f'{i}/{len(scans)}  {(time.time() - t0) / 60:.1f} min', flush=True)
    json.dump({'ckpt': a.ckpt, 'set': a.set, 'n': len(scans)}, open(f'{od}/{a.tag}/_info.json', 'w'))
    print('done', flush=True)


if __name__ == '__main__':
    main()
