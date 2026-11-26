"""Linear probes for the v1 voxel-token model, whole volume via sliding crops.

Probe A: encoder token grid of the crop, trilinearly sampled at the point.
Probe B: predictor queried at the point, context = all tokens of the crop (no masking).
Each point uses the crop whose center is closest to it (crops overlap by half).
  python probe_v1.py --ckpt runs/v1_ema_p8/ckpt_last.pt --out runs/v1_ema_p8/probe.json
  python probe_v1.py --random_init --out runs/v1_random_init_probe.json
"""
import argparse, json, os, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from dataset import CACHE, body_centroid, load_manifest, norm_hu
from model_v1 import VoxelJEPA, sample_grid, to_coords

N_CLASSES = 118


def tile_starts(n, C):
    last = max(n - C, 0)
    s = list(range(0, last + 1, C // 2))
    return s if s[-1] == last else s + [last]


@torch.no_grad()
def volume_features(model, enc, ct, body, sp, pts, chunk=65536):
    """ct/body (X,Y,Z) numpy, pts (N,3) int voxel indices -> probe A and B features (N,D) each."""
    dev, C, p = 'cuda', model.crop, model.patch
    vol = np.where(body > 0, ct, -1024).astype(np.float32)
    pad = [max(C - s, 0) for s in vol.shape]
    vol = np.pad(vol, [(0, q) for q in pad], constant_values=-1024)
    vol = torch.from_numpy(norm_hu(vol)).to(dev)
    centroid = torch.from_numpy(body_centroid(body)).to(dev)[None]
    spacing = torch.tensor(sp, dtype=torch.float32, device=dev)[None]
    starts = [tile_starts(s, C) for s in vol.shape]
    pts_t = torch.from_numpy(pts).to(dev).float()
    # nearest tile center per axis
    tid = []
    for a in range(3):
        cen = torch.tensor(starts[a], device=dev).float() + C / 2
        tid.append((pts_t[:, a, None] - cen).abs().argmin(1))
    fa = torch.empty(len(pts), model.dim, device=dev)
    fb = torch.empty(len(pts), model.dim, device=dev)
    for i, sx in enumerate(starts[0]):
        for j, sy in enumerate(starts[1]):
            for k, sz in enumerate(starts[2]):
                sel = torch.nonzero((tid[0] == i) & (tid[1] == j) & (tid[2] == k))[:, 0]
                if len(sel) == 0:
                    continue
                origin = torch.tensor([[sx, sy, sz]], dtype=torch.float32, device=dev)
                crop = vol[sx:sx + C, sy:sy + C, sz:sz + C][None, None]
                centers = to_coords(model.token_vox(origin), centroid, spacing)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    z = enc(enc.tokens(crop), centers)                       # (1,T,D)
                z = z.float()
                grid = z.transpose(1, 2).reshape(1, model.dim, *[model.g] * 3)
                for c in range(0, len(sel), chunk):
                    s = sel[c:c + chunk]
                    rel = pts_t[s] - origin
                    fa[s] = sample_grid(grid, ((rel + 0.5) / p - 0.5)[None])[0]
                    q = to_coords(pts_t[s][None], centroid, spacing)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        fb[s] = model.pred(z, centers, q)[0].float()
    return fa, fb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    ap.add_argument('--random_init', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_train', type=int, default=500)
    ap.add_argument('--n_valid', type=int, default=300)
    ap.add_argument('--q_train', type=int, default=8192)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = 'cuda'
    if a.random_init:
        model = VoxelJEPA()
    else:
        ck = torch.load(a.ckpt, map_location='cpu')
        ar = ck['args']
        model = VoxelJEPA(crop=ar['crop'], patch=ar['patch'], mode=ar['mode'], target=ar.get('target', 'latent'),
                          pred_self_attn=ar.get('pred_self_attn', False))
        model.load_state_dict(ck['model'])
    model = model.to(dev).eval()
    enc = model.tgt if model.tgt is not None else model.enc

    man = load_manifest()
    rng = np.random.RandomState(a.seed)
    train = list(rng.choice(sorted(n for n, r in man.items() if r['split'] == 'train'), a.n_train, replace=False))
    valid = sorted(n for n, r in man.items() if r['split'] == 'valid')[:a.n_valid]

    def load(n):
        r = man[n]; d = f"{CACHE}/{r['split']}/{n}"
        return np.load(f'{d}/ct.npy'), np.load(f'{d}/body.npy'), np.load(f'{d}/seg.npy'), r['spacing']

    XA, XB, Y = [], [], []
    for n in train:
        ct, body, seg, sp = load(n)
        idx = np.flatnonzero(body)
        pts = np.stack(np.unravel_index(idx[rng.randint(0, len(idx), a.q_train)], body.shape), 1)
        fa, fb = volume_features(model, enc, ct, body, sp, pts)
        XA.append(fa.half()); XB.append(fb.half())
        Y.append(torch.from_numpy(seg[pts[:, 0], pts[:, 1], pts[:, 2]].astype(np.int64)).to(dev))
    Y = torch.cat(Y)

    heads = {}
    for name, X in (('A', torch.cat(XA).float()), ('B', torch.cat(XB).float())):
        mu, sd = X.mean(0), X.std(0) + 1e-6
        X = (X - mu) / sd
        head = torch.nn.Linear(X.shape[1], N_CLASSES).to(dev)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        nb = len(X) // 8192
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * nb)
        for ep in range(a.epochs):
            perm = torch.randperm(len(X), device=dev); tot = 0.0
            for s in range(nb):
                b = perm[s * 8192:(s + 1) * 8192]
                loss = F.cross_entropy(head(X[b]), Y[b])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        print(f'probe {name}: head loss {tot / nb:.4f}', flush=True)
        heads[name] = (head, mu, sd)
    del XA, XB

    stats = {k: [np.zeros((len(valid), N_CLASSES)) for _ in range(3)] for k in heads}
    with torch.no_grad():
        for i, n in enumerate(valid):
            ct, body, seg, sp = load(n)
            vox = np.argwhere(body)
            vox = vox[np.all(vox % a.stride == 0, 1)]
            y = seg[vox[:, 0], vox[:, 1], vox[:, 2]].astype(np.int64)
            fa, fb = volume_features(model, enc, ct, body, sp, vox)
            for k, f in (('A', fa), ('B', fb)):
                head, mu, sd = heads[k]
                pr = torch.cat([head((f[c:c + 262144] - mu) / sd).argmax(-1) for c in range(0, len(f), 262144)]).cpu().numpy()
                I, P, G = stats[k]
                I[i] = np.bincount(y[pr == y], minlength=N_CLASSES)
                P[i] = np.bincount(pr, minlength=N_CLASSES)
                G[i] = np.bincount(y, minlength=N_CLASSES)
            if i % 50 == 0:
                print(f'eval {i}/{len(valid)}', flush=True)

    res = {'ckpt': a.ckpt, 'random_init': a.random_init, 'n_train': a.n_train, 'n_valid': len(valid), 'stride': a.stride}
    for k, (I, P, G) in stats.items():
        pres = G > 0
        dv = np.where(pres, 2 * I / np.maximum(P + G, 1), np.nan)
        cls = [c for c in range(1, N_CLASSES) if pres[:, c].sum() >= 10]
        dice = {c: float(np.nanmean(dv[:, c])) for c in cls}
        size = {c: float(np.median(G[pres[:, c], c])) for c in cls}
        o = sorted(cls, key=lambda c: size[c]); t = len(o) // 3
        res[f'probe{k}'] = {'mean_dice': float(np.mean(list(dice.values()))),
                            'group_dice': {g: float(np.mean([dice[c] for c in cs]))
                                           for g, cs in (('small', o[:t]), ('medium', o[t:2 * t]), ('large', o[2 * t:]))},
                            'bg_dice': float(np.nanmean(dv[:, 0])), 'n_structures': len(cls),
                            'per_class': {str(c): {'dice': dice[c], 'median_pts': size[c]} for c in cls}}
    json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != 'per_class'} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1), flush=True)


if __name__ == '__main__':
    main()
