"""Stronger frozen-encoder probes for v1, each also run on random init for a fair gap.

ML-linear: token grids of encoder blocks 4/8/12 concatenated, trilinearly sampled at the
  point, linear head (multi-layer probing, as in V-JEPA 2.1 / DINOv3 dense evals).
Dense EP: efficient-probing style (Psomas et al., ICLR 2026) adapted to per-point outputs:
  query = W(interpolated ML feature) + Fourier(q); one multi-head cross-attention over the
  crop's frozen tokens (keys = W_k(tok) + Fourier(center), values = tok, no value
  projection); linear head. A strict superset of ML-linear that can read context.
Training data: --tiles random crops per train volume, --q_tile labeled body points each;
tokens are cached on the GPU. Eval: sliding crops, each point uses its most central crop.
  python probe_v2.py --ckpt runs/v1_sigreg_p8/ckpt_last.pt --out runs/v1_sigreg_p8/probe_v2.json
  python probe_v2.py --random_init --out runs/v1_random_init_probe_v2.json
"""
import argparse, json, os, sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from dataset import CACHE, body_centroid, load_manifest, norm_hu
from model import Fourier
from model_v1 import ENC, VoxelJEPA, sample_grid, to_coords
from probe_v1 import tile_starts

N_CLASSES = 118
LAYERS = (4, 8, 12)


class DenseEP(nn.Module):
    def __init__(self, dim, heads=8, n_classes=N_CLASSES):
        super().__init__()
        # fused attention kernels need head dim <= 256; ViT-S (1152 / 8 = 144) keeps 8 heads, ViT-B/L use 128-dim heads
        self.h = heads if dim // heads <= 256 else dim // 128
        self.q_feat, self.q_pos = nn.Linear(dim, dim), Fourier(dim)
        self.k, self.k_pos = nn.Linear(dim, dim), Fourier(dim)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, f, q, tok, centers):
        """f (B,Q,D) interpolated features, q (B,Q,3) coords, tok (B,T,D), centers (B,T,3)."""
        B, Q, D = f.shape
        x = self.q_feat(f) + self.q_pos(q)
        k = self.k(tok) + self.k_pos(centers)
        sh = lambda t: t.view(B, -1, self.h, D // self.h).transpose(1, 2)
        a = F.scaled_dot_product_attention(sh(x), sh(k), sh(tok)).transpose(1, 2).reshape(B, Q, D)
        return self.head(self.norm(x + a))


class Volume:
    def __init__(self, model, enc, ct, body, sp):
        dev, C = 'cuda', model.crop
        vol = np.where(body > 0, ct, -1024).astype(np.float32)
        vol = np.pad(vol, [(0, max(C - s, 0)) for s in vol.shape], constant_values=-1024)
        self.vol = torch.from_numpy(norm_hu(vol)).to(dev)
        self.centroid = torch.from_numpy(body_centroid(body)).to(dev)[None]
        self.spacing = torch.tensor(sp, dtype=torch.float32, device=dev)[None]
        self.model, self.enc = model, enc

    @torch.no_grad()
    def tile(self, start):
        m, C = self.model, self.model.crop
        origin = torch.tensor([start], dtype=torch.float32, device='cuda')
        sx, sy, sz = start
        crop = self.vol[sx:sx + C, sy:sy + C, sz:sz + C][None, None]
        centers = to_coords(m.token_vox(origin), self.centroid, self.spacing)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            zs = self.enc.forward_layers(self.enc.tokens(crop), centers, LAYERS)
        tok = torch.cat([z.float() for z in zs], -1)[0]                       # (T, 3D)
        return origin, centers[0], tok

    def point_inputs(self, origin, tok, pts):
        """pts (N,3) voxel positions -> interpolated features (N,3D), coords (N,3)."""
        m = self.model
        grid = tok.T.reshape(1, tok.shape[1], *[m.g] * 3)
        f = sample_grid(grid, ((pts - origin + 0.5) / m.patch - 0.5)[None])[0]
        return f, to_coords(pts[None], self.centroid, self.spacing)[0]


def load_model(ckpt=None, random_init=False):
    """Frozen encoder to probe: EMA target encoder if present, else the shared encoder."""
    if random_init:
        model = VoxelJEPA()
    else:
        ck = torch.load(ckpt, map_location='cpu'); ar = ck['args']
        dim, depth, heads = ENC[ar.get('enc', 's')]
        model = VoxelJEPA(crop=ar['crop'], patch=ar['patch'], mode=ar['mode'], target=ar.get('target', 'latent'),
                          pred_self_attn=ar.get('pred_self_attn', False), dim=dim, depth=depth, heads=heads)
        model.load_state_dict(ck['model'])
    model = model.to('cuda').eval()
    return model, (model.tgt if model.tgt is not None else model.enc)


def fit_heads(model, enc, train, load, rng, tiles=2, q_tile=4096, steps=4000):
    """Cache frozen tokens of random train crops, then fit the ML-linear and dense EP heads.
    Returns (lin, ep, norms) with norms = (mu, sd, tmu, tsd)."""
    dev, C = 'cuda', model.crop
    big = model.dim >= 768           # ViT-B/L: the feature cache (~25 GB for L) lives in CPU memory; ViT-S path unchanged
    keep = (lambda t: t.cpu()) if big else (lambda t: t)
    TOK, CEN, F_, Q, Y = [], [], [], [], []
    for n in train:
        ct, body, seg, sp = load(n)
        V = Volume(model, enc, ct, body, sp)
        idx = np.flatnonzero(body)
        for _ in range(tiles):
            c = np.array(np.unravel_index(idx[rng.randint(len(idx))], body.shape))
            start = [int(np.clip(ci - C // 2, 0, max(s - C, 0))) for ci, s in zip(c, V.vol.shape)]
            origin, cen, tok = V.tile(start)
            sub = body[start[0]:start[0] + C, start[1]:start[1] + C, start[2]:start[2] + C]
            bi = np.flatnonzero(sub)
            p = np.stack(np.unravel_index(bi[rng.randint(0, len(bi), q_tile)], sub.shape), 1) + np.array(start)
            pts = torch.from_numpy(p).float().to(dev)
            f, q = V.point_inputs(origin, tok, pts)
            TOK.append(keep(tok.half())); CEN.append(keep(cen)); F_.append(keep(f.half())); Q.append(keep(q))
            Y.append(keep(torch.from_numpy(seg[p[:, 0], p[:, 1], p[:, 2]].astype(np.int64)).to(dev)))
    TOK, CEN, F_, Q, Y = map(torch.stack, (TOK, CEN, F_, Q, Y))
    D = TOK.shape[-1]
    if big:                          # same statistics, accumulated in chunks (float64 sums) and moved to the GPU
        def stats(X):
            s1 = torch.zeros(D, dtype=torch.float64); s2 = torch.zeros(D, dtype=torch.float64); n = 0
            for i in range(0, len(X), 32):
                x = X[i:i + 32].reshape(-1, D).double(); s1 += x.sum(0); s2 += (x * x).sum(0); n += len(x)
            m = s1 / n; v = (s2 - n * m * m) / (n - 1)
            return m.float().to(dev), v.clamp_min(0).sqrt().float().to(dev) + 1e-6
        (mu, sd), (tmu, tsd) = stats(F_), stats(TOK)
    else:
        mu = F_.float().reshape(-1, D).mean(0); sd = F_.float().reshape(-1, D).std(0) + 1e-6
        tmu = TOK.float().reshape(-1, D).mean(0); tsd = TOK.float().reshape(-1, D).std(0) + 1e-6
    print(f'cached {len(TOK)} crops, feature dim {D}', flush=True)

    lin = nn.Linear(D, N_CLASSES).to(dev)
    ep = DenseEP(D).to(dev)
    for name, net in (('ml_linear', lin), ('dense_ep', ep)):
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        for s in range(steps):
            if big:
                b = torch.randint(0, len(TOK), (16,)); qi = torch.randint(0, q_tile, (16, 1024))
                f = (torch.gather(F_[b], 1, qi[..., None].expand(-1, -1, D)).to(dev).float() - mu) / sd
                y = torch.gather(Y[b], 1, qi).to(dev)
            else:
                b = torch.randint(0, len(TOK), (16,), device=dev)
                qi = torch.randint(0, q_tile, (16, 1024), device=dev)
                f = (torch.gather(F_[b], 1, qi[..., None].expand(-1, -1, D)).float() - mu) / sd
                y = torch.gather(Y[b], 1, qi)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if name == 'ml_linear':
                    logit = net(f)
                else:
                    q = torch.gather(Q[b], 1, qi[..., None].expand(-1, -1, 3)).to(dev)
                    logit = net(f, q, (TOK[b].to(dev).float() - tmu) / tsd, CEN[b].to(dev))
            loss = F.cross_entropy(logit.float().reshape(-1, N_CLASSES), y.reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if s % 1000 == 0 or s == steps - 1:
                print(f'{name} step {s} loss {loss.item():.4f}', flush=True)
    lin.eval(); ep.eval()
    return lin, ep, (mu, sd, tmu, tsd)


@torch.no_grad()
def predict_volume(model, enc, lin, ep, norms, ct, body, sp, stride=2):
    """Predict every stride-th body voxel with sliding crops (each point uses its most
    central crop). Returns vox (N,3) int array and {'ml_linear','dense_ep'}: (N,) labels."""
    dev, C = 'cuda', model.crop
    mu, sd, tmu, tsd = norms
    V = Volume(model, enc, ct, body, sp)
    vox = np.argwhere(body); vox = vox[np.all(vox % stride == 0, 1)]
    pts = torch.from_numpy(vox).float().to(dev)
    starts = [tile_starts(s, C) for s in V.vol.shape]
    tid = [(pts[:, ax, None] - (torch.tensor(starts[ax], device=dev).float() + C / 2)).abs().argmin(1) for ax in range(3)]
    pred = {k: torch.empty(len(pts), dtype=torch.long, device=dev) for k in ('ml_linear', 'dense_ep')}
    for ii, sx in enumerate(starts[0]):
        for jj, sy in enumerate(starts[1]):
            for kk, sz in enumerate(starts[2]):
                sel = torch.nonzero((tid[0] == ii) & (tid[1] == jj) & (tid[2] == kk))[:, 0]
                if len(sel) == 0:
                    continue
                origin, cen, tok = V.tile([sx, sy, sz])
                tokn = ((tok - tmu) / tsd)[None]
                for c in range(0, len(sel), 32768):
                    s_ = sel[c:c + 32768]
                    f, q = V.point_inputs(origin, tok, pts[s_])
                    f = (f - mu) / sd
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        pred['ml_linear'][s_] = lin(f).argmax(-1)
                        pred['dense_ep'][s_] = ep(f[None], q[None], tokn, cen[None])[0].argmax(-1)
    return vox, {k: v.cpu().numpy() for k, v in pred.items()}


def evaluate(model, enc, lin, ep, mu, sd, tmu, tsd, valid, load, stride=2):
    """Dense eval on valid volumes; returns per-probe Dice summaries."""
    probes = ('ml_linear', 'dense_ep')
    stats = {k: [np.zeros((len(valid), N_CLASSES)) for _ in range(3)] for k in probes}
    for i, n in enumerate(valid):
        ct, body, seg, sp = load(n)
        vox, pred = predict_volume(model, enc, lin, ep, (mu, sd, tmu, tsd), ct, body, sp, stride)
        y = seg[vox[:, 0], vox[:, 1], vox[:, 2]].astype(np.int64)
        for k in probes:
            pr = pred[k]; I, P, G = stats[k]
            I[i] = np.bincount(y[pr == y], minlength=N_CLASSES)
            P[i] = np.bincount(pr, minlength=N_CLASSES); G[i] = np.bincount(y, minlength=N_CLASSES)
        if i % 50 == 0:
            print(f'eval {i}/{len(valid)}', flush=True)

    res = {'layers': LAYERS}
    for k, (I, P, G) in stats.items():
        pres = G > 0
        dv = np.where(pres, 2 * I / np.maximum(P + G, 1), np.nan)
        cls = [c for c in range(1, N_CLASSES) if pres[:, c].sum() >= 10]
        dice = {c: float(np.nanmean(dv[:, c])) for c in cls}
        size = {c: float(np.median(G[pres[:, c], c])) for c in cls}
        o = sorted(cls, key=lambda c: size[c]); t = len(o) // 3
        res[k] = {'mean_dice': float(np.mean(list(dice.values()))),
                  'group_dice': {g: float(np.mean([dice[c] for c in cs]))
                                 for g, cs in (('small', o[:t]), ('medium', o[t:2 * t]), ('large', o[2 * t:]))},
                  'bg_dice': float(np.nanmean(dv[:, 0])), 'per_class': {str(c): dice[c] for c in cls}}
        print(k, json.dumps({kk: v for kk, v in res[k].items() if kk != 'per_class'}), flush=True)
    res['_cases'] = {k: np.stack(v) for k, v in stats.items()}        # (3, n_valid, N_CLASSES): intersection, predicted, true counts
    return res


def load_split(n_train=500, n_valid=300, seed=0):
    """Same 500 train patients (for heads) and 300 valid patients as every earlier probe run."""
    man = load_manifest()
    rng = np.random.RandomState(seed)
    train = list(rng.choice(sorted(n for n, r in man.items() if r['split'] == 'train'), n_train, replace=False))
    valid = sorted(n for n, r in man.items() if r['split'] == 'valid')[:n_valid]

    def load(n):
        r = man[n]; d = f"{CACHE}/{r['split']}/{n}"
        return np.load(f'{d}/ct.npy'), np.load(f'{d}/body.npy'), np.load(f'{d}/seg.npy'), r['spacing']
    return train, valid, load, rng


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    ap.add_argument('--random_init', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n_train', type=int, default=500)
    ap.add_argument('--n_valid', type=int, default=300)
    ap.add_argument('--tiles', type=int, default=2, help='train crops per volume')
    ap.add_argument('--q_tile', type=int, default=4096)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    model, enc = load_model(a.ckpt, a.random_init)
    train, valid, load, rng = load_split(a.n_train, a.n_valid, a.seed)
    lin, ep, (mu, sd, tmu, tsd) = fit_heads(model, enc, train, load, rng, a.tiles, a.q_tile, a.steps)
    res = evaluate(model, enc, lin, ep, mu, sd, tmu, tsd, valid, load, a.stride)
    res.update({'ckpt': a.ckpt, 'random_init': a.random_init, 'seed': a.seed})
    cases = res.pop('_cases')
    # per-case counts for scan-level bootstrap (added 2026-10-01); the json is unchanged
    np.savez_compressed(a.out.replace('.json', '_cases.npz'), names=np.array(valid), **{k: v.astype(np.int64) for k, v in cases.items()})
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
