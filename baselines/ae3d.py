"""Unsupervised anomaly-detection baselines trained on normal CT only: 3D autoencoder (AE) and 3D denoising
autoencoder (DAE, Kascenas et al. MIDL 2022: coarse noise, U-Net, reconstruction error = anomaly score).

Training data: the all-negative CT-RATE cache (2000 train patients with none of the 18 labels), 128^3 crops at 1.5 mm,
same crop sampler and HU normalisation as the JEPA / HU models. Budget: 200 epochs x 2000 samples.
Scoring writes a per-8^3-patch map of the mean |x - recon| over body voxels, on the same patch grid as the masked-patch
residual maps, so the existing evaluation code (CT-RATE organ regions, NLST) applies unchanged.

  python baselines/ae3d.py train {ae,dae} <out_dir>
  python baselines/ae3d.py score <ckpt> <tag> ctrate|nlst [shard n_shards]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'data'))
from dataset import CTCropDataset, norm_hu
import e2_residual as E

NEG = os.path.join(P.CACHE, 'ctrate_1p5mm_neg')
CTRATE_VALID = os.path.join(P.CACHE, 'ctrate_1p5mm/valid')
CTRATE_RES = os.path.join(P.CACHE, 'ctrate_valid_res')
NLST_PREP = os.path.join(P.DATA, 'nlst_zenodo16792855/zs_prep')
C, P = 128, 8


def block(i, o):
    return nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU(),
                         nn.Conv3d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.SiLU())


class Net3D(nn.Module):
    """4 stride-2 stages (128 -> 8), spatial bottleneck 8^3 x 256. skip=True gives the U-Net used by the DAE."""
    def __init__(self, skip=False, ch=(32, 64, 128, 256)):
        super().__init__()
        self.skip = skip
        self.inp = block(1, ch[0])
        self.down = nn.ModuleList(nn.Sequential(nn.Conv3d(a, b, 4, stride=2, padding=1), block(b, b)) for a, b in zip(ch, ch[1:] + (ch[-1],)))
        dec = []
        for a, b in zip((ch[-1],) + ch[::-1][:-1], ch[::-1]):
            dec.append(nn.ModuleDict({'up': nn.ConvTranspose3d(a, b, 4, stride=2, padding=1), 'blk': block(b * (2 if skip else 1), b)}))
        self.dec = nn.ModuleList(dec)
        self.out = nn.Conv3d(ch[0], 1, 1)

    def forward(self, x):
        h = self.inp(x); skips = [h]
        for d in self.down:
            h = d(h); skips.append(h)
        skips.pop()
        for d in self.dec:
            h = d['up'](h)
            s = skips.pop()
            h = d['blk'](torch.cat([h, s], 1) if self.skip else h)
        return self.out(h)


def coarse_noise(x, body, std=0.2, res=16):
    """DAE noise: Gaussian at 16^3, trilinearly upsampled, only inside the body."""
    n = torch.randn(x.shape[0], 1, res, res, res, device=x.device) * std
    n = F.interpolate(n, size=x.shape[2:], mode='trilinear', align_corners=False)
    return x + n * body[:, None]


def train(kind, out, epochs=200, epoch_size=2000, bs=8, lr=2e-4):
    os.makedirs(out, exist_ok=True); torch.manual_seed(0)
    json.dump({'kind': kind, 'epochs': epochs, 'epoch_size': epoch_size, 'bs': bs, 'lr': lr, 'data': NEG}, open(f'{out}/args.json', 'w'))
    ds = CTCropDataset('train', crop=C, root=NEG)
    dl = DataLoader(ds, batch_size=bs, sampler=RandomSampler(ds, num_samples=epoch_size), drop_last=True,
                    num_workers=12, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    net = Net3D(skip=(kind == 'dae')).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    total = epochs * len(dl); warm = 5 * len(dl); step = 0; t0 = time.time(); log = open(f'{out}/log.jsonl', 'a')
    print(f'{kind}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f}M params, {total} steps', flush=True)
    for ep in range(epochs):
        for b in dl:
            for g in opt.param_groups:
                g['lr'] = lr * (step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm))))
            x = b['vol'].cuda().float(); body = b['body'].cuda().float()
            inp = coarse_noise(x, body) if kind == 'dae' else x
            with torch.autocast('cuda', dtype=torch.bfloat16):
                rec = net(inp)
            loss = (((rec.float() - x) ** 2)[:, 0] * body).sum() / body.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
            if step % 50 == 0:
                rec_ = {'step': step, 'epoch': ep, 'loss': loss.item(), 'min': (time.time() - t0) / 60}
                log.write(json.dumps(rec_) + '\n'); log.flush(); print(rec_, flush=True)
        if (ep + 1) % 50 == 0 or ep + 1 == epochs:
            torch.save({'model': net.state_dict(), 'kind': kind, 'epoch': ep}, f'{out}/ckpt_last.pt')
    print('done', flush=True)


@torch.no_grad()
def score_volume(net, ct, body):
    """mean |x - recon| over body voxels per 8^3 patch, sliding 128^3 tiles (each patch from its most central tile)."""
    vol = torch.from_numpy(norm_hu(np.where(body > 0, ct, -1024).astype(np.float32))).cuda()
    bd = torch.from_numpy(body.astype(np.float32)).cuda()
    starts = [E.tile_starts(s, C) for s in ct.shape]
    g = [s // P for s in ct.shape]
    num = torch.zeros(g, device='cuda'); den = torch.zeros(g, device='cuda')
    tile_of = [np.abs((np.arange(n) * P + P / 2)[:, None] - (np.array(st) + C / 2)[None]).argmin(1) for n, st in zip(g, starts)]
    for ti, sx in enumerate(starts[0]):
        for tj, sy in enumerate(starts[1]):
            for tk, sz in enumerate(starts[2]):
                gi, gj, gk = (np.nonzero(t == i)[0] for t, i in zip(tile_of, (ti, tj, tk)))
                if not (len(gi) and len(gj) and len(gk)):
                    continue
                x = vol[sx:sx + C, sy:sy + C, sz:sz + C][None, None]
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    r = net(x).float()
                e = (r - x).abs()[0, 0] * bd[sx:sx + C, sy:sy + C, sz:sz + C]
                gc = C // P
                pe = e.reshape(gc, P, gc, P, gc, P).sum((1, 3, 5)); pb = bd[sx:sx + C, sy:sy + C, sz:sz + C].reshape(gc, P, gc, P, gc, P).sum((1, 3, 5))
                ii, jj, kk = torch.from_numpy(gi).cuda(), torch.from_numpy(gj).cuda(), torch.from_numpy(gk).cuda()
                sub = lambda a, i, j, k: a[i][:, j][:, :, k]
                num[ii[:, None, None], jj[None, :, None], kk[None, None, :]] = sub(pe, ii - sx // P, jj - sy // P, kk - sz // P)
                den[ii[:, None, None], jj[None, :, None], kk[None, None, :]] = sub(pb, ii - sx // P, jj - sy // P, kk - sz // P)
    res = (num / den.clamp_min(1)).cpu().numpy(); res[den.cpu().numpy() == 0] = np.nan
    return res.astype(np.float32)


def score(ck, tag, which, shard=0, n_shards=1):
    s = torch.load(ck, map_location='cpu'); net = Net3D(skip=(s['kind'] == 'dae')).cuda().eval(); net.load_state_dict(s['model'])
    if which == 'ctrate':
        names = sorted(os.listdir(CTRATE_VALID)); src = lambda n: f'{CTRATE_VALID}/{n}'; dst = lambda n: f'{CTRATE_RES}/{tag}/{n}.npy'
        os.makedirs(f'{CTRATE_RES}/{tag}', exist_ok=True)
    else:
        names = sorted(os.listdir(NLST_PREP)); src = lambda n: f'{NLST_PREP}/{n}'; dst = lambda n: f'{NLST_PREP}/{n}/res_{tag}.npy'
    for n in names[shard::n_shards]:
        if os.path.exists(dst(n)):
            continue
        tab, ct, body = E.patch_table(src(n), P)
        np.save(dst(n), score_volume(net, ct, body))
    print(f'{tag} {which} shard {shard} done', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'train':
        train(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4], *(int(x) for x in sys.argv[5:7]))
