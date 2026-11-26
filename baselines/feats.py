"""Frozen-feature baselines for abnormality detection: PatchCore (Roth et al. CVPR 2022) and pooled features for the
semi-supervised probe (baselines/semisup.py).

Feature extractors, all on the 8^3-voxel (12 mm) patch grid of the residual maps:
  sc_s_jepa, sc_s_hu, sc_b_jepa, sc_b_hu  frozen encoders of the full-CT-RATE runs (probe features: blocks 4/8/12
                                          or the last three thirds, layer-normed, concatenated; one tile per patch)
  wrn    ImageNet WideResNet-50-2, 2D on the central axial slice of every 8-slice block at native 1.5 mm
         (layer2 + upsampled layer3, 3x3 local average, as in PatchCore), i.e. the standard 2D PatchCore backbone

Stages (one process per extractor, in this order):
  neg     2000 all-normal CT-RATE train scans: pooled features (semi-sup normals); the first 200 (seeded) also give
          500 random body patches each -> PatchCore memory bank (100k, random subsample instead of greedy coreset)
  pos     1000 random CT-RATE train scans with >= 1 of the 18 labels (full cache): pooled features (semi-sup positives)
  ctrate  300 CT-RATE valid scans: PatchCore map (1-NN L2 distance to the bank, per patch) + pooled features
  nlst    1187 NLST scans (zero-shot): the same
Pooled features per scan = [mean over body patches, mean over lung patches].
  python baselines/feats.py <extractor> [stage ...]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import csv, json, os, sys
import numpy as np
import torch, torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'data'))
from dataset import body_centroid, norm_hu
import e2_residual as E
from model_v1 import to_coords
from probe_v1 import tile_starts
from ctrate_anom import CACHE as CTRATE_VALID, RES as CTRATE_RES, LUNG

os.environ.setdefault('TORCH_HOME', os.path.expanduser('~/.cache/torch'))
NEG = os.path.join(P.CACHE, 'ctrate_1p5mm_neg')
FULL = os.path.join(P.CACHE, 'ctrate_1p5mm_full')
TRAIN_LABELS = os.path.join(P.CTRATE_ROOT, 'multi_abnormality_labels/train_predicted_labels.csv')
NLST_PREP = os.path.join(P.DATA, 'nlst_zenodo16792855/zs_prep')
OUT = os.path.join(P.CACHE, 'baseline_feats')
CKPT = {t: f'{ROOT}/runs/full_{t[3:]}/ckpt_last.pt' for t in ('sc_s_jepa', 'sc_s_hu', 'sc_b_jepa', 'sc_b_hu', 'sc_l_jepa_resume', 'sc_l_hu_resume')}
P = 8


class ViTFeat:
    def __init__(self, tag):
        self.model, self.enc = E.load_model(CKPT[tag])
        d = len(self.enc.blocks); self.layers = (d // 3, 2 * d // 3, d)

    @torch.no_grad()
    def __call__(self, ct, body):
        m, C = self.model, self.model.crop
        vol = torch.from_numpy(norm_hu(np.where(body > 0, ct, -1024).astype(np.float32))).cuda()
        centroid = torch.from_numpy(body_centroid(body)).cuda()[None]
        sp = torch.tensor([[1.5, 1.5, 1.5]], device='cuda')
        starts = [tile_starts(s, C) for s in ct.shape]
        g = [s // P for s in ct.shape]
        tile_of = [np.abs((np.arange(n) * P + P / 2)[:, None] - (np.array(st) + C / 2)[None]).argmin(1) for n, st in zip(g, starts)]
        out = None
        for ti, sx in enumerate(starts[0]):
            for tj, sy in enumerate(starts[1]):
                for tk, sz in enumerate(starts[2]):
                    gi, gj, gk = (np.nonzero(t == i)[0] for t, i in zip(tile_of, (ti, tj, tk)))
                    if not (len(gi) and len(gj) and len(gk)):
                        continue
                    origin = torch.tensor([[sx, sy, sz]], dtype=torch.float32, device='cuda')
                    crop = vol[sx:sx + C, sy:sy + C, sz:sz + C][None, None]
                    cen = to_coords(m.token_vox(origin), centroid, sp)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        zs = self.enc.forward_layers(self.enc.tokens(crop), cen, self.layers)
                    tok = torch.cat([z.float() for z in zs], -1)[0].reshape(m.g, m.g, m.g, -1)
                    if out is None:
                        out = torch.zeros(*g, tok.shape[-1], device='cuda', dtype=torch.float16)
                    sub = tok[gi - sx // P][:, gj - sy // P][:, :, gk - sz // P]
                    out[np.ix_(gi, gj, gk)] = sub.half()
        return out


class CTFMFeat:
    """CT-FM (Pai et al. 2025, SegResEncoder, SSL on 148k CT) on the 8^3-voxel patch grid: whole body-cropped volume at 1.5 mm,
    HU (-1024, 2048) -> (0, 1), reoriented RAS -> SPL as in its training; stride-8 level + upsampled stride-16 level (PatchCore-style)."""
    def __init__(self):
        sys.path.insert(0, os.path.join(P.CACHE, 'feat_models/pylib'))
        from monai.networks.nets.segresnet_ds import SegResEncoder
        from safetensors.torch import load_file
        self.net = SegResEncoder(spatial_dims=3, in_channels=1, init_filters=32, blocks_down=(1, 2, 2, 4, 4))
        self.net.load_state_dict(load_file(os.path.join(P.CACHE, 'feat_models/ct_fm_feature_extractor/model.safetensors')))
        self.net = self.net.cuda().eval()

    @torch.no_grad()
    def __call__(self, ct, body):
        v = torch.from_numpy(np.where(body > 0, ct, -1024).astype(np.float32)).cuda()
        v = ((v.clamp(-1024, 2048) + 1024) / 3072)
        x = v.permute(2, 1, 0).flip(1).flip(2)                       # RAS (x,y,z) -> SPL (z,y,x)
        sh = x.shape; pad = [(-s) % 16 for s in sh]
        x = F.pad(x[None, None], (0, pad[2], 0, pad[1], 0, pad[0]))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            fs = self.net(x)
        f8, f16 = fs[3].float(), fs[4].float()
        f16 = F.interpolate(f16, size=f8.shape[-3:], mode='trilinear', align_corners=False)
        f = F.avg_pool3d(torch.cat([f8, f16], 1), 3, 1, 1)[0]          # (C, Z/8, Y/8, X/8) SPL
        f = f.flip(2).flip(3).permute(3, 2, 1, 0)                        # back to RAS (X/8, Y/8, Z/8, C)
        g = [s // P for s in ct.shape]
        return f[:g[0], :g[1], :g[2]].contiguous().half()


class WRNFeat:
    def __init__(self):
        import torchvision
        net = torchvision.models.wide_resnet50_2(weights='IMAGENET1K_V1').cuda().eval()
        self.net = net
        self.mean = torch.tensor([0.485, 0.456, 0.406], device='cuda')[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device='cuda')[None, :, None, None]

    @torch.no_grad()
    def __call__(self, ct, body):
        n = self.net
        vol = torch.from_numpy(norm_hu(np.where(body > 0, ct, -1024).astype(np.float32))).cuda()
        g = [s // P for s in ct.shape]
        sl = vol[:, :, P // 2::P][..., :g[2]].permute(2, 0, 1)[:, None]            # (gz,1,X,Y) central slice per block
        x = ((sl + 1) / 2).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        outs = []
        for b in range(0, len(x), 16):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                h = n.maxpool(n.relu(n.bn1(n.conv1(x[b:b + 16]))))
                f2 = n.layer2(n.layer1(h)); f3 = n.layer3(f2)
            f2, f3 = f2.float(), f3.float()
            f3 = F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
            f = F.avg_pool2d(torch.cat([f2, f3], 1), 3, 1, 1)[:, :, :g[0], :g[1]]
            outs.append(f.half())
        return torch.cat(outs).permute(2, 3, 0, 1).contiguous()                    # (gx,gy,gz,1536)


def masks(tab):
    bf = tab['body_frac'] > 0.5
    lung = np.isin(tab['organ'], list(LUNG)) & bf
    return bf, lung


def pooled(f, bf, lung):
    fb = f[torch.from_numpy(bf).cuda()].float().mean(0)
    fl = f[torch.from_numpy(lung).cuda()].float().mean(0) if lung.sum() > 5 else fb
    return torch.cat([fb, fl]).cpu().numpy()


def lists():
    neg = sorted(r['name'] for r in map(json.loads, open(f'{NEG}/manifest.jsonl')) if 'error' not in r and r['split'] == 'train')
    lab = {r['VolumeName'].replace('.nii.gz', ''): r for r in csv.DictReader(open(TRAIN_LABELS))}
    full = [r['name'] for r in map(json.loads, open(f'{FULL}/manifest.jsonl')) if 'error' not in r and r['split'] == 'train']
    held = {'_'.join(n.split('_')[:2]) for n in json.load(open(f'{ROOT}/voe/heldout_negatives.json'))}
    abn = sorted(n for n in full if n in lab and '_'.join(n.split('_')[:2]) not in held
                 and sum(int(v) for k, v in lab[n].items() if k != 'VolumeName') > 0)
    pos = sorted(np.random.RandomState(0).choice(abn, 1000, replace=False))
    return neg, pos


def run(fx, stages):
    out = f'{OUT}/{fx}'; os.makedirs(out, exist_ok=True)
    ext = WRNFeat() if fx == 'wrn' else CTFMFeat() if fx == 'ctfm' else ViTFeat(fx)
    neg, pos = lists()
    rng = np.random.RandomState(0); bank_set = set(rng.choice(neg, 200, replace=False))
    if fx == 'ctfm':                                   # memory bank only (the semi-supervised probe is not run for CT-FM)
        neg = [n for n in neg if n in bank_set]
    for st in stages:
        if st in ('neg', 'pos'):
            if os.path.exists(f'{out}/{st}_pooled.npz'):
                continue
            names = neg if st == 'neg' else pos; root = f'{NEG}/train' if st == 'neg' else f'{FULL}/train'
            feats, bank = [], []
            for i, n in enumerate(names):
                tab, ct, body = E.patch_table(f'{root}/{n}', P); bf, lung = masks(tab)
                f = ext(ct, body); feats.append(pooled(f, bf, lung))
                if st == 'neg' and n in bank_set:
                    fb = f[torch.from_numpy(bf).cuda()]
                    bank.append(fb[torch.from_numpy(rng.choice(len(fb), min(500, len(fb)), replace=False)).cuda()].cpu().numpy())
                if i % 200 == 0:
                    print(fx, st, i, flush=True)
            np.savez(f'{out}/{st}_pooled.npz', names=np.array(names), X=np.stack(feats))
            if st == 'neg':
                np.save(f'{out}/bank.npy', np.concatenate(bank))
        else:
            bank = torch.from_numpy(np.load(f'{out}/bank.npy')).cuda()
            bank = bank.float(); bn = (bank ** 2).sum(1)
            if st == 'ctrate':
                names = sorted(os.listdir(CTRATE_VALID)); src = lambda n: f'{CTRATE_VALID}/{n}'
                dst = lambda n: f'{CTRATE_RES}/pc_{fx}/{n}.npy'; os.makedirs(f'{CTRATE_RES}/pc_{fx}', exist_ok=True)
            else:
                names = sorted(os.listdir(NLST_PREP)); src = lambda n: f'{NLST_PREP}/{n}'; dst = lambda n: f'{NLST_PREP}/{n}/res_pc_{fx}.npy'
            pf = f'{out}/{st}_pooled.npz'
            if os.path.exists(pf) and all(os.path.exists(dst(n)) for n in names):
                continue
            feats = []
            for i, n in enumerate(names):
                tab, ct, body = E.patch_table(src(n), P); bf, lung = masks(tab)
                f = ext(ct, body); feats.append(pooled(f, bf, lung))
                q = f.reshape(-1, f.shape[-1])
                d = torch.empty(len(q), device='cuda')
                for c in range(0, len(q), 4096):
                    qc = q[c:c + 4096].float()
                    d[c:c + 4096] = ((qc ** 2).sum(1)[:, None] - 2 * qc @ bank.T + bn[None]).min(1).values.clamp_min(0).sqrt()
                m = d.reshape(f.shape[:3]).cpu().numpy().astype(np.float32); m[~bf] = np.nan
                np.save(dst(n), m)
                if i % 200 == 0:
                    print(fx, st, i, flush=True)
            np.savez(pf, names=np.array(names), X=np.stack(feats))
        print(fx, st, 'done', flush=True)


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2:] or ['neg', 'pos', 'ctrate', 'nlst'])
