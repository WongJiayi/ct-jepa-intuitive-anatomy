"""v1 pretraining (dense voxel tokens, continuous-coordinate queries). One run per GPU, e.g.
  CUDA_VISIBLE_DEVICES=0 python train_v1.py --mode ema --out runs/v1_ema_p8
"""
import argparse, json, math, os, sys, time

import torch
from torch.utils.data import DataLoader, RandomSampler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data'))
from dataset import CACHE, CTCropDataset
from model import cov_penalty, gather, health, sigreg
from model_v1 import ENC, VoxelJEPA


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['ema', 'sigreg'], default='ema')
    ap.add_argument('--target', choices=['latent', 'hu'], default='latent', help='hu = H2 control: regress HU at q')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=None, help='default 3e-4 for ViT-S, 1e-4 for ViT-B/L')
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--warmup', type=int, default=None, help='epochs; default 10 for ViT-S, 20 for ViT-B/L')
    ap.add_argument('--crop', type=int, default=128)
    ap.add_argument('--patch', type=int, default=8)
    ap.add_argument('--n_query', type=int, default=2048)
    ap.add_argument('--aug_scale', type=float, default=0.1)
    ap.add_argument('--aug_shift', type=float, default=50.0, help='mm')
    ap.add_argument('--query_mode', choices=['continuous', 'center'], default='continuous', help='query points: random in the cell (interpolated target) or cell centre (exact token target)')
    ap.add_argument('--pred_self_attn', action='store_true', help='self-attention among predictor queries')
    ap.add_argument('--pred_lr_mult', type=float, default=1.0, help='predictor learning rate = lr * this')
    ap.add_argument('--tgt_aug', choices=['indep', 'shared'], default='indep', help='coordinate aug of the target branch')
    ap.add_argument('--mask_ratio', type=float, default=0.6)
    ap.add_argument('--n_blocks', type=int, nargs=2, default=[2, 6], help='mask blocks per sample, inclusive range; fewer = larger blocks')
    ap.add_argument('--ema', type=float, nargs=2, default=[0.996, 1.0])
    ap.add_argument('--lam', type=float, default=0.3, help='SIGReg weight: (1-lam)*pred + lam*sigreg')
    ap.add_argument('--stopgrad', action='store_true', help='sigreg mode: detach the shared-encoder target')
    ap.add_argument('--sr_on', choices=['post', 'pre'], default='post', help='SIGReg on encoder output after / before the final LayerNorm')
    ap.add_argument('--sr_std', action='store_true', help='z-score each dim before SIGReg')
    ap.add_argument('--sr_pool', choices=['token', 'crop', 'region'], default='token',
                    help='SIGReg on individual tokens, on the mean of each crop\'s visible tokens (LeJEPA-style, one\n'
                         'embedding per sample), or on the mean per 4^3-token region (64 per crop)')
    ap.add_argument('--sr_nscale', action='store_true', help='multiply the SIGReg statistic by N (LeJEPA original)')
    ap.add_argument('--cov', type=float, default=0.0, help='weight of an extra VICReg covariance penalty on ctx')
    ap.add_argument('--var', type=float, default=0.0, help='weight of the VICReg variance hinge (std >= 1 per dim) on ctx; EMA mode (C-JEPA-style)')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--max_steps', type=int, default=0, help='>0: stop early (smoke test)')
    ap.add_argument('--cache', default=CACHE, help='preprocessed cache root (manifest.jsonl + train/)')
    ap.add_argument('--init_ckpt', default='', help='start from these model weights (fresh optimizer, LR schedule restarts)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--enc', choices=list(ENC), default='s', help='encoder size: ViT-S / B / L')
    ap.add_argument('--grad_ckpt', action='store_true', help='activation checkpointing in the encoder (memory for ViT-L)')
    ap.add_argument('--epoch_size', type=int, default=0, help='>0: samples per epoch, drawn afresh each epoch from all volumes')
    ap.add_argument('--save_every', type=int, default=100, help='keep ckpt_ep<N>.pt every this many epochs')
    ap.add_argument('--exclude', default='', help='json list of patient ids (e.g. train_12345) never used for training')
    a = ap.parse_args()
    # ViT-L at 3e-4 did not learn (loss flat at 0.40 for 250 epochs, grad norm rising 0.09 -> 2.6): smaller LR, longer warmup
    if a.lr is None:
        a.lr = 3e-4 if a.enc == 's' else 1e-4
    if a.warmup is None:
        a.warmup = 10 if a.enc == 's' else 20

    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(f'{a.out}/args.json', 'w'), indent=1)
    dev = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = True

    ds = CTCropDataset('train', crop=a.crop, root=a.cache)
    if a.exclude:                                    # held-out patients (VoE cases) stay out of pretraining
        pid = lambda n: '_'.join(n.split('_')[:2])                  # train_12345_a_1 -> train_12345 (whole patient)
        ex = {pid(x) for x in json.load(open(a.exclude))}
        n0 = len(ds.rows); ds.rows = [r for r in ds.rows if pid(r['name']) not in ex]
        print(f'excluded {n0 - len(ds.rows)} volumes listed in {a.exclude}', flush=True)
    sampler = RandomSampler(ds, replacement=False, num_samples=a.epoch_size) if a.epoch_size else None
    dl = DataLoader(ds, batch_size=a.bs, shuffle=sampler is None, sampler=sampler, drop_last=True, num_workers=a.workers,
                    pin_memory=True, persistent_workers=True, prefetch_factor=4)
    model = VoxelJEPA(crop=a.crop, patch=a.patch, mask_ratio=a.mask_ratio, n_query=a.n_query, mode=a.mode,
                      stopgrad=a.stopgrad, aug_scale=a.aug_scale, aug_shift=a.aug_shift,
                      tgt_aug=a.tgt_aug, target=a.target, query_mode=a.query_mode,
                      pred_self_attn=a.pred_self_attn, dim=ENC[a.enc][0], depth=ENC[a.enc][1], heads=ENC[a.enc][2]).to(dev)
    model.enc.grad_ckpt = a.grad_ckpt
    if a.init_ckpt:
        ck = torch.load(a.init_ckpt, map_location='cpu')
        model.load_state_dict(ck['model'])
        print(f"init from {a.init_ckpt} (epoch {ck['epoch'] + 1}); optimizer and LR schedule restart", flush=True)
    params = [p for p in model.parameters() if p.requires_grad]
    pred_ids = {id(p) for p in model.pred.parameters()}
    groups = []
    for is_pred in (False, True):
        ps = [p for p in params if (id(p) in pred_ids) == is_pred]
        mult = a.pred_lr_mult if is_pred else 1.0
        groups += [{'params': [p for p in ps if p.ndim >= 2], 'weight_decay': a.wd, 'mult': mult},
                   {'params': [p for p in ps if p.ndim < 2], 'weight_decay': 0, 'mult': mult}]
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.95))
    total = a.epochs * len(dl)
    warm = a.warmup * len(dl)
    print(f'{len(ds)} volumes, {len(dl)} steps/epoch, {total} steps, '
          f'{sum(p.numel() for p in params)/1e6:.1f}M trainable params', flush=True)

    log = open(f'{a.out}/log.jsonl', 'a')
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        model.train()
        for batch in dl:
            lr = a.lr * (step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm))))
            for g in opt.param_groups:
                g['lr'] = lr * g['mult']
            b = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            with torch.autocast('cuda', dtype=torch.bfloat16):
                out = model(b['vol'].float(), b['body'], b['origin'], b['centroid'], b['spacing'],
                            n_blocks=int(torch.randint(a.n_blocks[0], a.n_blocks[1] + 1, ()).item()))
                pred_loss = out['loss']
                if a.mode == 'sigreg' and a.target == 'latent':
                    z = out['ctx' if a.sr_on == 'post' else 'ctx_pre']
                    if a.sr_pool == 'crop':
                        z = z.mean(1)                                                     # (B, D)
                    elif a.sr_pool == 'region':
                        B, V, D = z.shape
                        ijk = gather(model.ijk.long()[None].expand(B, -1, -1), out['v_idx'])   # (B,V,3)
                        reg = (ijk[..., 0] // 4) * 16 + (ijk[..., 1] // 4) * 4 + ijk[..., 2] // 4 + 64 * torch.arange(B, device=dev)[:, None]
                        s = torch.zeros(B * 64, D, device=dev, dtype=torch.float32).index_add_(0, reg.flatten(), z.reshape(-1, D).float())
                        c = torch.zeros(B * 64, device=dev).index_add_(0, reg.flatten(), torch.ones(B * V, device=dev))
                        z = s[c > 0] / c[c > 0, None]                                     # (~B*64, D)
                    else:
                        z = z.reshape(-1, z.shape[-1])[torch.randperm(z.shape[0] * z.shape[1], device=dev)[:4096]]
                    sr = sigreg(z, n_scale=a.sr_nscale, standardize=a.sr_std)
                    loss = (1 - a.lam) * pred_loss + a.lam * sr
                    if a.cov > 0:
                        zc = out['ctx'].reshape(-1, out['ctx'].shape[-1])
                        zc = zc[torch.randperm(len(zc), device=dev)[:4096]]
                        loss = loss + a.cov * cov_penalty(zc)
                else:
                    sr = torch.zeros(())
                    loss = pred_loss
                    if a.cov > 0 or a.var > 0:       # EMA + VICReg variance / covariance terms (C-JEPA-style control); no effect at 0
                        zc = out['ctx'].reshape(-1, out['ctx'].shape[-1])
                        zc = zc[torch.randperm(len(zc), device=dev)[:4096]].float()
                        if a.cov > 0: loss = loss + a.cov * cov_penalty(zc)
                        if a.var > 0: loss = loss + a.var * torch.relu(1 - torch.sqrt(zc.var(0) + 1e-4)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 3.0)
            opt.step()
            if model.tgt is not None:
                model.ema_update(a.ema[0] + (a.ema[1] - a.ema[0]) * step / total)
            step += 1

            if step % 25 == 0 or step == 1:
                z = out['z_full'].detach().reshape(-1, out['z_full'].shape[-1])
                h = health(z[torch.randperm(len(z), device=dev)[:4096]])
                # spread of the LN'd target across tokens: -> 0 means the target is ~one constant vector
                h['tgt_spread'] = torch.nn.functional.layer_norm(z.float(), z.shape[-1:]).std(0).mean().item()
                el = time.time() - t0
                rec = {'step': step, 'epoch': ep, 'loss': pred_loss.item(), 'sigreg': sr.item(),
                       'lr': lr, 'grad_norm': gn.item(), **h, 'min': el / 60,
                       'samples_per_s': step * a.bs / el}
                log.write(json.dumps(rec) + '\n'); log.flush()
                print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in rec.items()), flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        if a.max_steps and step >= a.max_steps:
            break
        if (ep + 1) % 20 == 0 or (ep + 1) % a.save_every == 0 or ep + 1 == a.epochs:
            torch.save({'model': model.state_dict(), 'args': vars(a), 'epoch': ep, 'step': step},
                       f'{a.out}/ckpt_last.pt')
            if (ep + 1) % a.save_every == 0:
                torch.save({'model': model.state_dict(), 'args': vars(a), 'epoch': ep, 'step': step},
                           f'{a.out}/ckpt_ep{ep+1}.pt')
    print('done', flush=True)


if __name__ == '__main__':
    main()
