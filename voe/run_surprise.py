"""VoE pilot: surprise of frozen JEPA / HU models on generated CT with organ edits.

1. prep: each generated volume (voe_pilot/<case>/<cond>.nii.gz, 256^3 grid with its true
   affine) -> same 1.5 mm pipeline as the cache (RAS, avg-pool + trilinear, body mask, body
   crop); the edit-region mask (edit_mask.nii.gz, blocks that were edited) is resampled
   nearest onto the same grid and stored as seg.npy (1 = edited region).
2. residual map per model with e2_residual.residual_map (every patch masked exactly once,
   predicted from its context).
3. surprise = mean residual of patches inside the edit region, as a z-score w.r.t. the
   residuals of the other body patches of the same volume (comparable across models).

  python voe/run_surprise.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import json, os, sys

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'data'))
from preprocess_ctrate import MARGIN, TARGET, body_mask, center_index
import e2_residual as E

import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--pilot', default=os.path.join(P.CACHE, 'voe_pilot'))
ap.add_argument('--conds', nargs='+', default=['null', 'swap_heart', 'remove_heart_black'])
ap.add_argument('--mask', default='edit_mask.nii.gz', help='edit-region mask file inside each case dir (same region for every condition)')
ap.add_argument('--out', default='pilot_surprise.json')
ap.add_argument('--models', nargs='*', default=[], help='tag=ckpt pairs; overrides the built-in model list')
ap.add_argument('--mask_per_cond', action='store_true', help='each condition uses <cond>_mask.nii.gz; null is scored inside the same mask')
ap.add_argument('--prep_only', action='store_true', help='only build appearance volumes and 1.5 mm preps (run once before parallel jobs)')
A = ap.parse_args()
PILOT, CONDS = A.pilot, A.conds
MODELS = {'JEPA best (predlr3, resumed)': 'runs/v1_region_predlr3_resume/ckpt_last.pt',
          'HU recon (resumed)': 'runs/v1_hu_recon_resume/ckpt_last.pt',
          'JEPA on negatives (exp3)': 'runs/exp3_neg_jepa_l03/ckpt_last.pt',
          'HU on negatives (exp3)': 'runs/exp3_neg_hu/ckpt_last.pt'}


def prep(ct_path, mask_path, d):
    if os.path.exists(f'{d}/body.npy'):
        return json.load(open(f'{d}/meta.json'))
    img = nib.as_closest_canonical(nib.load(ct_path)); msk = nib.as_closest_canonical(nib.load(mask_path))
    sp = np.array(img.header.get_zooms()[:3], dtype=np.float64)
    ct = np.ascontiguousarray(np.asarray(img.dataobj, dtype=np.int16))
    src = np.array(ct.shape); dst = np.maximum(np.round(src * sp / TARGET).astype(np.int64), 1)
    x = torch.from_numpy(ct).float()[None, None]
    k = [max(1, int(TARGET // s)) for s in sp]
    if max(k) > 1:
        x = F.avg_pool3d(x, kernel_size=k, stride=k)
    ct = F.interpolate(x, size=tuple(dst.tolist()), mode='trilinear', align_corners=False)[0, 0].round().clamp(-1024, 3071).numpy().astype(np.int16)
    ix, iy, iz = (center_index(s, t) for s, t in zip(src, dst))
    em = np.asarray(msk.dataobj, dtype=np.uint8)[np.ix_(ix, iy, iz)]
    body = body_mask(ct)
    nz = np.argwhere(body); lo = np.maximum(nz.min(0) - MARGIN, 0); hi = np.minimum(nz.max(0) + 1 + MARGIN, dst)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    os.makedirs(d, exist_ok=True)
    np.save(f'{d}/ct.npy', ct[sl]); np.save(f'{d}/seg.npy', em[sl]); np.save(f'{d}/body.npy', body[sl].astype(np.uint8))
    meta = {'spacing': (sp * src / dst).tolist(), 'shape': list(ct[sl].shape)}
    json.dump(meta, open(f'{d}/meta.json', 'w'))
    return meta


TAGS = {'JEPA best (predlr3, resumed)': 'jepa_best', 'HU recon (resumed)': 'hu_resume',
        'JEPA on negatives (exp3)': 'jepa_neg', 'HU on negatives (exp3)': 'hu_neg'}


if A.models:
    MODELS = {m.split('=')[0]: m.split('=')[1] for m in A.models}
    TAGS = {k: k for k in MODELS}


def make_appearance(case_dir, cond):
    """appearance perturbations of the refined null volume (no re-generation): same geometry."""
    out = f'{case_dir}/{cond}.nii.gz'
    if os.path.exists(out):
        return
    img = nib.load(f'{case_dir}/null.nii.gz'); v = np.asarray(img.dataobj, dtype=np.float32)
    rng = np.random.RandomState(0)
    if cond == 'app_noise':
        v = v + rng.normal(0, 20, v.shape)
    elif cond == 'app_shift':
        v = np.where(v > -900, v + 40, v)
    elif cond == 'app_blur':
        from scipy.ndimage import gaussian_filter
        v = gaussian_filter(v, 1.0)
    elif cond == 'app_noise60':                                     # roughly low-dose CT noise level
        v = v + rng.normal(0, 60, v.shape)
    elif cond == 'app_sharp':                                       # unsharp mask ~ sharper reconstruction kernel
        from scipy.ndimage import gaussian_filter
        v = v + 1.5 * (v - gaussian_filter(v, 1.0))
    else:
        raise ValueError(cond)
    nib.save(nib.Nifti1Image(np.clip(v, -1024, 3071).astype(np.int16), img.affine), out)


def load_scorer(ck):
    """ckpt -> f(ct, body, spacing) giving a per-8^3-patch map. 'pc:<extractor>' = PatchCore (baselines/feats.py bank),
    'ae:<ckpt>' = 3D AE / DAE reconstruction error (baselines/ae3d.py); anything else = masked-patch residual."""
    if ck.startswith('pc:'):
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'baselines'))
        import feats as B
        fx = ck[3:]; ext = B.WRNFeat() if fx == 'wrn' else B.CTFMFeat() if fx == 'ctfm' else B.ViTFeat(fx)
        bank = torch.from_numpy(np.load(f'{B.OUT}/{fx}/bank.npy')).cuda().float(); bn = (bank ** 2).sum(1)
        def f(ct, body, sp):
            g = ext(ct, body); q = g.reshape(-1, g.shape[-1]).float(); d = torch.empty(len(q), device='cuda')
            for c in range(0, len(q), 4096):
                qc = q[c:c + 4096]
                d[c:c + 4096] = ((qc ** 2).sum(1)[:, None] - 2 * qc @ bank.T + bn[None]).min(1).values.clamp_min(0).sqrt()
            m = d.reshape(g.shape[:3]).cpu().numpy().astype(np.float32)
            P = 8; gs = [s // P for s in ct.shape]
            bf = body.reshape(gs[0], P, gs[1], P, gs[2], P).mean((1, 3, 5)); m[bf == 0] = np.nan
            return m
        return f
    if ck.startswith('ae:'):
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'baselines'))
        import ae3d
        st = torch.load(ck[3:], map_location='cpu'); net = ae3d.Net3D(skip=(st['kind'] == 'dae')).cuda().eval(); net.load_state_dict(st['model'])
        return lambda ct, body, sp: ae3d.score_volume(net, ct, body)
    model, _ = E.load_model(ck)
    return lambda ct, body, sp: E.residual_map(model, model.enc, ct, body, sp, 64, None)


def residual_for(model_holder, name, ck, d, meta, reuse=None):
    """residual map of the prepped volume in d, cached per model tag; reuse = an existing cache of the same CT."""
    cache = f'{d}/res_{TAGS[name]}.npy'
    if os.path.exists(cache):
        return np.load(cache)
    if reuse and os.path.exists(reuse):
        res = np.load(reuse); np.save(cache, res); return res
    if model_holder[0] is None:
        model_holder[0] = load_scorer(ck)
    tab, ct, body = E.patch_table(d)
    res = model_holder[0](ct, body, meta['spacing'])
    np.save(cache, res); return res


def region_mean(d, res):
    tab, ct, body = E.patch_table(d)
    em = E.pad_to(np.load(f'{d}/seg.npy'), ct.shape, 0)
    P = 8; g = [s // P for s in ct.shape]
    emf = em.reshape(g[0], P, g[1], P, g[2], P).mean((1, 3, 5))
    ins = (tab['body_frac'] > 0.5) & (emf > 0) & np.isfinite(res)       # every body patch the mask touches,
    w = emf[ins]                                                         # weighted by its coverage (thin ribs, 25 mm liver sphere)
    body = (tab['body_frac'] > 0.5) & np.isfinite(res)
    return float((res[ins] * w).sum() / w.sum()), int(ins.sum()), float(np.median(res[body]))


def main_per_cond():
    """each condition vs null inside that condition's own mask (e.g. one rib)."""
    conds = [x for x in CONDS if x != 'null']
    cases = sorted(c for c in os.listdir(PILOT) if os.path.isdir(f'{PILOT}/{c}'))
    todo = [(c, k) for c in cases for k in conds if os.path.exists(f'{PILOT}/{c}/{k}_mask.nii.gz') and os.path.exists(f'{PILOT}/{c}/{k}.nii.gz')]
    if A.prep_only:
        for c, k in todo:
            prep(f'{PILOT}/{c}/null.nii.gz', f'{PILOT}/{c}/{k}_mask.nii.gz', f'{PILOT}/{c}/prep_null__{k}')
            prep(f'{PILOT}/{c}/{k}.nii.gz', f'{PILOT}/{c}/{k}_mask.nii.gz', f'{PILOT}/{c}/prep_{k}')
        print(f'prepped {len(todo)} (case, condition) pairs'); return
    rows = []
    for name, ck in MODELS.items():
        holder = [None]
        for c, k in todo:
            d0, d1 = f'{PILOT}/{c}/prep_null__{k}', f'{PILOT}/{c}/prep_{k}'
            m0 = prep(f'{PILOT}/{c}/null.nii.gz', f'{PILOT}/{c}/{k}_mask.nii.gz', d0)
            m1 = prep(f'{PILOT}/{c}/{k}.nii.gz', f'{PILOT}/{c}/{k}_mask.nii.gz', d1)
            r0 = residual_for(holder, name, ck, d0, m0, reuse=f'{PILOT}/{c}/prep_null/res_{TAGS[name]}.npy')
            r1 = residual_for(holder, name, ck, d1, m1)
            e0, n0, floor = region_mean(d0, r0); e1, _, _ = region_mean(d1, r1)
            # floor = median body residual of the null: keeps the ratio finite where a model predicts the region almost perfectly
            rows.append({'model': name, 'case': c, 'cond': k, 'null_mean': e0, 'edit_mean': e1, 'floor': floor,
                         'log_ratio': float(np.log((e1 + floor) / (e0 + floor))), 'log_ratio_raw': float(np.log(e1 / e0)), 'n_patches': n0})
            print(f"{name:14s} {c:18s} {k:12s} null {e0:.4f}  edited {e1:.4f}  ratio x{e1 / e0:.2f}", flush=True)
        holder[0] = None; torch.cuda.empty_cache()
    json.dump(rows, open(f'{HERE}/{A.out}', 'w'), indent=1)
    for k in conds:
        print(k, '  '.join(f"{name}: mean log-ratio {np.mean([r['log_ratio'] for r in rows if r['model'] == name and r['cond'] == k]):+.3f}" for name in MODELS))


def main():
    if A.mask_per_cond:
        return main_per_cond()
    cases = sorted(c for c in os.listdir(PILOT) if os.path.isdir(f'{PILOT}/{c}') and os.path.exists(f'{PILOT}/{c}/{A.mask}'))
    if A.prep_only:
        for c in cases:
            for cond in ['null'] + [x for x in CONDS if x != 'null']:
                if cond.startswith('app_'):
                    make_appearance(f'{PILOT}/{c}', cond)
                prep(f'{PILOT}/{c}/{cond}.nii.gz', f'{PILOT}/{c}/{A.mask}', f'{PILOT}/{c}/prep_{cond}')
        print(f'prepped {len(cases)} cases x {len(CONDS)} conditions'); return
    rows = []
    for name, ck in MODELS.items():
        model = None
        for c in cases:
            nullstat = None
            for cond in ['null'] + [x for x in CONDS if x != 'null']:
                if cond.startswith('app_'):
                    make_appearance(f'{PILOT}/{c}', cond)
                d = f'{PILOT}/{c}/prep_{cond}'
                meta = prep(f'{PILOT}/{c}/{cond}.nii.gz', f'{PILOT}/{c}/{A.mask}', d)
                tab, ct, body = E.patch_table(d)
                em = E.pad_to(np.load(f'{d}/seg.npy'), ct.shape, 0)
                P = 8; g = [s // P for s in ct.shape]
                emf = em.reshape(g[0], P, g[1], P, g[2], P).mean((1, 3, 5))
                cache = f'{d}/res_{TAGS[name]}.npy'
                if os.path.exists(cache):
                    res = np.load(cache)
                else:
                    if model is None:
                        model = load_scorer(ck)
                    res = model(ct, body, meta['spacing'])
                    np.save(cache, res)
                inb = tab['body_frac'] > 0.5
                ins, out = inb & (emf > 0.5), inb & (emf == 0)
                edit_mean, body_mean = float(np.nanmean(res[ins])), float(np.nanmean(res[inb]))
                if cond == 'null':
                    nullstat = (edit_mean, body_mean, float(np.nanstd(res[inb])))
                z = (edit_mean - np.nanmean(res[out])) / np.nanstd(res[out])
                d_edit = (edit_mean - nullstat[0]) / nullstat[2]           # region vs null, in null body-std units
                d_body = (body_mean - nullstat[1]) / nullstat[2]           # whole body vs null (for global perturbations)
                rows.append({'model': name, 'case': c, 'cond': cond, 'edit_mean': edit_mean, 'body_mean': body_mean,
                             'z_within': float(z), 'd_edit_vs_null': float(d_edit), 'd_body_vs_null': float(d_body),
                             'n_edit_patches': int(ins.sum())})
                print(f"{name:30s} {c:18s} {cond:16s} z_within {z:+.2f}  d_edit {d_edit:+.2f}  d_body {d_body:+.2f}", flush=True)
        del model; torch.cuda.empty_cache()
    json.dump(rows, open(f'{HERE}/{A.out}', 'w'), indent=1)
    print(f'\n=== {len(cases)} cases: mean [95% bootstrap CI] of d_edit_vs_null (heart-cube residual vs null) ===')
    rng = np.random.RandomState(0)
    for cond in [x for x in CONDS if x != 'null']:
        line = f'{cond:16s}'
        for name in MODELS:
            v = np.array([r['d_edit_vs_null'] for r in rows if r['model'] == name and r['cond'] == cond])
            bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            line += f"  {TAGS[name]} {v.mean():+.2f} [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}]"
        print(line)
    # paired JEPA-best minus HU-resumed per case
    if A.models:
        return
    for cond in [x for x in CONDS if x != 'null']:
        j = {r['case']: r['d_edit_vs_null'] for r in rows if r['model'] == 'JEPA best (predlr3, resumed)' and r['cond'] == cond}
        h = {r['case']: r['d_edit_vs_null'] for r in rows if r['model'] == 'HU recon (resumed)' and r['cond'] == cond}
        diff = np.array([j[c] - h[c] for c in j if c in h])
        if len(diff):
            bs = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
            print(f'paired JEPA-HU {cond:16s} {diff.mean():+.2f} [{np.percentile(bs, 2.5):+.2f},{np.percentile(bs, 97.5):+.2f}]  JEPA>HU in {(diff > 0).sum()}/{len(diff)} cases')


if __name__ == '__main__':
    main()
