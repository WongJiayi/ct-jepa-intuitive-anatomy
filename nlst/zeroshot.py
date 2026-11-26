"""Zero-shot check of the CT-RATE-trained encoders on NLST LDCT (Zenodo 16792855 subjects), before any NLST training.

  prep      each NIfTI -> the 1.5 mm cache format of the VoE pipeline (same code); seg.npy = nodule label map,
            a 5 mm-radius ball per annotated nodule of that scan, label = nodule index + 1
  residual  masked-patch residual map (e2_residual.residual_map, every patch masked once) per model
  eval
    Z1 domain gap : median body-patch residual on NLST vs the unedited CT-RATE VoE scans (same model, same code)
    Z2 nodules    : per scan, AUROC of nodule patches vs the other lung patches; hit@k = a nodule patch among the
                    k highest-residual lung patches
    Z3 malignancy : per nodule, mean residual of its patches relative to the scan's lung-patch median; AUROC cancer vs benign

  python nlst/zeroshot.py prep [workers]
  python nlst/zeroshot.py residual <tag> <ckpt> <shard> <n_shards>
  python nlst/zeroshot.py eval <tag> [<tag> ...]
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), *(['..'] * 1)))
import paths as P
import csv, glob, json, os, sys
from collections import defaultdict
from multiprocessing import Pool
import numpy as np, nibabel as nib
import torch
import torch.nn.functional as F
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'data'))
from preprocess_ctrate import MARGIN, TARGET, body_mask, center_index
import e2_residual as E

D = os.path.join(P.DATA, 'nlst_zenodo16792855')
NII, PREP = f'{D}/nifti', f'{D}/zs_prep'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'zeroshot')
VOE = os.path.join(P.CACHE, 'voe_pilot2')
R_MM = 5.0


def nodules():
    by = defaultdict(list)                                  # scan name -> [(nodule key, i, j, k, cancer)]
    for r in csv.DictReader(open(f'{D}/nodule_location_globAttCRNN.csv')):
        suf = r['ID_nodule'].split('_', 2)[2] if r['ID_nodule'].count('_') >= 2 else '1'
        by[f"{r['PatientID']}_{r['Time']}"].append((suf, int(r['i']), int(r['j']), int(r['k']), int(r['Cancer'])))
    return by


def prep_one(args):
    name, nods = args
    d = f'{PREP}/{name}'
    if os.path.exists(f'{d}/meta.json'):
        return name
    img = nib.load(f'{NII}/{name}.nii.gz')
    zooms = np.array(img.header.get_zooms()[:3])
    lab = np.zeros(img.shape, np.uint8)
    xx, yy, zz = np.ogrid[:img.shape[0], :img.shape[1], :img.shape[2]]
    for n, (suf, i, j, k, c) in enumerate(nods):            # a[i, j, k]: i column, j row, k slice (checked on 150 nodules)
        ball = ((xx - i) * zooms[0]) ** 2 + ((yy - j) * zooms[1]) ** 2 + ((zz - k) * zooms[2]) ** 2 <= R_MM ** 2
        lab[ball] = n + 1
    os.makedirs(d, exist_ok=True)
    mpath = f'{d}/nodules.nii.gz'
    nib.save(nib.Nifti1Image(lab, img.affine), mpath)
    # --- same resampling as voe/run_surprise.prep ---
    img = nib.as_closest_canonical(img); msk = nib.as_closest_canonical(nib.load(mpath))
    sp = np.array(img.header.get_zooms()[:3], dtype=np.float64)
    ct = np.ascontiguousarray(np.asarray(img.dataobj, dtype=np.int16))
    src = np.array(ct.shape); dst = np.maximum(np.round(src * sp / TARGET).astype(np.int64), 1)
    x = torch.from_numpy(ct).float()[None, None]
    kk = [max(1, int(TARGET // s)) for s in sp]
    if max(kk) > 1:
        x = F.avg_pool3d(x, kernel_size=kk, stride=kk)
    ct = F.interpolate(x, size=tuple(dst.tolist()), mode='trilinear', align_corners=False)[0, 0].round().clamp(-1024, 3071).numpy().astype(np.int16)
    ix, iy, iz = (center_index(s, t) for s, t in zip(src, dst))
    em = np.asarray(msk.dataobj, dtype=np.uint8)[np.ix_(ix, iy, iz)]
    body = body_mask(ct)
    nz = np.argwhere(body); lo = np.maximum(nz.min(0) - MARGIN, 0); hi = np.minimum(nz.max(0) + 1 + MARGIN, dst)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    np.save(f'{d}/ct.npy', ct[sl]); np.save(f'{d}/seg.npy', em[sl]); np.save(f'{d}/body.npy', body[sl].astype(np.uint8))
    json.dump({'spacing': (sp * src / dst).tolist(), 'shape': list(ct[sl].shape),
               'nodules': [{'label': n + 1, 'key': s_, 'cancer': c_} for n, (s_, _, _, _, c_) in enumerate(nods)]},
              open(f'{d}/meta.json', 'w'))
    return name


def residual(tag, ck, shard, n_shards):
    names = sorted(os.listdir(PREP))
    sub = os.path.join(OUT, 'subset_p4.txt')
    if tag.startswith('p4') and os.path.exists(sub):            # 6 mm models: fixed random 300 scans (inference is ~8x slower)
        keep = set(open(sub).read().split()); names = [n for n in names if n in keep]
    names = names[shard::n_shards]
    model = None
    for k, n in enumerate(names):
        d = f'{PREP}/{n}'; out = f'{d}/res_{tag}.npy'
        if os.path.exists(out) or not os.path.exists(f'{d}/meta.json'):
            continue
        if model is None:
            model, _ = E.load_model(ck)
        tab, ct, body = E.patch_table(d, model.patch)        # pad to the model's patch grid (eval uses the same)
        res = E.residual_map(model, model.enc, ct, body, json.load(open(f'{d}/meta.json'))['spacing'], 64, None)
        np.save(out, res)
        if (k + 1) % 25 == 0:
            print(f'{tag} shard {shard}: {k + 1}/{len(names)}', flush=True)
    print(f'{tag} shard {shard} done', flush=True)


def span(b, ax):
    return np.maximum.accumulate(b, axis=ax) & np.flip(np.maximum.accumulate(np.flip(b, ax), axis=ax), ax)


def patch_info(d, P=8):
    """per patch: body fraction, lung fraction, nodule label with the largest coverage (0 = none)."""
    tab, ct, body = E.patch_table(d, P)
    g = [s // P for s in ct.shape]
    blk = lambda a: a.reshape(g[0], P, g[1], P, g[2], P)
    b = body > 0
    hull = span(b, 0) & span(b, 1)                          # RAS arrays: axis 2 is cranio-caudal, hull per axial slice
    lung = (ct < -400) & hull
    lab, n = ndimage.label(lung)
    if n:
        keep = np.argsort(ndimage.sum(lung, lab, range(1, n + 1)))[::-1][:2] + 1
        lung = np.isin(lab, keep)
    seg = E.pad_to(np.load(f'{d}/seg.npy'), ct.shape, 0)
    labs = [int(x) for x in np.unique(seg) if x > 0]
    cov = np.stack([blk(seg == l).mean((1, 3, 5)) for l in labs], -1) if labs else np.zeros(g + [0])
    nod = np.where(cov.max(-1) > 0, np.array(labs)[cov.argmax(-1)], 0) if labs else np.zeros(g, int)
    return tab['body_frac'], blk(E.pad_to(lung, ct.shape, False)).mean((1, 3, 5)), nod


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


def evaluate(tags):
    os.makedirs(OUT, exist_ok=True)
    names = sorted(n for n in os.listdir(PREP) if all(os.path.exists(f'{PREP}/{n}/res_{t}.npy') for t in tags))
    per_scan, per_nod = defaultdict(list), defaultdict(list)
    for n in names:
        d = f'{PREP}/{n}'; meta = json.load(open(f'{d}/meta.json'))
        info = {}                                           # patch size -> patch tables (models may differ in patch size)
        for t in tags:
            res = np.load(f'{d}/res_{t}.npy')
            P = 4 if t.startswith('p4') else 8                  # tags of the 6 mm-patch models start with p4
            if P not in info:
                info[P] = patch_info(d, P)
            bf, lf, nod = info[P]
            lungp = (bf > 0.5) & (lf > 0.3)
            ok = np.isfinite(res)
            L = lungp & ok & (nod == 0); Nd = lungp & ok & (nod > 0) | ((nod > 0) & ok & (bf > 0.5))
            body_med = float(np.median(res[(bf > 0.5) & ok]))
            row = {'scan': n, 'body_median': body_med}
            if Nd.any() and L.sum() > 10:
                row['auroc'] = auc(res[Nd], res[L])
                order = np.argsort(res[lungp & ok])[::-1]
                isnod = (nod[lungp & ok] > 0)[order]
                for k in (1, 5, 10):
                    row[f'hit{k}'] = bool(isnod[:k].any())
                row['rand_hit10'] = min(1.0, 10 * isnod.mean())
                ref = float(np.median(res[L]))
                for m in meta['nodules']:
                    sel = (nod == m['label']) & ok
                    if sel.any():
                        per_nod[t].append({'scan': n, 'key': m['key'], 'cancer': m['cancer'],
                                           'rel': float(np.log(res[sel].mean() / ref))})
            per_scan[t].append(row)
    ref = {}
    for t in tags:                                          # CT-RATE reference: unedited VoE scans, same tag
        v = [float(np.median(np.load(f)[np.isfinite(np.load(f))])) for f in glob.glob(f'{VOE}/*/prep_null/res_{t}.npy')]
        ref[t] = float(np.median(v)) if v else None
    json.dump({'per_scan': per_scan, 'per_nodule': per_nod, 'ctrate_ref_body_median': ref}, open(f'{OUT}/results.json', 'w'))
    for t in tags:
        S = per_scan[t]; A = [r for r in S if 'auroc' in r]; Nn = per_nod[t]
        print(f'\n=== {t}: {len(S)} scans ===')
        print(f'Z1 body-patch residual median: NLST {np.median([r["body_median"] for r in S]):.4f}  vs CT-RATE {ref[t]}')
        print(f'Z2 nodule vs lung patches: AUROC mean {np.mean([r["auroc"] for r in A]):.3f} (median {np.median([r["auroc"] for r in A]):.3f}, '
              f'{len(A)} scans); hit@1 {np.mean([r["hit1"] for r in A]):.2f}  hit@5 {np.mean([r["hit5"] for r in A]):.2f}  '
              f'hit@10 {np.mean([r["hit10"] for r in A]):.2f}  (random hit@10 ~{np.mean([r["rand_hit10"] for r in A]):.2f})')
        c = [x['rel'] for x in Nn if x['cancer']]; b = [x['rel'] for x in Nn if not x['cancer']]
        print(f'Z3 nodule surprise, cancer vs benign: AUROC {auc(c, b):.3f}  ({len(c)} cancer / {len(b)} benign nodule-scans)')


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prep':
        nw = int(sys.argv[2]) if len(sys.argv) > 2 else 24
        by = nodules(); names = sorted(n[:-7] for n in os.listdir(NII) if n.endswith('.nii.gz'))
        os.makedirs(PREP, exist_ok=True)
        with Pool(nw) as p:
            for k, _ in enumerate(p.imap_unordered(prep_one, [(n, by[n]) for n in names])):
                if (k + 1) % 100 == 0:
                    print(f'prep {k + 1}/{len(names)}', flush=True)
        print('prep done', flush=True)
    elif cmd == 'residual':
        residual(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == 'eval':
        evaluate(sys.argv[2:])
