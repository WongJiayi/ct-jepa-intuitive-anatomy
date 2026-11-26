"""E0 (3d_jepa_dino.md): which frozen encoder makes fewer "wrong structure" errors.

Heads are fitted exactly as in probe_v2 (same 500 train patients, same crops/steps), then
the 300 valid volumes are predicted on the 3 mm grid (stride 2) and we record:

confusion rate(k): among voxels with GT = k that are predicted as ANY organ, the fraction
  predicted as an organ != k. GT=k -> background (miss) and GT=background -> k (false
  positive) are counted separately as boundary/miss errors, not as confusion.
vertebrae (C1..S1, ids 26..50 are consecutive along the spine): share of confused voxels
  that went to the +-1 neighbour. ribs (left 92..103, right 104..115): share to the same-side
  +-1 rib, and share to the other side's rib with the same number. paired left/right
  structures: share that went to the contralateral twin.
localization: distance (mm) between predicted and GT centroid per structure and volume;
  seed point = the voxel deepest inside the predicted mask (max EDT); we report whether it
  lies inside the GT structure. Centroids are pulled by confused voxels, so read them
  together with the confusion rate.

  python e0_confusion.py --ckpt runs/v1_rawpre_sr_l03/ckpt_last.pt --out runs/e0/jepa_l03.json
  python e0_confusion.py --random_init --out runs/e0/random.json
"""
import argparse, json, os

import numpy as np
import torch
from scipy import ndimage

from probe_v2 import N_CLASSES, fit_heads, load_model, load_split, predict_volume

TS = {1: 'spleen', 2: 'kidney_right', 3: 'kidney_left', 8: 'adrenal_gland_right', 9: 'adrenal_gland_left',
      10: 'lung_upper_lobe_left', 11: 'lung_lower_lobe_left', 12: 'lung_upper_lobe_right',
      13: 'lung_middle_lobe_right', 14: 'lung_lower_lobe_right', 55: 'subclavian_artery_right',
      56: 'subclavian_artery_left', 57: 'common_carotid_artery_right', 58: 'common_carotid_artery_left',
      59: 'brachiocephalic_vein_left', 60: 'brachiocephalic_vein_right', 69: 'humerus_left', 70: 'humerus_right',
      71: 'scapula_left', 72: 'scapula_right', 73: 'clavicula_left', 74: 'clavicula_right',
      86: 'autochthon_left', 87: 'autochthon_right'}
VERT = list(range(26, 51))                       # S1=26, L5=27 ... T12=32 ... T1=43, C7=44 ... C1=50
THORACIC = list(range(32, 44))                   # T12..T1
RIB_L, RIB_R = list(range(92, 104)), list(range(104, 116))
# contralateral twin; lung lobes: any lobe of the other lung
TWIN = {2: [3], 3: [2], 8: [9], 9: [8], 55: [56], 56: [55], 57: [58], 58: [57], 59: [60], 60: [59],
        69: [70], 70: [69], 71: [72], 72: [71], 73: [74], 74: [73], 86: [87], 87: [86],
        10: [12, 13, 14], 11: [12, 13, 14], 12: [10, 11], 13: [10, 11], 14: [10, 11]}
PAIRED = sorted(TWIN)


def neighbours(k):
    if k in VERT:
        return [j for j in (k - 1, k + 1) if j in VERT], []
    for side, other in ((RIB_L, RIB_R), (RIB_R, RIB_L)):
        if k in side:
            i = side.index(k)
            return [side[j] for j in (i - 1, i + 1) if 0 <= j < 12], [other[i]]
    return [], TWIN.get(k, [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt')
    ap.add_argument('--random_init', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--probe', default='dense_ep', choices=['dense_ep', 'ml_linear'])
    ap.add_argument('--n_train', type=int, default=500)
    ap.add_argument('--n_valid', type=int, default=300)
    ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--min_vox', type=int, default=10, help='structure counts as present with >= this many grid points')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    torch.manual_seed(a.seed)
    model, enc = load_model(a.ckpt, a.random_init)
    train, valid, load, rng = load_split(a.n_train, a.n_valid, a.seed)
    lin, ep, norms = fit_heads(model, enc, train, load, rng, steps=a.steps)

    K = N_CLASSES
    cm = np.zeros((K, K), np.int64)                       # pooled GT x pred on the stride-2 grid
    cent_err = [[] for _ in range(K)]
    seed_in = [[] for _ in range(K)]
    exist = np.zeros((K, 4), np.int64)                    # TP, FN, FP, TN of "structure present"
    for i, n in enumerate(valid):
        ct, body, seg, sp = load(n)
        vox, pred = predict_volume(model, enc, lin, ep, norms, ct, body, sp, stride=2)
        p = pred[a.probe]
        y = seg[vox[:, 0], vox[:, 1], vox[:, 2]].astype(np.int64)
        np.add.at(cm, (y, p), 1)
        g = vox // 2
        shape = tuple(np.array(body.shape) // 2 + 1)
        pv = np.zeros(shape, np.uint8); pv[g[:, 0], g[:, 1], g[:, 2]] = p
        gv = np.zeros(shape, np.uint8); gv[g[:, 0], g[:, 1], g[:, 2]] = y
        mm = 2 * np.asarray(sp)                             # grid spacing in mm
        gc, pc = np.bincount(y, minlength=K), np.bincount(p, minlength=K)
        for k in range(1, K):
            gp, pp = gc[k] >= a.min_vox, pc[k] >= a.min_vox
            exist[k] += [gp and pp, gp and not pp, pp and not gp, not gp and not pp]
            if not (gp and pp):
                continue
            cent_err[k].append(float(np.linalg.norm((g[y == k].mean(0) - g[p == k].mean(0)) * mm)))
            m = pv == k
            sl = ndimage.find_objects(m.astype(np.uint8))[0]
            d = ndimage.distance_transform_edt(m[sl], sampling=mm)
            s = np.unravel_index(d.argmax(), d.shape)
            seed_in[k].append(bool(gv[sl][s] == k))
        if i % 50 == 0:
            print(f'eval {i}/{len(valid)}', flush=True)

    per = {}
    for k in range(1, K):
        fg = cm[k, 1:].sum()                               # GT=k predicted as some organ
        if cm[k].sum() < a.min_vox * 10 or fg == 0:
            continue
        conf = fg - cm[k, k]
        adj, twin = neighbours(k)
        per[k] = {'gt_vox': int(cm[k].sum()), 'fg_pred_vox': int(fg), 'confusion': float(conf / fg),
                  'miss': float(cm[k, 0] / cm[k].sum()), 'false_pos': int(cm[0, k]),
                  'dice': float(2 * cm[k, k] / max(cm[k].sum() + cm[:, k].sum(), 1)),
                  'adjacent_share': float(cm[k, adj].sum() / conf) if conf and adj else None,
                  'twin_share': float(cm[k, twin].sum() / conf) if conf and twin else None,
                  'centroid_mm': float(np.median(cent_err[k])) if cent_err[k] else None,
                  'seed_inside': float(np.mean(seed_in[k])) if seed_in[k] else None,
                  'exist_recall': float(exist[k, 0] / max(exist[k, 0] + exist[k, 1], 1)),
                  'exist_precision': float(exist[k, 0] / max(exist[k, 0] + exist[k, 2], 1))}

    def group(ids):
        ids = [k for k in ids if k in per]
        if not ids:
            return None
        fg = sum(per[k]['fg_pred_vox'] for k in ids)
        conf = sum(per[k]['confusion'] * per[k]['fg_pred_vox'] for k in ids)
        out = {'n_structures': len(ids), 'confusion_pooled': conf / fg,
               'confusion_mean': float(np.mean([per[k]['confusion'] for k in ids])),
               'miss_mean': float(np.mean([per[k]['miss'] for k in ids])),
               'dice_mean': float(np.mean([per[k]['dice'] for k in ids])),
               'centroid_mm_median': float(np.median([per[k]['centroid_mm'] for k in ids if per[k]['centroid_mm'] is not None])),
               'seed_inside_mean': float(np.mean([per[k]['seed_inside'] for k in ids if per[k]['seed_inside'] is not None]))}
        for key in ('adjacent_share', 'twin_share'):
            num = sum(per[k][key] * per[k]['confusion'] * per[k]['fg_pred_vox'] for k in ids if per[k][key] is not None)
            den = sum(per[k]['confusion'] * per[k]['fg_pred_vox'] for k in ids if per[k][key] is not None)
            out[key] = num / den if den else None
        return out

    special = set(VERT) | set(RIB_L) | set(RIB_R) | set(PAIRED)
    res = {'ckpt': a.ckpt, 'random_init': a.random_init, 'probe': a.probe, 'n_train': a.n_train, 'n_valid': len(valid),
           'groups': {'thoracic_vertebrae_T1_T12': group(THORACIC), 'all_vertebrae': group(VERT),
                      'ribs': group(RIB_L + RIB_R), 'paired_LR': group(PAIRED),
                      'other': group([k for k in range(1, K) if k not in special])},
           'per_class': {str(k): v for k, v in per.items()}, 'confusion_matrix': cm.tolist()}
    json.dump(res, open(a.out, 'w'), indent=1)
    for gname, gval in res['groups'].items():
        print(gname, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in (gval or {}).items()}), flush=True)


if __name__ == '__main__':
    main()
