"""PatchCore diagnostic: does the kNN distance, not the representation, hide the JEPA-vs-HU difference?
Same memory bank (baselines/feats.py bank.npy) and 300 CT-RATE valid scans; variants of the patch distance:
  l2        as in feats.py (all three layers concatenated, raw L2)
  first / mid / last   one layer only (L2)                  [ViT only]
  cos       each layer L2-normalised, then concatenated (cosine per layer)
  white     PCA-whitened on the bank (top 256 components, unit variance), L2
  whitecos  whitened, then cosine
Maps -> ctrate_valid_res/pcd_<fx>_<variant>; evaluation with baselines/eval_bl.py's CT-RATE protocol.
  python baselines/pc_diag.py <extractor>        python baselines/pc_diag.py eval
"""
import os, sys
import numpy as np
import torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import feats as B

VARS_VIT = ['l2', 'first', 'mid', 'last', 'cos', 'white', 'whitecos']
VARS_WRN = ['l2', 'cos', 'white', 'whitecos']
FXS = ['sc_s_jepa', 'sc_s_hu', 'sc_b_jepa', 'sc_b_hu', 'wrn']


def transforms(fx, bank):
    """variant -> function mapping (N, D) float features to the space the L2 distance is taken in."""
    D = bank.shape[1]
    parts = [slice(0, 512), slice(512, D)] if fx == 'wrn' else [slice(i * D // 3, (i + 1) * D // 3) for i in range(3)]
    cos = lambda x: torch.cat([F.normalize(x[:, p], dim=1) for p in parts], 1) / len(parts) ** 0.5
    mu = bank.mean(0); ev, V = torch.linalg.eigh(torch.cov((bank - mu).T))
    W = V[:, -256:] / ev[-256:].clamp_min(1e-6).sqrt()
    white = lambda x: (x - mu) @ W
    T = {'l2': lambda x: x, 'cos': cos, 'white': white, 'whitecos': lambda x: F.normalize(white(x), dim=1)}
    if fx != 'wrn':
        for name, p in zip(('first', 'mid', 'last'), parts):
            T[name] = (lambda p: lambda x: x[:, p])(p)
    return T


def nn_dist(q, bank_t, bn):
    d = torch.empty(len(q), device='cuda')
    for c in range(0, len(q), 4096):
        qc = q[c:c + 4096]
        d[c:c + 4096] = ((qc ** 2).sum(1)[:, None] - 2 * qc @ bank_t.T + bn[None]).min(1).values.clamp_min(0).sqrt()
    return d


def run(fx):
    ext = B.WRNFeat() if fx == 'wrn' else B.ViTFeat(fx)
    bank = torch.from_numpy(np.load(f'{B.OUT}/{fx}/bank.npy')).cuda().float()
    T = transforms(fx, bank)
    BT = {v: T[v](bank) for v in T}; BN = {v: (b ** 2).sum(1) for v, b in BT.items()}
    for v in T:
        os.makedirs(f'{B.CTRATE_RES}/pcd_{fx}_{v}', exist_ok=True)
    names = sorted(os.listdir(B.CTRATE_VALID))
    for i, n in enumerate(names):
        if all(os.path.exists(f'{B.CTRATE_RES}/pcd_{fx}_{v}/{n}.npy') for v in T):
            continue
        tab, ct, body = B.E.patch_table(f'{B.CTRATE_VALID}/{n}', B.P); bf, _ = B.masks(tab)
        f = ext(ct, body); q = f.reshape(-1, f.shape[-1]).float()
        for v in T:
            m = nn_dist(T[v](q), BT[v], BN[v]).reshape(f.shape[:3]).cpu().numpy().astype(np.float32); m[~bf] = np.nan
            np.save(f'{B.CTRATE_RES}/pcd_{fx}_{v}/{n}.npy', m)
        if i % 50 == 0:
            print(fx, i, flush=True)
    print(fx, 'done', flush=True)


def evaluate():
    import eval_bl as E
    E.MAPS = ['sc_s_jepa', 'sc_s_hu', 'sc_b_jepa', 'sc_b_hu'] + [f'pcd_{fx}_{v}' for fx in FXS for v in (VARS_WRN if fx == 'wrn' else VARS_VIT)]
    E.SEMI_FX = []; E.OUTD = f'{E.ROOT}/runs/baselines/pc_diag'; os.makedirs(E.OUTD, exist_ok=True)
    E.ctrate()


if __name__ == '__main__':
    evaluate() if sys.argv[1] == 'eval' else run(sys.argv[1])
