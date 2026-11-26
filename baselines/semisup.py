"""Semi-supervised abnormality probe on frozen pooled features (baselines/feats.py): the 2000 all-normal CT-RATE train
scans + k labelled abnormal train scans (any of the 18 labels), k in {10, 50, 100, 1000}, 10 random draws of the
positives per k. Standardised features, L2 logistic regression with C picked by 3-fold CV on the training set only.
Applied unchanged to the 300 CT-RATE valid scans and to NLST (zero-shot transfer).
Writes per draw the decision scores; baselines/eval_bl.py averages within-draw ranks over the draws.
  python baselines/semisup.py <extractor> [...]
"""
import json, os, sys, warnings
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feats import OUT
KS, DRAWS = (10, 50, 100, 1000), 10
warnings.filterwarnings('ignore')


def run(fx):
    d = f'{OUT}/{fx}'
    L = {s: np.load(f'{d}/{s}_pooled.npz') for s in ('neg', 'pos', 'ctrate', 'nlst') if os.path.exists(f'{d}/{s}_pooled.npz')}
    Xn, Xp = L['neg']['X'], L['pos']['X']
    res = {'ctrate_names': L['ctrate']['names'].tolist(), 'nlst_names': L['nlst']['names'].tolist() if 'nlst' in L else []}
    for k in KS:
        rng = np.random.RandomState(k)
        for r in range(DRAWS if k < len(Xp) else 1):
            ip = rng.choice(len(Xp), k, replace=False)
            X = np.concatenate([Xn, Xp[ip]]); y = np.r_[np.zeros(len(Xn)), np.ones(k)]
            sc = StandardScaler().fit(X); pca = PCA(256, random_state=0).fit(sc.transform(X))
            f = lambda Z: pca.transform(sc.transform(Z))
            clf = LogisticRegressionCV(Cs=[1e-3, 1e-2, 1e-1, 1], cv=3, scoring='roc_auc', class_weight='balanced',
                                       max_iter=3000).fit(f(X), y)
            for s in ('ctrate', 'nlst'):
                if s in L:
                    res.setdefault(f'{s}_k{k}', []).append(clf.decision_function(f(L[s]['X'])).tolist())
        print(fx, k, 'done', flush=True)
    json.dump(res, open(f'{d}/semisup.json', 'w'))


if __name__ == '__main__':
    for fx in sys.argv[1:]:
        run(fx)
