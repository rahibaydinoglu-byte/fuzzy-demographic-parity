"""Recent (2021-2024) in-processing fairness baselines on the same MLP backbone and protocol as DNN+FDP.
Usage: python recent.py DATASET SEED [SEED ...] -> results/recent_DATASET_SEED.csv

Methods (all add lam * penalty to the cross-entropy; Adam lr 1e-3, <=100 epochs, early stopping on the validation
objective with patience 10, exactly as train_torch in models.py):
  fairret-norm  Buyl, Defrance & De Bie (ICLR 2024), fairret package: NormLoss(PositiveRate) with the SOFT sensitive
                features sens = [mu, 1 - mu] (the fuzzy group as a soft feature, as allowed by fairret).
  fairret-kl    same, KLProjectionLoss(PositiveRate).
  GDP           Jiang et al. (ICLR 2022), generalized demographic parity with soft-group (kernel) estimation on the
                underlying continuous attribute (age) when the group is fuzzy, otherwise on the crisp group s.
  DiffDP        gap regularisation |E[p|s=1]-E[p|s=0]| on the crisp group (a baseline in Chuang & Mroueh, ICLR 2021; FFB, ICLR 2024).
  HSIC          HSIC(p, mu) with Gaussian kernels (Li et al., Pattern Recognit. 2022; FFB implementation, MIT licence), on the
                fuzzy membership mu.
The unconstrained DNN (lam = 0) is shared with run.py (method 'DNN' in results/main_*.csv)."""
import sys, os, json, time, warnings, numpy as np, pandas as pd, torch
import torch.nn.functional as F
from data import LOADERS, split_and_encode
from models import MLP, predict
from run import metrics
warnings.filterwarnings('ignore'); torch.set_num_threads(1)
OUT = os.path.join(os.path.dirname(__file__), '..', 'results'); os.makedirs(OUT, exist_ok=True)

GRIDS = {'fairret-norm': [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3], 'fairret-kl': [0.03, 0.1, 0.3, 1, 3, 10, 30],
         'GDP': [0.01, 0.03, 0.1, 0.3, 1, 3, 10], 'DiffDP': [0.01, 0.03, 0.1, 0.3, 1, 3, 10],
         'HSIC': [0.3, 1, 3, 10, 30, 100, 300]}   # 7-point log grids set on the validation data of split 0 (pilot)

def gdp_penalty(p, t, bw):
    """Generalized demographic parity (Jiang et al. 2022), soft-group estimate in a mini-batch:
    mean_i |m(t_i) - mean(p)|, m(t_i) = sum_j K(t_i,t_j) p_j / sum_j K(t_i,t_j), Gaussian kernel of bandwidth bw."""
    K = torch.exp(-((t[:, None] - t[None, :]) ** 2) / (2 * bw ** 2))
    m = (K @ p) / K.sum(1)
    return (m - p.mean()).abs().mean()

def diffdp(p, s):
    a, b = p[s == 1], p[s == 0]
    if len(a) == 0 or len(b) == 0: return p.sum() * 0
    return (a.mean() - b.mean()).abs()

def hsic(p, mu, sx=1.0, sy=1.0):
    """FFB HSIC (MIT licence, github.com/ahxt/fair_fairness_benchmark, src/loss.py), CPU version."""
    x, y = p[:, None], mu[:, None]; m = len(p)
    K = torch.exp(-torch.cdist(x, x) ** 2 / sx); L = torch.exp(-torch.cdist(y, y) ** 2 / sy)
    Kc = K - K.mean(0, keepdim=True) - K.mean(1, keepdim=True) + K.mean()     # H K H in O(m^2)
    return (Kc * L).sum() / (m - 1) ** 2                                         # = trace(L H K H)/(m-1)^2

def make_penalty(method):
    if method.startswith('fairret'):
        from fairret.statistic import PositiveRate
        from fairret.loss import NormLoss, KLProjectionLoss
        f = NormLoss(PositiveRate()) if method == 'fairret-norm' else KLProjectionLoss(PositiveRate())
        return lambda p, s, mu, t: f(p[:, None], torch.stack([mu, 1 - mu], 1), pred_as_logit=False)
    if method == 'GDP': return lambda p, s, mu, t: gdp_penalty(p, t, 0.5)     # t standardised -> bandwidth 0.5 s.d.
    if method == 'DiffDP': return lambda p, s, mu, t: diffdp(p, s)
    if method == 'HSIC': return lambda p, s, mu, t: hsic(p, mu)
    raise ValueError(method)

def train(model, pen, lam, tr, va, batch, seed, lr=1e-3, epochs=100, patience=10):
    torch.manual_seed(seed); np.random.seed(seed)
    T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    Xtr, ytr, str_, mutr, ttr = map(T, tr); Xva, yva, sva, muva, tva = map(T, va)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    def obj(X, y, s, mu, t):
        p = model(X).clamp(1e-6, 1 - 1e-6)
        return F.binary_cross_entropy(p, y) + lam * pen(p, s, mu, t)
    best, state, bad, n = np.inf, None, 0, len(ytr); t0 = time.time()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if len(idx) < 8: continue
            opt.zero_grad(); obj(Xtr[idx], ytr[idx], str_[idx], mutr[idx], ttr[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():                         # validation objective in batches (kernel penalties are O(m^2))
            vb = batch; v = np.mean([float(obj(Xva[i:i + vb], yva[i:i + vb], sva[i:i + vb], muva[i:i + vb], tva[i:i + vb]))
                                    for i in range(0, len(yva), vb)])
        if v < best - 1e-5: best, bad, state = v, 0, {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    model.load_state_dict(state); model.eval()
    return dict(epochs=ep + 1, train_time=time.time() - t0)

def main(name, seeds, methods=None):
    X, y, s, mu, z, groups, meta = LOADERS[name]()
    max_train = 60000 if name == 'CensusKDD' else None
    t_all = (z if (meta['fuzzy'] and z is not None) else s).astype(float)      # GDP variable
    for seed in seeds:
        fn = f'{OUT}/recent_{name}_{seed}.csv'
        if os.path.exists(fn): continue
        sp, cols = split_and_encode(X, y, s, mu, groups, seed, max_train=max_train)
        parts = {k: sp[k] for k in ('tr', 'va', 'te')}
        tr_idx = parts['tr'][4]; tm, ts = t_all[tr_idx].mean(), t_all[tr_idx].std() or 1.0
        def pack(k):
            Xk, yk, sk, muk, ik = parts[k]; return (Xk, yk, sk, muk, (t_all[ik] - tm) / ts)
        tr, va, te = pack('tr'), pack('va'), pack('te')
        d = tr[0].shape[1]; batch = 64 if len(tr[1]) < 5000 else (256 if len(tr[1]) < 20000 else 1024); rows = []
        for method in (methods or GRIDS):
            pen = make_penalty(method)
            for lam in GRIDS[method]:
                m = MLP(d, seed=seed); info = train(m, pen, lam, tr, va, batch, seed)
                pva, pte = predict(m, va[0]), predict(m, te[0])
                r = dict(dataset=name, seed=seed, method=method, cfg=json.dumps({'lam': lam}))
                r.update(metrics(pva, va[1], va[2], va[3], 'va_')); r.update(metrics(pte, te[1], te[2], te[3], 'te_')); r.update(info)
                rows.append(r)
        pd.DataFrame(rows).to_csv(fn, index=False)
        print(name, seed, 'done', flush=True)

if __name__ == '__main__':
    main(sys.argv[1], [int(a) for a in sys.argv[2:]])
