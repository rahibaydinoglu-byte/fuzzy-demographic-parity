"""Further Folktables replications (2018 1-Year; Ding et al. 2021): ACSIncome for New York and Texas (sex) and
ACSEmployment for California (sex and the fuzzy group young), plus a mixture of experts with a linear softmax gate
(unconstrained, rule-local penalty lambda = 100, total penalty lambda = 10) on these and on ACSIncome California
(option --moe-only for datasets whose FairTSK runs are in results/r11_*). Same protocol as Census-KDD (60,000/20,000/20,000 instances per split).
Per split, FairTSK (L = 16) is trained as
  U        unconstrained;  U2  unconstrained with another initialisation and mini-batch order (seed + 1000)
  RL30, RL rule-local penalty, lambda = 30 and 100
  T, S, RW total penalty (lambda in {3, 10, 30}), share penalty (lambda = 10), split-share penalty (lambda in {3, 10, 30})
For every model (test data): decision metrics, R, W, compensation C, E = |R|+|W|-|Delta|, C_RW; agreement with U
(score correlation, mean |score difference|, share of changed decisions overall and per group); and the cell-weighted
within-cell decision gap on 16 k-means cells fitted on training inputs.
Writes results/r13_{dataset}_{seed}.csv."""
import sys, os, json, numpy as np, pandas as pd, torch
from sklearn.cluster import KMeans
from data import LOADERS, split_and_encode
from models import ZadehNet, train_torch, rule_terms
from round8 import MoE, train_moe
from run import metrics
torch.set_num_threads(1)
R = os.path.join(os.path.dirname(__file__), '..', 'results')
def parts(m, X):
    with torch.no_grad():
        P, W, G = [torch.cat(t) for t in zip(*[m(torch.as_tensor(X[i:i + 4096]), return_parts=True) for i in range(0, len(X), 4096)])]
    return P, W, G
def comp(mu, W, G, P):
    ro, wi, mG, mN, rG, rN = rule_terms(torch.as_tensor(mu, dtype=torch.float32), W, G)
    rho = (mG - mN) * ((rG + rN) / 2 - P.mean()); om = (mG + mN) / 2 * (rG - rN); s = rho + om; d = float(s.sum())
    return dict(routing=float(ro.sum()), within=float(wi.sum()), C=float(s.abs().sum()) - abs(d),
                E=abs(float(ro.sum())) + abs(float(wi.sum())) - abs(d), C_RW=float(rho.abs().sum() + om.abs().sum()) - abs(d))
def gap(dec, mu):
    a, b = mu.sum(), (1 - mu).sum()
    return np.nan if a < 1 or b < 1 else float((mu * dec).sum() / a - ((1 - mu) * dec).sum() / b)
def subgroup(dec, mu, lab, K):
    rows = []
    for k in range(K):
        idx = lab == k; g = gap(dec[idx], mu[idx])
        if not np.isnan(g): rows.append((idx.mean(), abs(g)))
    c = np.array(rows); return dict(sub_mean=float((c[:, 0] * c[:, 1]).sum() / c[:, 0].sum()), sub_gamma=float((c[:, 0] * c[:, 1]).max()))
CONF = [('U', 'total', 0, 0.1, 0), ('U2', 'total', 0, 0.1, 1000), ('RL30', 'rule', 30, 0.1, 0), ('RL', 'rule', 100, 0.1, 0)] + \
       [(f'T{l}', 'total', l, 0.1, 0) for l in (3, 10, 30)] + [('S10', 'share', 10, 0.1, 0)] + [(f'RW{l}', 'split', l, 0.1, 0) for l in (3, 10, 30)]
MOE = [('MoE-U', 'total', 0), ('MoE-RL', 'rule', 100), ('MoE-T10', 'total', 10)]
def main(name, seeds, moe_only=False):
    X, y, s, mu, z, groups, meta = LOADERS[name]()
    for seed in seeds:
        fn = f'{R}/r13_{name}_{seed}.csv'
        if os.path.exists(fn): continue
        sp, _ = split_and_encode(X, y, s, mu, groups, seed, max_train=60000)
        (Xtr, ytr, _, mutr, _), (Xva, yva, sva, muva, _), (Xte, yte, ste, mute, _) = sp['tr'], sp['va'], sp['te']
        d = Xtr.shape[1]; batch = 64 if len(ytr) < 5000 else (256 if len(ytr) < 20000 else 1024)
        K = 16; km = KMeans(K, n_init=4, random_state=seed).fit(Xtr[np.random.default_rng(seed).choice(len(Xtr), min(20000, len(Xtr)), replace=False)])
        lab = km.predict(Xte); rows = []; ref = None
        jobs = ([] if moe_only else [('tsk',) + c for c in CONF]) + [('moe', t, f, l, 0.1, 0) for t, f, l in MOE]
        for kind, tag, fair, lam, lb, off in jobs:
            sd = seed + off; init = Xtr[np.random.default_rng(sd).choice(len(Xtr), min(5000, len(Xtr)), replace=False)]
            if kind == 'tsk':
                m = ZadehNet(d, L=16, Xinit=init, seed=sd)
                train_torch(m, Xtr, ytr, mutr, Xva, yva, muva, lam_f=lam, fair=fair, lr=1e-2, lam_g=0.01, lam_a=1e-2, lam_b=lb, batch=batch, seed=sd)
            else:
                m = MoE(d, seed=sd); train_moe(m, Xtr, ytr, mutr, Xva, yva, muva, lam, fair, batch, sd)
            P, W, G = parts(m, Xte); p = P.numpy(); dec = (p >= 0.5).astype(float)
            Pv, _, _ = parts(m, Xva)
            r = dict(dataset=name, seed=seed, model=tag, fair=fair, lam=lam, lam_b=lb)
            r.update(metrics(p, yte, ste, mute, 'te_')); r.update(metrics(Pv.numpy(), yva, sva, muva, 'va_')); r.update(comp(mute, W, G, P))
            r.update(subgroup(dec, mute, lab, K))
            if ref is None or tag == 'MoE-U': ref = (p, dec)
            r.update(corr_U=float(np.corrcoef(p, ref[0])[0, 1]), mad_U=float(np.abs(p - ref[0]).mean()), flip_U=float((dec != ref[1]).mean()),
                     flip_U_G=float((mute * (dec != ref[1])).sum() / mute.sum()), flip_U_N=float(((1 - mute) * (dec != ref[1])).sum() / (1 - mute).sum()),
                     dscore_G=float((mute * (p - ref[0])).sum() / mute.sum()), dscore_N=float(((1 - mute) * (p - ref[0])).sum() / (1 - mute).sum()))
            rows.append(r); pd.DataFrame(rows).to_csv(fn + '.part', index=False)
        os.replace(fn + '.part', fn); print(name, seed, 'done', flush=True)
if __name__ == '__main__':
    args = [a for a in sys.argv[2:] if a != '--moe-only']
    main(sys.argv[1], [int(a) for a in args], moe_only='--moe-only' in sys.argv)
