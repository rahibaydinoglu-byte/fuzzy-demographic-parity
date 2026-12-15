"""Robustness of the agreement, subgroup and compensation analyses (Adult, Adult with young, COMPAS; 10 splits).
Per split, FairTSK (L = 16) is trained as U (unconstrained), U2 (other seed), RL (rule-local, lambda = 100),
T10/T30 (total penalty), RW10/RW30 (split-share penalty), and U and RL with softmax temperature tau in {0.5, 2}.
For every model (test data): R, W, gap, FDP, compensation C, E, C_RW; agreement with U; decision-level gap and
agreement at thresholds t in {0.3, ..., 0.7}; within-cell decision gap (cell-weighted mean and maximum) on k-means
partitions with 8, 16, 32 and 64 cells and on predefined intersectional subgroups (Adult: race x age band; Adult with
young: sex x race; COMPAS: sex x age band); smallest rule coverage per group and the implied expected number of group
members per rule in a mini-batch. Writes results/r12_{dataset}_{seed}.csv."""
import sys, os, numpy as np, pandas as pd, torch
from sklearn.cluster import KMeans
from data import LOADERS, split_and_encode
from models import ZadehNet, train_torch, rule_terms
from run import metrics
torch.set_num_threads(1)
R = os.path.join(os.path.dirname(__file__), '..', 'results')
TH = (0.3, 0.4, 0.5, 0.6, 0.7); KS = (8, 16, 32, 64)
CONF = [('U', 'total', 0, 1.0, 0), ('U2', 'total', 0, 1.0, 1000), ('RL', 'rule', 100, 1.0, 0), ('T10', 'total', 10, 1.0, 0), ('T30', 'total', 30, 1.0, 0),
        ('RW10', 'split', 10, 1.0, 0), ('RW30', 'split', 30, 1.0, 0), ('U_t0.5', 'total', 0, 0.5, 0), ('RL_t0.5', 'rule', 100, 0.5, 0),
        ('U_t2', 'total', 0, 2.0, 0), ('RL_t2', 'rule', 100, 2.0, 0)]
def parts(m, X):
    with torch.no_grad():
        P, W, G = [torch.cat(t) for t in zip(*[m(torch.as_tensor(X[i:i + 4096]), return_parts=True) for i in range(0, len(X), 4096)])]
    return P, W, G
def comp(mu, W, G, P):
    ro, wi, mG, mN, rG, rN = rule_terms(torch.as_tensor(mu, dtype=torch.float32), W, G)
    rho = (mG - mN) * ((rG + rN) / 2 - P.mean()); om = (mG + mN) / 2 * (rG - rN); s = rho + om; d = float(s.sum())
    return dict(routing=float(ro.sum()), within=float(wi.sum()), C=float(s.abs().sum()) - abs(d),
                E=abs(float(ro.sum())) + abs(float(wi.sum())) - abs(d), C_RW=float(rho.abs().sum() + om.abs().sum()) - abs(d),
                min_mG=float(mG.min()), min_mN=float(mN.min()))
def gap(dec, mu):
    a, b = mu.sum(), (1 - mu).sum()
    return np.nan if a < 1 or b < 1 else float((mu * dec).sum() / a - ((1 - mu) * dec).sum() / b)
def cells(dec, mu, lab):
    rows = []
    for k in np.unique(lab):
        idx = lab == k; g = gap(dec[idx], mu[idx])
        if not np.isnan(g): rows.append((idx.mean(), abs(g)))
    c = np.array(rows); return float((c[:, 0] * c[:, 1]).sum() / c[:, 0].sum()), float((c[:, 0] * c[:, 1]).max())
def inter(name):
    if name == 'Adult':
        X, *_ = LOADERS['Adult'](); return ((X.race != 'White').astype(int) * 3 + np.digitize(X.age, [30.5, 50.5])).values
    if name == 'AdultAge':
        X, y, s, *_ = LOADERS['Adult'](); return (s * 2 + (X.race != 'White').astype(int)).values
    X, *_ = LOADERS['COMPAS'](); return ((X.sex == 'Female').astype(int) * 3 + np.digitize(X.age, [24.5, 45.5])).values
def main(name, seeds):
    X, y, s, mu, z, groups, meta = LOADERS[name](); IG = inter(name)
    for seed in seeds:
        fn = f'{R}/r12_{name}_{seed}.csv'
        if os.path.exists(fn): continue
        sp, _ = split_and_encode(X, y, s, mu, groups, seed)
        (Xtr, ytr, _, mutr, _), (Xva, yva, sva, muva, _), (Xte, yte, ste, mute, ite) = sp['tr'], sp['va'], sp['te']
        d = Xtr.shape[1]; batch = 64 if len(ytr) < 5000 else (256 if len(ytr) < 20000 else 1024)
        sub = Xtr[np.random.default_rng(seed).choice(len(Xtr), min(20000, len(Xtr)), replace=False)]
        labs = {K: KMeans(K, n_init=4, random_state=seed).fit(sub).predict(Xte) for K in KS}; ig = IG[ite]
        rows = []; ref = None; piG = float(mutr.mean())
        for tag, fair, lam, tau, off in CONF:
            sd = seed + off; init = Xtr[np.random.default_rng(sd).choice(len(Xtr), min(5000, len(Xtr)), replace=False)]
            m = ZadehNet(d, L=16, tau=tau, Xinit=init, seed=sd)
            train_torch(m, Xtr, ytr, mutr, Xva, yva, muva, lam_f=lam, fair=fair, lr=1e-2, lam_g=0.01, lam_a=1e-2, lam_b=0.1, batch=batch, seed=sd)
            P, W, G = parts(m, Xte); p = P.numpy(); dec = (p >= 0.5).astype(float)
            r = dict(dataset=name, seed=seed, model=tag, fair=fair, lam=lam, tau=tau)
            r.update(metrics(p, yte, ste, mute, 'te_')); r.update(comp(mute, W, G, P))
            r['min_batch_members'] = batch * min(piG * r['min_mG'], (1 - piG) * r['min_mN'])
            if ref is None: ref = p
            r.update(corr_U=float(np.corrcoef(p, ref)[0, 1]), flip_U=float(((p >= 0.5) != (ref >= 0.5)).mean()))
            for t in TH:
                dt = (p >= t).astype(float); r[f'gap_t{t}'] = gap(dt, mute); r[f'flip_t{t}'] = float((dt != (ref >= t)).mean())
            for K in KS: r[f'km{K}_mean'], r[f'km{K}_max'] = cells(dec, mute, labs[K])
            r['ig_mean'], r['ig_max'] = cells(dec, mute, ig)
            rows.append(r); pd.DataFrame(rows).to_csv(fn + '.part', index=False)
        os.replace(fn + '.part', fn); print(name, seed, 'done', flush=True)
if __name__ == '__main__':
    main(sys.argv[1], [int(a) for a in sys.argv[2:]])
