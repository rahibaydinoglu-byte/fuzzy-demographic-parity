"""Pre-declared, symmetric grid-extension rule (applied after the main runs, on validation data only):
if, for a (dataset, penalty family), some split has NO grid point with validation FDP <= 0.05, the grid of that family
is extended upwards on ALL splits of that dataset by lambda_max * {3, 10, 30}. Training protocol unchanged.
Families: FairTSK (ZadehNet, total penalty), FairTSK-0 (ZadehNet0), DNN+FDP (run.py) and the recent.py baselines.
Usage: python extend.py  -> results/ext_{dataset}_{seed}.csv"""
import os, sys, glob, json, time, numpy as np, pandas as pd, torch
from data import LOADERS, split_and_encode
from models import MLP, ZadehNet, AdvMLP, train_torch, predict
from run import metrics, LAMS
import recent
torch.set_num_threads(1)
R = os.path.join(os.path.dirname(__file__), '..', 'results')
FACT = [3, 10, 30]
PREFIX = 'ext'

def infeasible_pairs():
    M = pd.concat([pd.read_csv(f'{R}/main_all.csv')] + [pd.read_csv(f) for f in glob.glob(f'{R}/main_AdultAge_*.csv')])
    M = M[M.method.isin(['ZadehNet', 'ZadehNet0', 'DNN+FDP', 'ExpGrad', 'AdvDebias'])]
    N = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/recent_*.csv')])
    A = pd.concat([M, N])
    # trade-off strength: lambda; AdvDebias alpha; ExpGrad 1/bound (a tighter bound = a stronger constraint)
    A['lam'] = A.cfg.apply(lambda c: (lambda j: j['lam'] if 'lam' in j else (j['alpha'] if 'alpha' in j else 1 / j['eps']))(json.loads(c)))
    ok = A.groupby(['dataset', 'seed', 'method']).va_fdp.min().le(0.05).groupby(['dataset', 'method']).all()
    lmax = A.groupby(['dataset', 'method']).lam.max()
    return {(d, m): lmax[(d, m)] for (d, m), v in ok.items() if not v}

def run(ds, methods, seeds):
    X, y, s, mu, z, groups, meta = LOADERS[ds]()
    t_all = (z if (meta['fuzzy'] and z is not None) else s).astype(float)
    for seed in seeds:
        fn = f'{R}/{PREFIX}_{ds}_{seed}.csv'
        if os.path.exists(fn): continue
        sp, _ = split_and_encode(X, y, s, mu, groups, seed, max_train=60000 if ds == 'CensusKDD' else None)
        (Xtr, ytr, str_, mutr, itr), (Xva, yva, sva, muva, iva), (Xte, yte, ste, mute, ite) = sp['tr'], sp['va'], sp['te']
        d = Xtr.shape[1]; batch = 64 if len(ytr) < 5000 else (256 if len(ytr) < 20000 else 1024); rows = []
        tm, ts = t_all[itr].mean(), t_all[itr].std() or 1.0
        init = Xtr[np.random.default_rng(seed).choice(len(Xtr), min(5000, len(Xtr)), replace=False)]
        for meth, lmax in methods:
            for lam in [lmax * f for f in FACT]:
                if meth == 'ExpGrad':
                    from fairlearn.reductions import ExponentiatedGradient, DemographicParity
                    from sklearn.linear_model import LogisticRegression
                    t0 = time.time(); eps = 1 / lam
                    eg = ExponentiatedGradient(LogisticRegression(max_iter=2000), DemographicParity(difference_bound=eps), eps=min(0.01, eps), max_iter=50)
                    eg.fit(Xtr, ytr, sensitive_features=str_)
                    pva, pte = eg._pmf_predict(Xva)[:, 1], eg._pmf_predict(Xte)[:, 1]
                    r = dict(dataset=ds, seed=seed, method=meth, cfg=json.dumps({'eps': eps}), extended=True)
                    r.update(metrics(pva, yva, sva, muva, 'va_', True)); r.update(metrics(pte, yte, ste, mute, 'te_', True))   # randomized
                    r['train_time'] = time.time() - t0; rows.append(r); continue
                if meth == 'AdvDebias':
                    m = AdvMLP(d, alpha=lam, seed=seed); info = train_torch(m, Xtr, ytr, mutr, Xva, yva, muva, lr=1e-3, batch=batch, seed=seed)
                    r = dict(dataset=ds, seed=seed, method=meth, cfg=json.dumps({'alpha': lam}), extended=True)
                    r.update(metrics(predict(m, Xva), yva, sva, muva, 'va_')); r.update(metrics(predict(m, Xte), yte, ste, mute, 'te_'))
                    r.update({k: v for k, v in info.items() if k in ('epochs', 'train_time')}); rows.append(r); continue
                if meth in ('ZadehNet', 'ZadehNet0'):
                    m = ZadehNet(d, L=16, Xinit=init, seed=seed, zero_order=meth == 'ZadehNet0')
                    info = train_torch(m, Xtr, ytr, mutr, Xva, yva, muva, lam_f=lam, fair='total', lr=1e-2, lam_g=0.01,
                                       lam_a=1e-2, batch=batch, seed=seed)
                elif meth == 'DNN+FDP':
                    m = MLP(d, seed=seed); info = train_torch(m, Xtr, ytr, mutr, Xva, yva, muva, lam_f=lam, lr=1e-3, batch=batch, seed=seed)
                else:
                    tr = (Xtr, ytr, str_, mutr, (t_all[itr] - tm) / ts); va = (Xva, yva, sva, muva, (t_all[iva] - tm) / ts)
                    m = MLP(d, seed=seed); info = recent.train(m, recent.make_penalty(meth), lam, tr, va, batch, seed)
                r = dict(dataset=ds, seed=seed, method=meth, cfg=json.dumps({'lam': lam}), extended=True)
                r.update(metrics(predict(m, Xva), yva, sva, muva, 'va_')); r.update(metrics(predict(m, Xte), yte, ste, mute, 'te_'))
                r.update({k: v for k, v in info.items() if k in ('epochs', 'train_time')}); rows.append(r)
        pd.DataFrame(rows).to_csv(fn, index=False); print(ds, seed, 'done', flush=True)

if __name__ == '__main__':
    P = infeasible_pairs()
    if '--old' in sys.argv:                       # second pass: the older baselines (ExpGrad, AdvDebias)
        sys.argv.remove('--old'); PREFIX = 'ext2'; P = {k: v for k, v in P.items() if k[1] in ('ExpGrad', 'AdvDebias')}
    else: P = {k: v for k, v in P.items() if k[1] not in ('ExpGrad', 'AdvDebias')}
    print(P, flush=True)
    dss = sys.argv[1:] or sorted({d for d, _ in P})
    for ds in dss:
        run(ds, [(m, l) for (d, m), l in sorted(P.items()) if d == ds], range(5 if ds in ('Diabetes', 'CensusKDD') else 10))
