"""Centring-free compensation (second review, item A1). The rule shares s_l(c) = (m_l^G - m_l^N)(rbar_l - c) + mbar_l (r_l^G - r_l^N)
sum to the gap for every constant c, but individually depend on c. Section 4.4 uses c = E[f]; here we also report
C_min = min_c sum_l |s_l(c)| - |Delta|, which does not depend on any convention (the minimum of a convex piecewise-linear
function, attained at a breakpoint). FairTSK with the total and the share penalty, lambda in {3, 10, 30}, retrained exactly as
in round8.py (same seeds; deterministic) on Adult and AdultAge. Writes results/r8cmin_{dataset}_{seed}.csv."""
import sys, os, json, numpy as np, pandas as pd, torch
from data import LOADERS, split_and_encode
from models import ZadehNet, train_torch, rule_terms
torch.set_num_threads(1)
R = os.path.join(os.path.dirname(__file__), '..', 'results')
def comp(mu, W, G, P):
    ro, wi, mG, mN, rG, rN = rule_terms(torch.as_tensor(mu, dtype=torch.float32), W, G)
    a = (mG - mN).numpy().astype(float); rb = ((rG + rN) / 2).numpy().astype(float); b = ((mG + mN) / 2 * (rG - rN)).numpy().astype(float)
    delta = float((a * rb + b).sum()); S = lambda c: np.abs(a * (rb - c) + b).sum()
    cands = [float(P.mean())] + [float(rb[l] + b[l] / a[l]) for l in range(len(a)) if abs(a[l]) > 1e-12]
    vals = [S(c) for c in cands]
    return dict(gap=delta, C_mean=S(float(P.mean())) - abs(delta), C_min=min(vals) - abs(delta), c_star=cands[int(np.argmin(vals))], c_mean=float(P.mean()))
def main(name, seeds):
    X, y, s, mu, z, groups, meta = LOADERS[name]()
    for seed in seeds:
        fn = f'{R}/r8cmin_{name}_{seed}.csv'
        if os.path.exists(fn): continue
        sp, _ = split_and_encode(X, y, s, mu, groups, seed, max_train=60000 if name == 'CensusKDD' else None)
        (Xtr, ytr, _, mutr, _), (Xva, yva, _, muva, _), (Xte, yte, _, mute, _) = sp['tr'], sp['va'], sp['te']
        d = Xtr.shape[1]; batch = 64 if len(ytr) < 5000 else (256 if len(ytr) < 20000 else 1024); rows = []
        init = Xtr[np.random.default_rng(seed).choice(len(Xtr), min(5000, len(Xtr)), replace=False)]
        for fair in ('total', 'share'):
            for lam in (3, 10, 30):
                m = ZadehNet(d, L=16, Xinit=init, seed=seed)
                train_torch(m, Xtr, ytr, mutr, Xva, yva, muva, lam_f=lam, fair=fair, lr=1e-2, lam_g=0.01, lam_a=1e-2, batch=batch, seed=seed)
                with torch.no_grad():
                    P, W, G = [torch.cat(t) for t in zip(*[m(torch.as_tensor(Xte[i:i + 4096]), return_parts=True) for i in range(0, len(Xte), 4096)])]
                r = dict(dataset=name, seed=seed, method=fair, lam=lam); r.update(comp(mute, W, G, P)); rows.append(r)
        pd.DataFrame(rows).to_csv(fn, index=False); print(name, seed, 'done', flush=True)

def table():
    """Writes paper_v4/tables/cmin.md from results/r8cmin_*.csv."""
    import glob, re
    d = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/r8cmin_*_[0-9]*.csv')]); d['absgap'] = d.gap.abs()
    g = d.groupby(['dataset', 'method', 'lam'])[['absgap', 'C_mean', 'C_min', 'c_mean', 'c_star']].mean()
    rows = ['| **Dataset** | **Penalty** | **λ** | **abs. score-level gap** | $C$**, centred at** $\\mathbb{E}[f]$ | $C_{\\min}$ | $\\mathbb{E}[f]$ | **minimising** $c$ |', '|---|---|---|---|---|---|---|---|']
    for (ds, m, lam), r in g.iterrows():
        rows.append(f"| {'Adult, *young*' if ds == 'AdultAge' else ds} | {m} | {lam} | {r.absgap:.3f} | {max(r.C_mean, 0):.3f} | {max(r.C_min, 0):.3f} | {r.c_mean:.3f} | {r.c_star:.3f} |")
    out = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables', 'cmin.md')
    open(out, 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))

if __name__ == '__main__':
    table() if sys.argv[1] == 'table' else main(sys.argv[1], [int(a) for a in sys.argv[2:]])
