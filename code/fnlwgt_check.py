"""Robustness check: Adult without fnlwgt, the census sampling weight (Census-KDD drops its survey
weight; Adult keeps fnlwgt as in the benchmark convention). FairTSK unconstrained, rule-local (lambda = 30, 100) and
total (lambda = 10), 10 splits, same protocol as run.py. Writes results/nofnlwgt_Adult.csv and paper_v4/tables/nofnlwgt.md."""
import os, sys, json, numpy as np, pandas as pd, torch
from data import LOADERS, split_and_encode
from models import ZadehNet, train_torch, predict, rule_terms
from run import metrics
torch.set_num_threads(1)
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
def main(seeds):
    fn = f'{R}/nofnlwgt_Adult.csv'; rows = pd.read_csv(fn).to_dict('records') if os.path.exists(fn) else []
    done = {(r['seed'], r['method'], r['lam']) for r in rows}
    X, y, s, mu, z, groups, meta = LOADERS['Adult'](); X = X.drop(columns=['fnlwgt'])
    for seed in seeds:
        sp, _ = split_and_encode(X, y, s, mu, groups, seed)
        (Xtr, ytr, _, mutr, _), (Xva, yva, sva, muva, _), (Xte, yte, ste, mute, _) = sp['tr'], sp['va'], sp['te']
        init = Xtr[np.random.default_rng(seed).choice(len(Xtr), min(5000, len(Xtr)), replace=False)]
        for meth, fair, lam in [('unconstrained', 'total', 0), ('rule', 'rule', 30), ('rule', 'rule', 100), ('total', 'total', 10)]:
            if (seed, meth, lam) in done: continue
            m = ZadehNet(Xtr.shape[1], L=16, Xinit=init, seed=seed)
            train_torch(m, Xtr, ytr, mutr, Xva, yva, muva, lam_f=lam, fair=fair, lr=1e-2, lam_g=0.01, lam_a=1e-2, batch=1024, seed=seed)
            with torch.no_grad(): p, W, G = m(torch.as_tensor(Xte), return_parts=True)
            ro, wi, *_ = rule_terms(torch.as_tensor(mute, dtype=torch.float32), W, G)
            r = dict(seed=seed, method=meth, lam=lam, routing=float(ro.sum()), within=float(wi.sum())); r.update(metrics(p.numpy(), yte, ste, mute, 'te_'))
            rows.append(r); pd.DataFrame(rows).to_csv(fn, index=False)
        print('nofnlwgt', seed, flush=True)
def table():
    d = pd.read_csv(f'{R}/nofnlwgt_Adult.csv'); g = d.groupby(['method', 'lam'])[['routing', 'within', 'te_fdp', 'te_acc']].mean()
    rows = ['| **Model** | $\\mathcal R$ | $\\mathcal W$ | **score-level gap** | **FDP (decisions)** | **Accuracy** |', '|---|---|---|---|---|---|']
    for (m, lam), r in g.loc[[('unconstrained', 0), ('rule', 30), ('rule', 100), ('total', 10)]].iterrows():
        lab = {'unconstrained': 'unconstrained', 'rule': f'rule-local, λ={lam}', 'total': f'total, λ={lam}'}[m]
        rows.append(f'| {lab} | {r.routing:+.3f} | {r.within:+.3f} | {r.routing + r.within:+.3f} | {r.te_fdp:.3f} | {r.te_acc:.3f} |')
    import re; s = re.sub(r'(?<![A-Za-z0-9])-(?=\d)', '−', '\n'.join(rows)).replace('+0.000', '0.000').replace('−0.000', '0.000')
    open(f'{OUT}/nofnlwgt.md', 'w').write(s + '\n'); print(s)
if __name__ == '__main__':
    table() if sys.argv[1] == 'table' else main([int(a) for a in sys.argv[1:]])
