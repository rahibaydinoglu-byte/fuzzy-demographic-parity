"""Decision-level bound (Proposition 6) on the synthetic alignment runs (results/align_synth_*.csv): for the rule-local
model, |Delta_G(d_t(f)) - Delta_G(d_t(eta))| <= P_G(|eta-t|<a) + P_notG(|eta-t|<a) + eps(f) / (2 a^2 min(pi, 1-pi)),
minimised over a; the test data are regenerated with the seeds of align.py. Writes paper_v4/tables/decbound.md."""
import os, glob, numpy as np, pandas as pd
import synth
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
A = np.linspace(0.005, 0.5, 400); rows = []
for scen in ('linear', 'nonlinear'):
    synth.SCEN = scen; al = pd.read_csv(glob.glob(f'{R}/align_synth_{scen}_*.csv')[0])
    for seed in sorted(al.seed.unique()):
        rng = np.random.default_rng(1000 * seed + 6)
        _, _, (Xte, yte, mu, eta) = [synth.make(n, 0.6, rng) for n in (20000, 10000, 50000)]
        pi = mu.mean(); m = min(pi, 1 - pi); near = np.abs(eta[None, :] - 0.5) < A[:, None]
        mass = (near * mu).sum(1) / mu.sum() + (near * (1 - mu)).sum(1) / (1 - mu).sum()
        for _, r in al[al.seed == seed].iterrows():
            b = mass + r.eps_rule / (2 * A ** 2 * m); i = int(np.argmin(b))
            rows.append(dict(scenario=scen, protocol=r.protocol, L=int(r.L), seed=seed, dev=abs(r.dec_rule - r.dec_bayes), bound=b[i], a=A[i], margin=mass[i], frac=near[i].mean(), dec_bayes=r.dec_bayes))
d = pd.DataFrame(rows); d.to_csv(f'{R}/tables/decbound.csv', index=False)
g = d.groupby(['scenario', 'protocol', 'L']).agg(dec_bayes=('dec_bayes', 'mean'), dev=('dev', 'mean'), devmax=('dev', 'max'), bound=('bound', 'mean'), a=('a', 'mean'), margin=('margin', 'mean'), frac=('frac', 'mean')).reset_index()
out = ['| **Scenario** | $L$ | **Protocol** | **Bayes decision gap** | **deviation (mean / max)** | **bound** | **optimal** $a$ | **margin term** | **share within** $a$ |', '|---|---|---|---|---|---|---|---|---|']
for _, r in g.iterrows():
    out.append(f'| {r.scenario} | {r.L} | {r.protocol} | {r.dec_bayes:.3f} | {r.dev:.3f} / {r.devmax:.3f} | {r.bound:.3f} | {r.a:.3f} | {r.margin:.3f} | {r.frac:.2f} |')
open(f'{OUT}/decbound.md', 'w').write('\n'.join(out).replace('-0.', '−0.') + '\n'); print('\n'.join(out)); print('all within bound:', bool((d.dev <= d.bound).all()))
