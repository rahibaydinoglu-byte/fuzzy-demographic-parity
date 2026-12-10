"""Paired test of displacement over splits (review item B7): for each dataset and lambda of the rule-local penalty,
the per-split change (FairTSK-rule minus unconstrained FairTSK, same split) of the routing term R, of the score-level
gap |R + W| and of decision-level FDP, with the Nadeau-Bengio corrected resampled t-test (test/train = 0.2/0.6).
Writes paper_v4/tables/shift.md."""
import os, json, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results')
OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
DS = ['German', 'Student', 'COMPAS', 'Default', 'Bank', 'Adult', 'Diabetes', 'CensusKDD']; DSN = {'CensusKDD': 'Census-KDD'}
def nb(x, ratio=0.2 / 0.6):
    x = np.asarray(x, float); k = len(x); return float(2 * stats.t.sf(abs(x.mean() / np.sqrt((1 / k + ratio) * x.var(ddof=1))), k - 1))
def f3(x): v = f'{x:+.3f}'; return '0.000' if v in ('+0.000', '-0.000') else v
def fp(p): return '< 0.001' if p < 0.001 else f'{p:.3f}'
d = pd.read_csv(f'{R}/main_all.csv'); d['lam'] = d.cfg.apply(lambda c: json.loads(c).get('lam', 0)); d['gap'] = d.routing + d.within
rows = ['| **Dataset** | **λ** | **retained score gap** | **Δ$\\mathcal R$** ($p$) | **Δ abs. score-level gap** ($p$) | **Δ FDP** ($p$) |', '|---|---|---|---|---|---|']
for ds in DS:
    u = d[(d.dataset == ds) & (d.method == 'ZadehNet-noFair')].set_index('seed')
    for lam in (30, 100):
        r = d[(d.dataset == ds) & (d.method == 'ZadehNet-rule') & (d.lam == lam)].set_index('seed')
        dR, dG, dF = r.routing - u.routing, r.gap.abs() - u.gap.abs(), r.te_fdp - u.te_fdp
        ret = r.gap.mean() / u.gap.mean() if abs(u.gap.mean()) >= 0.005 else float('nan')
        rows.append(f'| {DSN.get(ds, ds)} | {lam} | {"—" if np.isnan(ret) else f"{ret:.2f}"} | {f3(dR.mean())} ({fp(nb(dR))}) | '
                    f'{f3(dG.mean())} ({fp(nb(dG))}) | {f3(dF.mean())} ({fp(nb(dF))}) |')
import re
open(f'{OUT}/shift.md', 'w').write(re.sub(r'(?<![A-Za-z0-9])-(?=\d)', '−', '\n'.join(rows)) + '\n')
print('\n'.join(rows))
