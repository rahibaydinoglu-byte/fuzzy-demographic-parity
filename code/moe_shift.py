"""Paired Nadeau-Bengio test of the shift of the routing term R under the rule-local penalty (lambda = 100) for the
two mixtures of experts (results/r8_*.csv), and the retained score-level gap. Writes results/tables/moe_shift.csv."""
import os, glob, json, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results')
r8 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r8_*_[0-9]*.csv'))], ignore_index=True)
r8['lam'] = r8.cfg.apply(lambda c: json.loads(c)['lam'])
def nb(d, ratio=0.2 / 0.6):
    d = np.asarray(d, float); se = np.sqrt((1 / len(d) + ratio) * d.var(ddof=1)); return float(2 * stats.t.sf(abs(d.mean() / se), len(d) - 1))
out = []
for (ds, mo), g in r8[r8.model != 'TSK'].groupby(['dataset', 'model']):
    u = g[g.lam == 0].drop_duplicates('seed').set_index('seed'); r = g[(g.method == 'rule') & (g.lam == 100)].set_index('seed')
    dR = (r.routing - u.routing).dropna()
    out.append(dict(dataset=ds, model=mo, n=len(dR), dR=dR.mean(), p_nb=nb(dR), retained=(r.routing + r.within).mean() / (u.routing + u.within).mean()))
out = pd.DataFrame(out); out.to_csv(f'{R}/tables/moe_shift.csv', index=False); print(out.round(4).to_string())
