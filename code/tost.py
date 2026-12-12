"""Equivalence analysis of 'the gap stays in place' (rule-local penalty vs unconstrained FairTSK, same split).
For the per-split change of the score-level gap R + W and of decision-level FDP it reports the mean change,
its Nadeau-Bengio corrected 95% CI, Cohen's d_z, and the smallest equivalence margin delta for which the corrected
two one-sided tests (TOST, alpha = 0.05, i.e. the 90% CI inside [-delta, delta]) declare equivalence; the margin is
also given relative to the unconstrained score-level gap. Writes paper_v4/tables/tost.md and results/tables/tost.csv."""
import os, json, re, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results')
OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
DS = ['German', 'Student', 'COMPAS', 'Default', 'Bank', 'Adult', 'Diabetes', 'CensusKDD']; DSN = {'CensusKDD': 'Census-KDD'}
RATIO = 0.2 / 0.6
def ci(x, level):
    x = np.asarray(x, float); k = len(x); se = np.sqrt((1 / k + RATIO) * x.var(ddof=1)); t = stats.t.ppf(0.5 + level / 2, k - 1)
    return x.mean() - t * se, x.mean() + t * se
def f3(v): s = f'{v:+.3f}'; return '0.000' if s in ('+0.000', '-0.000') else s
d = pd.read_csv(f'{R}/main_all.csv'); d['lam'] = d.cfg.apply(lambda c: json.loads(c).get('lam', 0)); d['gap'] = d.routing + d.within
rows = ['| **Dataset** | **λ** | **unconstr. gap** | **Δ gap [95% CI]** | **$d_z$** | **margin $\\delta$ (rel.)** | **Δ FDP [95% CI]** | **margin $\\delta$** |',
        '|---|---|---|---|---|---|---|---|']; recs = []
for ds in DS:
    u = d[(d.dataset == ds) & (d.method == 'ZadehNet-noFair')].set_index('seed')
    for lam in (30, 100):
        r = d[(d.dataset == ds) & (d.method == 'ZadehNet-rule') & (d.lam == lam)].set_index('seed')
        dG = (r.gap - u.gap).dropna(); dF = (r.te_fdp - u.te_fdp).dropna(); g0 = u.gap.mean()
        lo, hi = ci(dG, .95); l9, h9 = ci(dG, .90); dlt = max(abs(l9), abs(h9))
        flo, fhi = ci(dF, .95); f9l, f9h = ci(dF, .90); fdl = max(abs(f9l), abs(f9h))
        dz = dG.mean() / dG.std(ddof=1)
        rel = dlt / abs(g0) if abs(g0) >= 0.005 else float('nan')
        recs.append(dict(dataset=ds, lam=lam, gap0=g0, dgap=dG.mean(), lo95=lo, hi95=hi, dz=dz, delta=dlt, delta_rel=rel,
                         dfdp=dF.mean(), flo95=flo, fhi95=fhi, fdelta=fdl, n=len(dG)))
        rows.append(f'| {DSN.get(ds, ds)} | {lam} | {f3(g0).lstrip("+")} | {f3(dG.mean())} [{f3(lo)}, {f3(hi)}] | {dz:+.2f} | '
                    f'{dlt:.3f} ({"—" if np.isnan(rel) else f"{rel:.2f}"}) | {f3(dF.mean())} [{f3(flo)}, {f3(fhi)}] | {fdl:.3f} |')
pd.DataFrame(recs).to_csv(f'{R}/tables/tost.csv', index=False)
open(f'{OUT}/tost.md', 'w').write(re.sub(r'(?<![A-Za-z0-9])-(?=\d)', '−', '\n'.join(rows)) + '\n')
print('\n'.join(rows))
