"""Recent in-processing baselines (recent.py) vs FairTSK and DNN+FDP: HV of the test accuracy-FDP front and the
operating point at validation FDP <= 0.05, per dataset (mean over splits), with the same rules as tables_v4.
Each new family = shared unconstrained DNN (lambda = 0, from main_*.csv) + its 7-point lambda grid.
Usage: python analyze_recent.py [complete-only]"""
import os, glob, sys, numpy as np, pandas as pd
from scipy import stats
from analyze_revision import hypervolume
from data import LOADERS
R = os.path.join(os.path.dirname(__file__), '..', 'results')
NEW = ['fairret-norm', 'fairret-kl', 'GDP', 'DiffDP', 'HSIC']
OLD = {'FairTSK': ['ZadehNet-noFair', 'ZadehNet'], 'DNN+FDP': ['DNN', 'DNN+FDP']}
NSEED = {'Diabetes': 5, 'CensusKDD': 5}
MALL = pd.read_csv(f'{R}/main_all.csv')
rows = []
for ds in ['German', 'Student', 'COMPAS', 'Bank', 'Adult', 'AdultAge', 'Default', 'Diabetes', 'CensusKDD']:
    fs = sorted(glob.glob(f'{R}/recent_{ds}_*.csv'))
    if len(fs) < NSEED.get(ds, 10): continue
    N = pd.concat([pd.read_csv(f) for f in fs]); M = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/main_{ds}_*.csv')]) if ds == 'AdultAge' else MALL[MALL.dataset == ds]
    fe = glob.glob(f'{R}/ext_{ds}_*.csv')                    # symmetric grid extension (extend.py), if any
    if fe and '--noext' not in sys.argv:
        E = pd.concat([pd.read_csv(f) for f in fe])
        N = pd.concat([N, E[E.method.isin(NEW)]]); M = pd.concat([M, E[~E.method.isin(NEW)]])
    y = LOADERS[ds]()[1]; maj = max(y.mean(), 1 - y.mean())
    for seed in sorted(N.seed.unique()):
        g0 = M[M.seed == seed]; dnn = g0[g0.method == 'DNN']
        fam = {k: g0[g0.method.isin(v)] for k, v in OLD.items()}
        for m in NEW: fam[m] = pd.concat([dnn, N[(N.seed == seed) & (N.method == m)]])
        for f, gf in fam.items():
            gf = gf.reset_index(drop=True); ok = gf[gf.va_fdp <= 0.05]
            s_ = ok.loc[ok.va_acc.idxmax()] if len(ok) else gf.loc[gf.va_fdp.idxmin()]
            rows.append(dict(ds=ds, seed=seed, family=f, hv=hypervolume(list(zip(gf.te_acc, gf.te_fdp)), maj),
                             acc=s_.te_acc, fdp=s_.te_fdp, feas=len(ok) > 0))
F = pd.DataFrame(rows); F.to_csv(f'{R}/tables/recent_fam.csv', index=False)
fams = list(OLD) + NEW
T = F.groupby(['ds', 'family']).mean(numeric_only=True).reset_index()
for v in ['hv', 'acc', 'fdp']:
    print(f'\n== {v} (mean over splits) =='); print(T.pivot(index='ds', columns='family', values=v)[fams].round(3).to_string())
D = T.pivot(index='ds', columns='family', values='hv')[fams]
print('\n== dataset-level: FairTSK HV minus each (Wilcoxon signed-rank, Holm) ==')
pr = {f: stats.wilcoxon(D['FairTSK'] - D[f]).pvalue if len(D) > 1 else np.nan for f in fams[1:]}
order = sorted(pr, key=pr.get); run = 0; ph = {}
for i, f in enumerate(order): run = max(run, min(1, (len(order) - i) * pr[f])); ph[f] = run
for f in fams[1:]:
    d = D['FairTSK'] - D[f]; print(f'{f:13s} mean dHV {d.mean():+.3f}  wins {int((d > 0).sum())}/{len(d)}  p_raw {pr[f]:.3f}  p_Holm {ph[f]:.3f}')
if len(D) > 2:
    print('\nFriedman over', len(D), 'datasets:', stats.friedmanchisquare(*[D[f] for f in fams]))
    print('mean ranks (1 = best HV):'); print(D.rank(axis=1, ascending=False).mean().sort_values().round(2).to_string())
