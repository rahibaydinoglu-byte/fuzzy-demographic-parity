"""Holm correction of the paired grid comparisons split-share vs total penalty (results/tables/r9_bylam.csv; 45 dataset-lambda
pairs per family: accuracy, decision-level FDP, total compensation C_RW, stored as K) and 90%/95% intervals of the dataset-level differences
(split-share minus total) of test-front HV, validation-selected HV and accuracy (results/tables/r9_fam_perseed.csv, N = 8).
Writes results/tables/holm_grid.csv and prints the intervals."""
import os, numpy as np, pandas as pd
from scipy import stats
T = os.path.join(os.path.dirname(__file__), '..', 'results', 'tables')
def holm(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p); adj = np.empty(m); adj[o] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o])); return adj
d = pd.read_csv(f'{T}/r9_bylam.csv')
for c in ['p_acc_split_total', 'p_fdp_split_total', 'p_K_split_total']: d[c + '_holm'] = holm(d[c].values)
d.to_csv(f'{T}/holm_grid.csv', index=False)
for c in ['p_acc_split_total', 'p_fdp_split_total', 'p_K_split_total']:
    print(c, 'uncorrected < 0.05:', int((d[c] < .05).sum()), 'Holm < 0.05:', d.loc[d[c + '_holm'] < .05, ['ds', 'lam']].values.tolist())
F = pd.read_csv(f'{T}/r9_fam_perseed.csv'); DS = ['German', 'Student', 'COMPAS', 'Default', 'Bank', 'Adult', 'Diabetes', 'CensusKDD']
P = F[F.ds.isin(DS)].pivot_table(index='ds', columns='family', values=['hv', 'hvv', 'acc'])
for m in ['hv', 'hvv', 'acc']:
    x = (P[(m, 'split')] - P[(m, 'total')]).values; n = len(x); se = x.std(ddof=1) / np.sqrt(n)
    print(m, f'mean {x.mean():+.4f}', '90% CI', [round(x.mean() - stats.t.ppf(.95, n - 1) * se, 4), round(x.mean() + stats.t.ppf(.95, n - 1) * se, 4)],
          '95% CI', [round(x.mean() - stats.t.ppf(.975, n - 1) * se, 4), round(x.mean() + stats.t.ppf(.975, n - 1) * se, 4)])
