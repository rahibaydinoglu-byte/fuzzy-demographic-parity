"""Tables of round12.py (results/r12_*.csv): within-cell gap of the total and split-share penalties on k-means
partitions with 8-64 cells and on intersectional subgroups (paired differences with Nadeau-Bengio 95% CIs); decision
gap and agreement of the rule-local model across thresholds; temperature sensitivity of displacement; rule-coverage
diagnostics. Writes paper_v4/tables/r12_cells.md, r12_thresh.md, r12_tau.md, r12_cov.md and results/tables/r12_summary.csv."""
import os, re, glob, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
DS = ['Adult', 'AdultAge', 'COMPAS']; DSN = {'Adult': 'Adult (sex)', 'AdultAge': 'Adult (*young*)', 'COMPAS': 'COMPAS'}
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r12_*_[0-9].csv'))], ignore_index=True); d['gap'] = d.routing + d.within
d.groupby(['dataset', 'model']).mean(numeric_only=True).to_csv(f'{R}/tables/r12_summary.csv')
def per(ds, m): return d[(d.dataset == ds) & (d.model == m)].set_index('seed').sort_index()
def ci(x):
    x = np.asarray(x, float); k = len(x); se = np.sqrt((1 / k + 0.2 / 0.6) * x.var(ddof=1)); t = stats.t.ppf(0.975, k - 1)
    p = 1.0 if se == 0 else float(2 * stats.t.sf(abs(x.mean() / se), k - 1)); return x.mean(), x.mean() - t * se, x.mean() + t * se, p
def z(v, f='{:+.3f}'):
    s = f.format(v); return s[1:] if re.fullmatch(r'[+-]0\.0*', s) else s
    s = f.format(v); return s.replace('-0.000', '0.000').replace('+0.000', '0.000')
def fp(p): return '< 0.001' if p < 0.001 else f'{p:.3f}'
def fci(x, f='{:+.3f}'): m, lo, hi, p = ci(x); return f'{z(m, f)} [{z(lo, f)}, {z(hi, f)}] ({fp(p)})'
def neg(s): return re.sub(r'(?<![A-Za-z0-9*])-(?=\d)', '−', s)
# 1. cells
parts = [('km8', 'k-means, 8'), ('km16', 'k-means, 16'), ('km32', 'k-means, 32'), ('km64', 'k-means, 64'), ('ig', 'intersectional')]
rows = ['| **Dataset** | **Partition** | **U** | **T10 / RW10** | **T − RW, λ=10** [95% CI] ($p$) | **T30 / RW30** | **T − RW, λ=30** [95% CI] ($p$) |', '|---|---|---|---|---|---|---|']
for ds in DS:
    u = per(ds, 'U')
    for c, lab in parts:
        col = f'{c}_mean'; t10, w10, t30, w30 = (per(ds, m)[col] for m in ('T10', 'RW10', 'T30', 'RW30'))
        rows.append(f'| {DSN[ds]} | {lab} | {u[col].mean():.3f} | {t10.mean():.3f} / {w10.mean():.3f} | {fci(t10 - w10)} | {t30.mean():.3f} / {w30.mean():.3f} | {fci(t30 - w30)} |')
open(f'{OUT}/r12_cells.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
# 2. thresholds
TH = (0.3, 0.4, 0.5, 0.6, 0.7)
rows = ['| **Dataset** | **threshold** | **decision gap U / RL** | **Δ gap RL − U** [95% CI] | **changed decisions RL / U2** | **RL − U2** [95% CI] ($p$) |', '|---|---|---|---|---|---|']
for ds in DS:
    u, r, v = per(ds, 'U'), per(ds, 'RL'), per(ds, 'U2')
    for t in TH:
        g = f'gap_t{t}'; f = f'flip_t{t}'; m, lo, hi, p = ci(r[g] - u[g])
        rows.append(f'| {DSN[ds]} | {t} | {u[g].mean():+.3f} / {r[g].mean():+.3f} | {z(m)} [{z(lo)}, {z(hi)}] | {100 * r[f].mean():.1f}% / {100 * v[f].mean():.1f}% | {fci(100 * (r[f] - v[f]), "{:+.1f}")} |')
open(f'{OUT}/r12_thresh.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
# 3. temperature
rows = ['| **Dataset** | **τ** | **U:** $\\mathcal R$ / $\\mathcal W$ / **gap** | **RL:** $\\mathcal R$ / $\\mathcal W$ / **gap** | **retained** | **FDP U / RL** | **acc. U / RL** |', '|---|---|---|---|---|---|---|']
for ds in DS:
    for tau, mu_, mr in ((0.5, 'U_t0.5', 'RL_t0.5'), (1.0, 'U', 'RL'), (2.0, 'U_t2', 'RL_t2')):
        u, r = per(ds, mu_), per(ds, mr)
        rows.append(f'| {DSN[ds]} | {tau:g} | {z(u.routing.mean())} / {z(u.within.mean())} / {z(u.gap.mean())} | {z(r.routing.mean())} / {z(r.within.mean())} / {z(r.gap.mean())} | {r.gap.mean() / u.gap.mean():.2f} | {u.te_fdp.mean():.3f} / {r.te_fdp.mean():.3f} | {u.te_acc.mean():.3f} / {r.te_acc.mean():.3f} |')
open(f'{OUT}/r12_tau.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
# 4. coverage
rows = ['| **Dataset** | **Model** | **smallest coverage** $m_l^G$ / $m_l^{\\neg G}$ (mean / min over splits) | **expected members per rule and mini-batch** (mean / min) |', '|---|---|---|---|']
for ds in DS:
    for m, lab in (('U', 'unconstrained'), ('RL', 'rule-local, λ=100'), ('T10', 'total, λ=10'), ('RW10', 'split-share, λ=10')):
        r = per(ds, m)
        rows.append(f'| {DSN[ds]} | {lab} | {r.min_mG.mean():.4f} / {r.min_mN.mean():.4f} ({r.min_mG.min():.4f} / {r.min_mN.min():.4f}) | {r.min_batch_members.mean():.1f} / {r.min_batch_members.min():.1f} |')
open(f'{OUT}/r12_cov.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
print(d.groupby('dataset').seed.nunique().to_dict())
