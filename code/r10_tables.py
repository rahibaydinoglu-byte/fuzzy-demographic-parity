"""Tables from round10.py (results/r10_*.csv): agreement of constrained models with the unconstrained one
(reparametrisation), subgroup disparity on k-means clusters, the max-share penalty and the load-balancing ablation.
Writes paper_v4/tables/r10_agree.md, r10_sub.md, r10_max.md, r10_lb.md and results/tables/r10_summary.csv."""
import os, re, glob, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
DS = ['Adult', 'AdultAge', 'COMPAS']; DSN = {'AdultAge': 'Adult (*young*)', 'Adult': 'Adult (sex)'}
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r10_*_[0-9].csv'))])
d['gap'] = d.routing + d.within; d['K'] = d[['C', 'E']].max(axis=1)
def nb(x, ratio=0.2 / 0.6):
    x = np.asarray(x, float); k = len(x); sd = x.std(ddof=1)
    return 1.0 if sd == 0 else float(2 * stats.t.sf(abs(x.mean() / np.sqrt((1 / k + ratio) * sd ** 2)), k - 1))
def fp(p): return '< 0.001' if p < 0.001 else f'{p:.3f}'
def f3(v): s = f'{v:+.3f}'; return '0.000' if s in ('+0.000', '-0.000') else s
def paired(ds, a, b, col):
    x = d[(d.dataset == ds) & (d.model == a)].set_index('seed')[col]; y = d[(d.dataset == ds) & (d.model == b)].set_index('seed')[col]
    z = (x - y).dropna(); k = len(z); se = np.sqrt((1 / k + 0.2 / 0.6) * z.var(ddof=1)); t = stats.t.ppf(0.975, k - 1)
    return z.mean(), nb(z), k, z.mean() - t * se, z.mean() + t * se
def cis(v, sc=1.0, fmt='{:+.3f}'):
    m, p, k, lo, hi = v; z = lambda x: fmt.format(x).replace('-0.0000', '0.0000').replace('-0.000', '0.000').replace('+0.0000', '0.0000').replace('+0.000', '0.000')
    return f"{z(sc * m)} [{z(sc * lo)}, {z(sc * hi)}] ({fp(p)})"
def neg(s): return re.sub(r'(?<![A-Za-z0-9*])-(?=\d)', '−', s)
d.groupby(['dataset', 'model']).mean(numeric_only=True).to_csv(f'{R}/tables/r10_summary.csv')
m = d.groupby(['dataset', 'model']).mean(numeric_only=True)
n = d.groupby('dataset').seed.nunique()
# 1. agreement with the unconstrained model
rows = ['| **Dataset** | **Model** | **$\\mathcal R$ / $\\mathcal W$ / score gap** | **FDP** | **corr. with U** | **mean abs. score change** | **changed decisions** |', '|---|---|---|---|---|---|---|']
for ds in DS:
    for mo, lab in (('U2', 'U, other seed'), ('RL', 'rule-local (100)'), ('T10', 'total (10)'), ('RW10', 'split-share (10)')):
        r = m.loc[(ds, mo)]
        rows.append(f'| {DSN.get(ds, ds)} | {lab} | {f3(r.routing)} / {f3(r.within)} / {f3(r.gap)} | {r.te_fdp:.3f} | {r.corr_U:.3f} | {r.mad_U:.3f} | {100 * r.flip_U:.1f}% |')
    ds_ = ds
    for col, nm in (('corr_U', 'corr'), ('flip_U', 'flip')):
        v = paired(ds, 'RL', 'U2', col); rows.append(f'| | RL − U2, {nm} | | | {"" if nm == "flip" else cis(v)} | | {"" if nm == "corr" else cis(v, 100, '{:+.1f}') + ' pts'} |')
open(f'{OUT}/r10_agree.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
# 2. subgroup disparity
rows = ['| **Dataset** | **Penalty (λ)** | **acc.** | **FDP** | **$K$** | **$C_{RW}$** | **subgroup mean** | **subgroup max** |', '|---|---|---|---|---|---|---|---|']
for ds in DS:
    for mo, lab in (('U', 'none'), ('RL', 'rule-local (100)'), ('T10', 'total (10)'), ('RW10', 'split-share (10)'), ('T30', 'total (30)'), ('RW30', 'split-share (30)')):
        r = m.loc[(ds, mo)]
        rows.append(f'| {DSN.get(ds, ds)} | {lab} | {r.te_acc:.3f} | {r.te_fdp:.3f} | {abs(r.K):.3f} | {abs(r.C_RW) if abs(r.C_RW) < 5e-4 else r.C_RW:.3f} | {r.sub_mean:.3f} | {r.sub_gamma:.4f} |')
    for lam in (10, 30):
        a = paired(ds, f'T{lam}', f'RW{lam}', 'sub_mean'); b = paired(ds, f'T{lam}', f'RW{lam}', 'sub_gamma'); c = paired(ds, f'T{lam}', f'RW{lam}', 'te_fdp')
        rows.append(f'| | T − RW ({lam}) | | {cis(c)} | | | {cis(a)} | {cis(b, 1, '{:+.4f}')} |')
open(f'{OUT}/r10_sub.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
# 3. max-share penalty
rows = ['| **Dataset** | **Penalty (λ)** | **acc.** | **FDP** | **abs. score gap** | **$K$** | **$C_{RW}$** | **val. acc.** | **val. FDP** |', '|---|---|---|---|---|---|---|---|---|']
for ds in DS:
    for mo in ['RW10', 'RW30'] + [f'MAX{l}' for l in (100, 1000, 3000, 10000, 30000)]:
        r = m.loc[(ds, mo)]; lab = ('split-share' if mo.startswith('RW') else 'max-share') + f' ({mo[2:] if mo.startswith("RW") else mo[3:]})'
        rows.append(f'| {DSN.get(ds, ds)} | {lab} | {r.te_acc:.3f} | {r.te_fdp:.3f} | {abs(r.gap):.3f} | {abs(r.K):.3f} | {abs(r.C_RW) if abs(r.C_RW) < 5e-4 else r.C_RW:.3f} | {r.va_acc:.3f} | {r.va_fdp:.3f} |')
open(f'{OUT}/r10_max.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
# 4. load balancing
rows = ['| **Dataset** | **Model** | **load balancing** | **acc.** | **FDP** | **$\\mathcal R$** | **$\\mathcal W$** | **score gap** |', '|---|---|---|---|---|---|---|---|']
for ds in DS:
    for mo, lab, lb in (('U', 'unconstrained', 'yes'), ('Unb', 'unconstrained', 'no'), ('RL', 'rule-local (100)', 'yes'), ('RLnb', 'rule-local (100)', 'no')):
        r = m.loc[(ds, mo)]
        rows.append(f'| {DSN.get(ds, ds)} | {lab} | {lb} | {r.te_acc:.3f} | {r.te_fdp:.3f} | {f3(r.routing)} | {f3(r.within)} | {f3(r.gap)} |')
open(f'{OUT}/r10_lb.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
print(n.to_dict())
