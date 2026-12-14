"""Tables of the ACSIncome replication (results/r11_*.csv, round11.py): displacement under the rule-local penalty, with
paired Nadeau-Bengio tests, 90% CI bounds on the change of the gap and agreement with the unconstrained model; and the
total, share and split-share penalties (compensation, accuracy, FDP, within-cell gap).
Writes paper_v4/tables/acs_disp.md, acs_test.md, acs_comp.md and results/tables/r11_summary.csv."""
import os, re, glob, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
DS = ['ACSIncome', 'ACSIncomeAge']; DSN = {'ACSIncome': 'ACSIncome (sex)', 'ACSIncomeAge': 'ACSIncome (*young*)'}
RATIO = 0.2 / 0.6
d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r11_*_[0-9].csv'))], ignore_index=True)
d['gap'] = d.routing + d.within; d['K'] = d[['C', 'E']].max(axis=1)
def nbp(x):
    x = np.asarray(x, float); k = len(x); sd = x.std(ddof=1)
    return 1.0 if sd == 0 else float(2 * stats.t.sf(abs(x.mean() / np.sqrt((1 / k + RATIO) * sd ** 2)), k - 1))
def ci(x, level):
    x = np.asarray(x, float); k = len(x); se = np.sqrt((1 / k + RATIO) * x.var(ddof=1)); t = stats.t.ppf(0.5 + level / 2, k - 1)
    return x.mean() - t * se, x.mean() + t * se
def fp(p): return '< 0.001' if p < 0.001 else f'{p:.3f}'
def f3(v): s = f'{v:+.3f}'; return '0.000' if s in ('+0.000', '-0.000') else s
def a3(v): s = f'{v:.3f}'; return '0.000' if s == '-0.000' else s
def neg(s): return re.sub(r'(?<![A-Za-z0-9*])-(?=\d)', '−', s)
def per(ds, m): return d[(d.dataset == ds) & (d.model == m)].set_index('seed').sort_index()
d.groupby(['dataset', 'model']).mean(numeric_only=True).to_csv(f'{R}/tables/r11_summary.csv')
DSS = {'ACSIncome': 'sex', 'ACSIncomeAge': '*young*'}
def agree(ds, m):
    if m == 'U2': return '— | —'
    r, v = per(ds, m), per(ds, 'U2'); dc = r.corr_U - v.corr_U; df = r.flip_U - v.flip_U
    return f'{f3(dc.mean())} ({fp(nbp(dc))}) | {100 * df.mean():+.1f} pts ({fp(nbp(df))})'
rows = ['| **Group** | **Model** | **acc.** | **FDP** | $\\mathcal R$ | $\\mathcal W$ | **score gap** | **retained** | **corr. with U** | **changed decisions** |', '|---|---|---|---|---|---|---|---|---|---|']
rows2 = ['| **Group** | **Model** | **Δ$\\mathcal R$** ($p$) | **Δ abs. score gap** ($p$) | **90% CI of Δ score gap** | **rel.** | **Δ corr. vs U2** ($p$) | **Δ changed decisions vs U2** ($p$) |', '|---|---|---|---|---|---|---|---|']
for ds in DS:
    u = per(ds, 'U')
    for m, lab in (('U', 'U'), ('U2', 'U, other seed'), ('RL30', 'RL, λ=30'), ('RL', 'RL, λ=100'), ('T10', 'T, λ=10')):
        r = per(ds, m)
        cells = [DSS[ds], lab, f'{r.te_acc.mean():.3f}', f'{r.te_fdp.mean():.3f}', f3(r.routing.mean()), f3(r.within.mean()), f3(r.gap.mean())]
        if m == 'U':
            cells += ['—', '1', '0']
        else:
            dR = r.routing - u.routing; dG = r.gap.abs() - u.gap.abs(); dg = r.gap - u.gap; lo, hi = ci(dg, .90); b = max(abs(lo), abs(hi))
            cells += [f'{r.gap.mean() / u.gap.mean():.2f}', f'{r.corr_U.mean():.3f}', f'{100 * r.flip_U.mean():.1f}%']
            rows2.append(f'| {DSS[ds]} | {lab} | {f3(dR.mean())} ({fp(nbp(dR))}) | {f3(dG.mean())} ({fp(nbp(dG))}) | [{f3(lo)}, {f3(hi)}] | {b / abs(u.gap.mean()):.2f} | {agree(ds, m)} |')
        rows.append('| ' + ' | '.join(cells) + ' |')
open(f'{OUT}/acs_disp.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
open(f'{OUT}/acs_test.md', 'w').write(neg('\n'.join(rows2)) + '\n'); print('\n'.join(rows2))
rows = ['| **Group** | **λ** | **acc. T / RW** ($p$) | **FDP T / RW** ($p$) | **abs. score gap T / S / RW** | $K$ **T / S / RW** ($p$, T vs RW) | $C_{RW}$ **RW** | **within-cell gap T / RW** ($p$) |', '|---|---|---|---|---|---|---|---|']
for ds in DS:
    for lam in (3, 10, 30):
        t = per(ds, f'T{lam}'); w = per(ds, f'RW{lam}'); s = per(ds, 'S10') if lam == 10 else None
        sg = a3(s.gap.abs().mean()) if s is not None else '—'; sk = a3(s.K.mean()) if s is not None else '—'
        rows.append(f'| {DSS[ds]} | {lam} | {t.te_acc.mean():.3f} / {w.te_acc.mean():.3f} ({fp(nbp(t.te_acc - w.te_acc))}) | {t.te_fdp.mean():.3f} / {w.te_fdp.mean():.3f} ({fp(nbp(t.te_fdp - w.te_fdp))}) | '
                    f'{a3(t.gap.abs().mean())} / {sg} / {a3(w.gap.abs().mean())} | {a3(t.K.mean())} / {sk} / {a3(w.K.mean())} ({fp(nbp(t.K - w.K))}) | {a3(abs(w.C_RW.mean()) if abs(w.C_RW.mean()) < 5e-4 else w.C_RW.mean())} | '
                    f'{t.sub_mean.mean():.3f} / {w.sub_mean.mean():.3f} ({fp(nbp(t.sub_mean - w.sub_mean))}) |')
open(f'{OUT}/acs_comp.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
print(d.groupby('dataset').seed.nunique().to_dict())
