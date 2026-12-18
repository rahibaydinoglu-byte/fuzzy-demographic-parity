"""Summary tables of the Folktables replications: FairTSK on ACSIncome CA (results/r11_*), NY and TX and ACSEmployment CA
(results/r13_*), and a mixture of experts with a linear gate on all of them (results/r13_*). Paired changes from the
unconstrained model of the same split with Nadeau-Bengio corrected tests and 90% intervals.
Writes paper_v4/tables/acsx_disp.md, acsx_comp.md, acsx_moe.md and results/tables/r13_summary.csv."""
import os, re, glob, numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
SETS = [('ACSIncome', 'Income CA, sex'), ('ACSIncomeAge', 'Income CA, *young*'), ('ACSIncomeNY', 'Income NY, sex'), ('ACSIncomeTX', 'Income TX, sex'), ('ACSEmployment', 'Employment CA, sex')]
a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r11_*_[0-9].csv'))] + [pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r13_*_[0-9].csv'))], ignore_index=True)
a['gap'] = a.routing + a.within; a['K'] = a['C_RW']   # total compensation C_RW (7)
a.groupby(['dataset', 'model']).mean(numeric_only=True).to_csv(f'{R}/tables/r13_summary.csv')
RATIO = 0.2 / 0.6
def per(ds, m): return a[(a.dataset == ds) & (a.model == m)].drop_duplicates('seed').set_index('seed').sort_index()
def nbp(x):
    x = np.asarray(x, float); k = len(x); sd = x.std(ddof=1)
    return 1.0 if sd == 0 else float(2 * stats.t.sf(abs(x.mean() / np.sqrt((1 / k + RATIO) * sd ** 2)), k - 1))
def ci(x, lv=.90):
    x = np.asarray(x, float); k = len(x); se = np.sqrt((1 / k + RATIO) * x.var(ddof=1)); t = stats.t.ppf(0.5 + lv / 2, k - 1); return x.mean() - t * se, x.mean() + t * se
def fp(p): return '< 0.001' if p < 0.001 else f'{p:.3f}'
def z(v, f='{:+.3f}'):
    s = f.format(v); return s[1:] if re.fullmatch(r'[+-]0\.0*', s) else s
def neg(s): return re.sub(r'(?<![A-Za-z0-9*])-(?=\d)', '−', s)
avail = [(ds, lab) for ds, lab in SETS if len(per(ds, 'RL'))]
rows = ['| **Task, group** | **U:** $\\mathcal R$ / $\\mathcal W$ / **gap** | **λ** | **RL:** $\\mathcal R$ / $\\mathcal W$ / **gap** | **retained** | **90% CI of Δ gap (rel.)** | **FDP U / RL** | **changed decisions RL / U2** ($p$) |', '|---|---|---|---|---|---|---|---|']
for ds, lab in avail:
    u, v = per(ds, 'U'), per(ds, 'U2')
    for m, lam in (('RL30', 30), ('RL', 100)):
        r = per(ds, m); idx = r.index.intersection(u.index); r, uu, vv = r.loc[idx], u.loc[idx], v.loc[idx]
        lo, hi = ci(r.gap - uu.gap); b = max(abs(lo), abs(hi)) / abs(uu.gap.mean()); df = r.flip_U - vv.flip_U
        rows.append(f'| {lab} | {z(uu.routing.mean())} / {z(uu.within.mean())} / {z(uu.gap.mean())} | {lam} | {z(r.routing.mean())} / {z(r.within.mean())} / {z(r.gap.mean())} | '
                    f'{r.gap.mean() / uu.gap.mean():.2f} | [{z(lo)}, {z(hi)}] ({b:.2f}) | {uu.te_fdp.mean():.3f} / {r.te_fdp.mean():.3f} | {100 * r.flip_U.mean():.1f}% / {100 * vv.flip_U.mean():.1f}% ({fp(nbp(df))}) |')
open(f'{OUT}/acsx_disp.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
rows = ['| **Task, group** | **λ** | **acc. T / RW** | **FDP T / RW** | **abs. score gap T / RW** | $C_{RW}$ **T / RW** ($p$) | **within-cell gap T / RW** ($p$) |', '|---|---|---|---|---|---|---|']
for ds, lab in avail:
    for lam in (3, 10, 30):
        t, w = per(ds, f'T{lam}'), per(ds, f'RW{lam}'); idx = t.index.intersection(w.index); t, w = t.loc[idx], w.loc[idx]
        rows.append(f'| {lab} | {lam} | {t.te_acc.mean():.3f} / {w.te_acc.mean():.3f} | {t.te_fdp.mean():.3f} / {w.te_fdp.mean():.3f} | {t.gap.abs().mean():.3f} / {w.gap.abs().mean():.3f} | '
                    f'{t.K.mean():.3f} / {abs(w.K.mean()):.3f} ({fp(nbp(t.K - w.K))}) | {t.sub_mean.mean():.3f} / {w.sub_mean.mean():.3f} ({fp(nbp(t.sub_mean - w.sub_mean))}) |')
open(f'{OUT}/acsx_comp.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
rows = ['| **Task, group** | **MoE U:** $\\mathcal R$ / $\\mathcal W$ / **gap** | **MoE RL (λ=100):** $\\mathcal R$ / $\\mathcal W$ / **gap** | **retained** | **Δ$\\mathcal R$** ($p$) | **FDP U / RL / T10** | **acc. U / RL / T10** |', '|---|---|---|---|---|---|---|']
for ds, lab in SETS:
    u, r, t = per(ds, 'MoE-U'), per(ds, 'MoE-RL'), per(ds, 'MoE-T10')
    if not len(r): continue
    idx = r.index.intersection(u.index); u, r, t = u.loc[idx], r.loc[idx], t.loc[t.index.intersection(idx)]
    rows.append(f'| {lab} | {z(u.routing.mean())} / {z(u.within.mean())} / {z(u.gap.mean())} | {z(r.routing.mean())} / {z(r.within.mean())} / {z(r.gap.mean())} | {r.gap.mean() / u.gap.mean():.2f} | '
                f'{z((r.routing - u.routing).mean())} ({fp(nbp(r.routing - u.routing))}) | {u.te_fdp.mean():.3f} / {r.te_fdp.mean():.3f} / {t.te_fdp.mean():.3f} | {u.te_acc.mean():.3f} / {r.te_acc.mean():.3f} / {t.te_acc.mean():.3f} |')
open(f'{OUT}/acsx_moe.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
# where the decisions change: rule-local model minus unconstrained model of the same split
rows = ['| **Task, group** | **λ** | **Δ acc.** | **Δ AUC** | **Δ mean score** $G$ / $\\neg G$ | **changed decisions** $G$ / $\\neg G$ | **reseeded U2: changed decisions** $G$ / $\\neg G$ |', '|---|---|---|---|---|---|---|']
for ds, lab in avail:
    u, v = per(ds, 'U'), per(ds, 'U2')
    for m, lam in (('RL30', 30), ('RL', 100)):
        r = per(ds, m); idx = r.index.intersection(u.index); r, uu, vv = r.loc[idx], u.loc[idx], v.loc[idx]
        rows.append(f'| {lab} | {lam} | {z((r.te_acc - uu.te_acc).mean(), "{:+.4f}")} | {z((r.te_auc - uu.te_auc).mean(), "{:+.4f}")} | {z(r.dscore_G.mean(), "{:+.4f}")} / {z(r.dscore_N.mean(), "{:+.4f}")} | '
                    f'{100 * r.flip_U_G.mean():.1f}% / {100 * r.flip_U_N.mean():.1f}% | {100 * vv.flip_U_G.mean():.1f}% / {100 * vv.flip_U_N.mean():.1f}% |')
open(f'{OUT}/acsx_shift.md', 'w').write(neg('\n'.join(rows)) + '\n'); print('\n'.join(rows))
