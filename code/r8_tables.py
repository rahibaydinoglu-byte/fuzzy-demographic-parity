"""Round 8 tables: the share penalty (Section 4.4) against the total penalty on FairTSK, and the mixture-of-experts
controls on all datasets. Reads results/r8_{dataset}_{seed}.csv (round8.py).
Families (six configurations each): total = unconstrained + total penalty, lambda in {1,3,10,30,100}; share = unconstrained +
share penalty, same grid. Per family and split: HV (eq. 9) of the test front and of the validation-selected front,
operating point at validation FDP <= 0.05 (else the smallest validation FDP) with its compensation C and largest rule share.
Dataset-level Wilcoxon (N = 8), Adult with young (AdultAge) by the Nadeau-Bengio test over 10 splits.
Writes paper_v4/tables/{share,share_op,moe2}.md and results/tables/r8_*.csv."""
import os, glob, json, re, numpy as np, pandas as pd
from decimal import Decimal, ROUND_HALF_UP
from scipy import stats
from analyze_revision import hypervolume
from data import LOADERS
R = os.path.join(os.path.dirname(__file__), '..', 'results'); T = f'{R}/tables'
OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
DS = ['German', 'Student', 'COMPAS', 'Default', 'Bank', 'Adult', 'Diabetes', 'CensusKDD']
DSN = {'CensusKDD': 'Census-KDD', 'AdultAge': 'Adult, *young*'}
def r3(x):
    v = str(Decimal(str(round(float(x), 6))).quantize(Decimal('0.001'), ROUND_HALF_UP)); return '0.000' if v == '-0.000' else v
def w(name, s): open(f'{OUT}/{name}.md', 'w').write(re.sub(r'(?<![A-Za-z0-9])-(?=\d)', '−', s).strip() + '\n')
def nb(d, ratio=0.2 / 0.6):
    d = np.asarray(d, float); se = np.sqrt((1 / len(d) + ratio) * d.var(ddof=1)); return 1.0 if se == 0 else float(2 * stats.t.sf(abs(d.mean() / se), len(d) - 1))
def pf(p): return '< 0.001' if p < 0.0005 else r3(p)
def valfront(g):
    pts = g[['va_acc', 'va_fdp']].values
    keep = [i for i, (a, f) in enumerate(pts) if not ((pts[:, 0] >= a) & (pts[:, 1] <= f) & ((pts[:, 0] > a) | (pts[:, 1] < f))).any()]
    return g.iloc[keep]

A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r8_*_[0-9]*.csv'))], ignore_index=True)
A['lam'] = A.cfg.apply(lambda c: json.loads(c)['lam'])
ALL = [d for d in DS + ['AdultAge'] if d in set(A.dataset)]
maj = {d: (lambda y: max(y.mean(), 1 - y.mean()))(LOADERS[d]()[1]) for d in ALL}
# ---------------- share vs total penalty on FairTSK
rows = []
for (ds, seed), g in A[A.model == 'TSK'].groupby(['dataset', 'seed']):
    u = g[g.method == 'unconstrained']
    for fam in ('total', 'share'):
        gf = pd.concat([u, g[g.method == fam]]).reset_index(drop=True); ok = gf[gf.va_fdp <= 0.05]
        op = ok.loc[ok.va_acc.idxmax()] if len(ok) else gf.loc[gf.va_fdp.idxmin()]; vf = valfront(gf)
        rows.append(dict(ds=ds, seed=seed, family=fam, hv=hypervolume(list(zip(gf.te_acc, gf.te_fdp)), maj[ds]),
                         hvv=hypervolume(list(zip(vf.te_acc, vf.te_fdp)), maj[ds]), acc=op.te_acc, fdp=op.te_fdp, C=op.compensation,
                         smax=op.share_max, sabs=op.share_abs, lam=op.lam, feas=len(ok) > 0))
F = pd.DataFrame(rows); F.to_csv(f'{T}/r8_share_perseed.csv', index=False)
M = F.groupby(['ds', 'family']).mean(numeric_only=True)
# all-lambda summary: mean compensation and largest share by lambda (the audit view)
L = A[A.model == 'TSK'].groupby(['dataset', 'method', 'lam'])[['te_acc', 'te_fdp', 'routing', 'within', 'compensation', 'share_max', 'share_abs']].mean()
L.to_csv(f'{T}/r8_share_bylam.csv')
out = ['| **Dataset** | **HV test: total / share** | **HV val.-selected: total / share** | **acc / FDP at** $\\epsilon = 0.05$**: total** | **share** | **C at op. point: total / share** | **max share at op. point: total / share** |',
       '|---|---|---|---|---|---|---|']
for d in ALL:
    t, s = M.loc[(d, 'total')], M.loc[(d, 'share')]
    out.append(f'| {DSN.get(d, d)} | {r3(t.hv)} / {r3(s.hv)} | {r3(t.hvv)} / {r3(s.hvv)} | {r3(t.acc)} / {r3(t.fdp)} | {r3(s.acc)} / {r3(s.fdp)} | {r3(t.C)} / {r3(s.C)} | {r3(t.smax)} / {r3(s.smax)} |')
P = F[F.ds.isin(DS)].pivot_table(index='ds', columns='family', values=['hv', 'hvv', 'acc', 'C', 'smax'])
tests = {}
for m in ['hv', 'hvv', 'acc', 'C', 'smax']:
    dd = P[(m, 'share')] - P[(m, 'total')]
    tests[m] = (dd.mean(), int((dd > 0).sum()), int((dd < 0).sum()), stats.wilcoxon(dd).pvalue if (dd != 0).any() else 1.0)
if 'AdultAge' in ALL:
    G = F[F.ds == 'AdultAge'].pivot(index='seed', columns='family', values=['hv', 'C', 'smax'])
    tests['AdultAge'] = {m: ((G[(m, 'share')] - G[(m, 'total')]).mean(), nb(G[(m, 'share')] - G[(m, 'total')])) for m in ['hv', 'C', 'smax']}
w('share', '\n'.join(out))
print('share vs total, dataset level (share minus total: mean, #share larger, #smaller, Wilcoxon p):')
for k, v in tests.items(): print(' ', k, v)
print(L.round(4).to_string())
# ---------------- mixture-of-experts controls
out = ['| **Dataset** | **Model** | **unconstrained:** $\\mathcal R$ / $\\mathcal W$ / FDP / C | **rule-local, λ=100** | **total, λ=10** | **share, λ=10** |', '|---|---|---|---|---|---|']
E = A[A.model != 'TSK'].groupby(['dataset', 'model', 'method'])[['routing', 'within', 'te_fdp', 'compensation', 'te_acc']].mean()
E.to_csv(f'{T}/r8_moe.csv')
MN = {'MoE-linear': 'linear gate', 'MoE-MLP-top2': 'MLP experts, top-2'}
for d in ALL:
    for mdl in ['MoE-linear', 'MoE-MLP-top2']:
        if (d, mdl, 'unconstrained') not in E.index: continue
        cell = lambda me: ' / '.join(r3(E.loc[(d, mdl, me), c]) for c in ['routing', 'within', 'te_fdp', 'compensation'])
        out.append(f'| {DSN.get(d, d)} | {MN[mdl]} | {cell("unconstrained")} | {cell("rule")} | {cell("total")} | {cell("share")} |')
w('moe2', '\n'.join(out))
# displacement tally for MoE: retained score gap under the rule-local penalty, change of R across splits
S = A[A.model != 'TSK'].copy(); S['gap'] = S.routing + S.within; res = []
for (d, mdl), g in S.groupby(['dataset', 'model']):
    u = g[g.method == 'unconstrained'].set_index('seed'); r = g[g.method == 'rule'].set_index('seed')
    ret = r.gap.mean() / u.gap.mean() if abs(u.gap.mean()) >= 0.005 else np.nan
    res.append(dict(ds=d, model=mdl, gap0=u.gap.mean(), ret=ret, dR=(r.routing - u.routing).mean(), pR=nb(r.routing - u.routing),
                    dabsgap=(r.gap.abs() - u.gap.abs()).mean(), pgap=nb(r.gap.abs() - u.gap.abs()), dfdp=(r.te_fdp - u.te_fdp).mean(),
                    dacc=(r.te_acc - u.te_acc).mean(), C_tot=g[g.method == 'total'].compensation.mean(), C_sh=g[g.method == 'share'].compensation.mean(),
                    fdp_tot=g[g.method == 'total'].te_fdp.mean(), fdp_sh=g[g.method == 'share'].te_fdp.mean(),
                    acc_tot=g[g.method == 'total'].te_acc.mean(), acc_sh=g[g.method == 'share'].te_acc.mean()))
res = pd.DataFrame(res); res.to_csv(f'{T}/r8_moe_tally.csv', index=False); print(res.round(3).to_string())
# ---------------- compensation along the lambda grid: paired tests and figure
TS = A[A.model == 'TSK'].copy(); TS['gapabs'] = (TS.routing + TS.within).abs(); out = []
for d in ALL:
    for lam in [1, 3, 10, 30, 100]:
        t = TS[(TS.dataset == d) & (TS.method == 'total') & (TS.lam == lam)].set_index('seed')
        s = TS[(TS.dataset == d) & (TS.method == 'share') & (TS.lam == lam)].set_index('seed')
        out.append(dict(ds=d, lam=lam, C_tot=t.compensation.mean(), C_sh=s.compensation.mean(), p_C=nb(t.compensation - s.compensation),
                        gap_tot=t.gapabs.mean(), gap_sh=s.gapabs.mean(), fdp_tot=t.te_fdp.mean(), fdp_sh=s.te_fdp.mean(),
                        acc_tot=t.te_acc.mean(), acc_sh=s.te_acc.mean(), p_acc=nb(t.te_acc - s.te_acc), p_fdp=nb(t.te_fdp - s.te_fdp)))
CL = pd.DataFrame(out); CL.to_csv(f'{T}/r8_comp_bylam.csv', index=False); print(CL.round(3).to_string())
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FIG = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'figures')
sel = ['Adult', 'AdultAge', 'COMPAS', 'Default']
fig, axs = plt.subplots(2, 2, figsize=(5.2, 4.6), sharex=True)   # drawn at the text width
for ax, d in zip(axs.ravel(), sel):
    g = CL[CL.ds == d]
    ax.plot(g.lam, g.C_tot, 'o-', color='C3', label='compensation $C$, total penalty')
    ax.plot(g.lam, g.C_sh, 's-', color='C0', label='compensation $C$, share penalty')
    ax.plot(g.lam, g.gap_tot, ':', color='C3', label='|score-level gap|, total')
    ax.plot(g.lam, g.gap_sh, ':', color='C0', label='|score-level gap|, share')
    ax.set_xscale('log'); ax.set_title(DSN.get(d, d).replace('*', '')); ax.set_xlabel('λ'); ax.grid(alpha=.3)
axs[0, 0].set_ylabel('test, mean over splits'); axs[1, 0].set_ylabel('test, mean over splits')
h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=2, fontsize=8, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(f'{FIG}/fig_compensation.png', dpi=200); fig.savefig(f'{FIG}/fig_compensation.pdf')
out = ['| **Dataset** | **λ** | **C: total / share** ($p$) | **abs. score-level gap: total / share** | **accuracy: total / share** ($p$) | **FDP: total / share** ($p$) |', '|---|---|---|---|---|---|']
for _, r in CL.iterrows():
    out.append(f'| {DSN.get(r.ds, r.ds)} | {int(r.lam)} | {r3(r.C_tot)} / {r3(r.C_sh)} ({pf(r.p_C)}) | {r3(r.gap_tot)} / {r3(r.gap_sh)} | {r3(r.acc_tot)} / {r3(r.acc_sh)} ({pf(r.p_acc)}) | {r3(r.fdp_tot)} / {r3(r.fdp_sh)} ({pf(r.p_fdp)}) |')
w('compbylam', '\n'.join(out))
