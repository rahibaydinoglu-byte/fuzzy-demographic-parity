"""Tables and figure for Section 6.6: total, share and split-share penalties on FairTSK (and the mixtures of experts).
Reads results/r9_*.csv (round9.py, all methods, all splits). The rows other than the split-share penalty are checked
against results/r8_*.csv (round8.py) and the split-share rows against results/r9s_*.csv; both must agree to 1e-9.
Compensation per model: the total compensation C_RW = sum_l (|rho_l| + |omega_l|) - |Delta| (column comp_split; stored
as K below), the compensation between rules C = sum_l |s_l| - |Delta| and E = |R| + |W| - |Delta| (compensation between
the routing and the within-rule term); max(C, E) <= C_RW.
Writes paper_v4/tables/{pen3,pen3_bylam,moe3,hvdiff}.md, paper_v4/figures/fig_compensation.{png,pdf}, results/tables/r9_*.csv."""
import os, glob, json, re, numpy as np, pandas as pd
from decimal import Decimal, ROUND_HALF_UP
from scipy import stats
from analyze_revision import hypervolume
from data import LOADERS
R = os.path.join(os.path.dirname(__file__), '..', 'results'); T = f'{R}/tables'
OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables'); FIG = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'figures')
DS = ['German', 'Student', 'COMPAS', 'Default', 'Bank', 'Adult', 'Diabetes', 'CensusKDD']
DSN = {'CensusKDD': 'Census-KDD', 'AdultAge': 'Adult, *young*'}
FAM = ['total', 'share', 'split']; FN = {'total': 'T', 'share': 'S', 'split': 'RW'}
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

A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r9_*_[0-9]*.csv'))], ignore_index=True)
KEY = ['dataset', 'seed', 'model', 'method', 'cfg']; CHK = ['te_acc', 'te_fdp', 'va_acc', 'va_fdp', 'routing', 'within', 'compensation']
r8 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r8_*_[0-9]*.csv'))], ignore_index=True)
r9s = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r9s_*_[0-9]*.csv'))], ignore_index=True)
for ref, sel in ((r8, A.method != 'split'), (r9s, A.method == 'split')):
    m = A[sel].merge(ref, on=KEY, suffixes=('', '_ref'))
    print('reproduction check:', len(m), 'rows matched; max abs difference', max(float((m[c] - m[c + '_ref']).abs().max()) for c in CHK))
assert len(A[A.method != 'split'].merge(r8, on=KEY)) == len(r8)
A['lam'] = A.cfg.apply(lambda c: json.loads(c)['lam'])
A['gapabs'] = (A.routing + A.within).abs(); A['E'] = A.routing.abs() + A.within.abs() - A.gapabs; A['K'] = A.comp_split
assert (A[['compensation', 'E']].max(axis=1) <= A.K + 1e-6).all()
assert not A.duplicated(KEY).any()
ALL = [d for d in DS + ['AdultAge'] if d in set(A.dataset)]
maj = {d: (lambda y: max(y.mean(), 1 - y.mean()))(LOADERS[d]()[1]) for d in ALL}

# ---------------- families on FairTSK (unconstrained + 5 grid values each)
rows = []
for (ds, seed), g in A[A.model == 'TSK'].groupby(['dataset', 'seed']):
    u = g[g.method == 'unconstrained']
    for fam in FAM:
        gf = pd.concat([u, g[g.method == fam]]).reset_index(drop=True); ok = gf[gf.va_fdp <= 0.05]
        op = ok.loc[ok.va_acc.idxmax()] if len(ok) else gf.loc[gf.va_fdp.idxmin()]; vf = valfront(gf)
        rows.append(dict(ds=ds, seed=seed, family=fam, hv=hypervolume(list(zip(gf.te_acc, gf.te_fdp)), maj[ds]),
                         hvv=hypervolume(list(zip(vf.te_acc, vf.te_fdp)), maj[ds]), acc=op.te_acc, fdp=op.te_fdp, eo=op.te_eo,
                         C=op.compensation, E=op.E, K=op.K, lam=op.lam, feas=len(ok) > 0))
F = pd.DataFrame(rows); F.to_csv(f'{T}/r9_fam_perseed.csv', index=False)
M = F.groupby(['ds', 'family']).mean(numeric_only=True)
out = ['| **Dataset** | **HV T** | **HV S** | **HV RW** | **HV val. T** | **HV val. S** | **HV val. RW** | **acc T** | **FDP T** | **acc RW** | **FDP RW** | $C_{RW}$ **T** | $C_{RW}$ **S** | $C_{RW}$ **RW** |',
       '|' + '---|' * 14]
for d in ALL:
    m = {f: M.loc[(d, f)] for f in FAM}
    out.append(f'| {DSN.get(d, d)} | ' + ' | '.join(r3(m[f].hv) for f in FAM) + ' | ' + ' | '.join(r3(m[f].hvv) for f in FAM) +
               f" | {r3(m['total'].acc)} | {r3(m['total'].fdp)} | {r3(m['split'].acc)} | {r3(m['split'].fdp)} | " + ' | '.join(r3(m[f].K) for f in FAM) + ' |')
w('pen3', '\n'.join(out))
P = F[F.ds.isin(DS)].pivot_table(index='ds', columns='family', values=['hv', 'hvv', 'acc', 'K', 'eo'])
print('dataset level (N = 8): a minus b: mean, #a larger, #a smaller, Wilcoxon p')
for a, b in [('split', 'total'), ('split', 'share'), ('share', 'total')]:
    for m in ['hv', 'hvv', 'acc', 'K', 'eo']:
        dd = P[(m, a)] - P[(m, b)]
        print(f'  {a}-{b} {m}: {dd.mean():+.4f} {int((dd > 1e-9).sum())} {int((dd < -1e-9).sum())} p={stats.wilcoxon(dd).pvalue if (dd.abs() > 1e-12).any() else 1.0:.3f}')
G = F[F.ds == 'AdultAge'].pivot(index='seed', columns='family', values=['hv', 'hvv', 'acc', 'fdp', 'K'])
for a, b in [('split', 'total'), ('split', 'share')]:
    print('  AdultAge', a, b, {m: (round((G[(m, a)] - G[(m, b)]).mean(), 4), round(nb(G[(m, a)] - G[(m, b)]), 3)) for m in ['hv', 'hvv', 'acc', 'fdp', 'K']})
# ---------------- per-dataset differences, split-share minus total (supplement)
def nbci(x, level=.95, ratio=0.2 / 0.6):
    x = np.asarray(x, float); k = len(x); se = np.sqrt((1 / k + ratio) * x.var(ddof=1)); t = stats.t.ppf(0.5 + level / 2, k - 1)
    return x.mean(), x.mean() - t * se, x.mean() + t * se
def s4(v): s_ = f'{v:+.3f}'; return '0.000' if s_ in ('+0.000', '-0.000') else s_
out = ['| **Dataset** | **splits** | **HV T** | **Δ HV [95% CI]** | **rel.** | **Δ HV val. [95% CI]** | **Δ acc. [95% CI]** | **Δ FDP [95% CI]** |', '|---|---|---|---|---|---|---|---|']
for d in ALL:
    G = F[F.ds == d].pivot(index='seed', columns='family', values=['hv', 'hvv', 'acc', 'fdp']); cells = []
    for mtr in ['hv', 'hvv', 'acc', 'fdp']:
        mu, lo, hi = nbci(G[(mtr, 'split')] - G[(mtr, 'total')]); cells.append(f'{s4(mu)} [{s4(lo)}, {s4(hi)}]')
        if mtr == 'hv': cells.append(f'{mu / G[("hv", "total")].mean():+.2f}')
    out.append(f'| {DSN.get(d, d)} | {len(G)} | {r3(G[("hv", "total")].mean())} | ' + ' | '.join(cells) + ' |')
w('hvdiff', '\n'.join(out)); print('\n'.join(out))
# ---------------- by lambda (supplement)
TS = A[A.model == 'TSK']; out = []; CL = []
for d in ALL:
    for lam in [1, 3, 10, 30, 100]:
        x = {f: TS[(TS.dataset == d) & (TS.method == f) & (TS.lam == lam)].set_index('seed') for f in FAM}
        r = dict(ds=d, lam=lam)
        for f in FAM: r.update({f'K_{f}': x[f].K.mean(), f'gap_{f}': x[f].gapabs.mean(), f'acc_{f}': x[f].te_acc.mean(), f'fdp_{f}': x[f].te_fdp.mean()})
        r['CRW_split'] = x['split'].comp_split.mean()
        r['C_share'] = x['share'].compensation.mean(); r['E_share'] = x['share'].E.mean()
        r['p_K_split_total'] = nb(x['total'].K - x['split'].K); r['p_acc_split_total'] = nb(x['total'].te_acc - x['split'].te_acc)
        r['p_fdp_split_total'] = nb(x['total'].te_fdp - x['split'].te_fdp); CL.append(r)
CL = pd.DataFrame(CL); CL.to_csv(f'{T}/r9_bylam.csv', index=False)
out = ['| **Dataset** | **λ** | $C_{RW}$ **T** | $C_{RW}$ **S** | $C$ **S** | $E$ **S** | $C_{RW}$ **RW** ($p$) | **gap T** | **gap S** | **gap RW** | **acc T** | **acc RW** ($p$) | **FDP T** | **FDP RW** ($p$) |', '|' + '---|' * 14]
for _, r in CL.iterrows():
    out.append(f"| {DSN.get(r.ds, r.ds)} | {int(r.lam)} | {r3(r.K_total)} | {r3(r.K_share)} | {r3(r.C_share)} | {r3(r.E_share)} | {r3(r.K_split)} ({pf(r.p_K_split_total)}) | {r3(r.gap_total)} | {r3(r.gap_share)} | {r3(r.gap_split)} | "
               f"{r3(r.acc_total)} | {r3(r.acc_split)} ({pf(r.p_acc_split_total)}) | {r3(r.fdp_total)} | {r3(r.fdp_split)} ({pf(r.p_fdp_split_total)}) |")
w('pen3_bylam', '\n'.join(out))
print(CL.round(3).to_string())
# ---------------- mixtures of experts
E = A[A.model != 'TSK'].groupby(['dataset', 'model', 'method'])[['routing', 'within', 'te_fdp', 'K', 'te_acc', 'te_eo']].mean(); E.to_csv(f'{T}/r9_moe.csv')
MN = {'MoE-linear': 'linear gate', 'MoE-MLP-top2': 'MLP experts, top-2'}
out = ['| **Dataset** | **Model** | **unconstrained** | **rule-local, λ=100** | **total, λ=10** | **share, λ=10** | **split-share, λ=10** |', '|---|---|---|---|---|---|---|']
for d in ALL:
    for mdl in MN:
        if (d, mdl, 'unconstrained') not in E.index: continue
        cell = lambda me: ' / '.join(r3(E.loc[(d, mdl, me), c]) for c in ['routing', 'within', 'te_fdp', 'K'])
        out.append(f'| {DSN.get(d, d)} | {MN[mdl]} | ' + ' | '.join(cell(me) for me in ['unconstrained', 'rule', 'total', 'share', 'split']) + ' |')
w('moe3', '\n'.join(out))
print(E.round(3).to_string())
# ---------------- figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 8})
fig, axs = plt.subplots(2, 2, figsize=(5.2, 4.8), sharex=True)
STY = {'total': ('o-', 'C3', 'total penalty'), 'share': ('s-', 'C1', 'share penalty'), 'split': ('^-', 'C0', 'split-share penalty')}
for ax, d in zip(axs.ravel(), ['Adult', 'AdultAge', 'COMPAS', 'Default']):
    g = CL[CL.ds == d]
    for f in FAM:
        mk, col, lab = STY[f]; ax.plot(g.lam, g[f'K_{f}'], mk, color=col, ms=4, label=f'compensation $C_{{RW}}$, {lab}')
    ax.plot(g.lam, g.gap_total, ':', color='0.35', label='|score-level gap| (all three)')
    ax.set_xscale('log'); ax.set_title(DSN.get(d, d).replace('*', '')); ax.grid(alpha=.3)
for ax in axs[1]: ax.set_xlabel('λ')
for ax in axs[:, 0]: ax.set_ylabel('test, mean over splits')
h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, loc='lower center', ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(f'{FIG}/fig_compensation.png', dpi=200); fig.savefig(f'{FIG}/fig_compensation.pdf')
