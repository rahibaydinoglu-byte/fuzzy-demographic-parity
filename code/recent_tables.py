"""Tables for the recent in-processing baselines (recent.py) and the grid-extension sensitivity analysis (extend.py).
Writes paper_v4/tables/recent.md (main text), recent_op.md and gridext.md (supplement), results/tables/recent_*.csv.
Protocol as in the main comparison: HV (7) of the test accuracy-FDP front; operating point = highest validation accuracy
with validation FDP <= 0.05 (else smallest validation FDP); dataset-level Wilcoxon + Holm over the N = 8 main datasets;
AdultAge (fuzzy group young on Adult) reported separately with the Nadeau-Bengio test over its 10 splits, Holm-adjusted."""
import os, glob, json, re, numpy as np, pandas as pd
from decimal import Decimal, ROUND_HALF_UP
from scipy import stats
from analyze_revision import hypervolume
from data import LOADERS
R = os.path.join(os.path.dirname(__file__), '..', 'results'); T = f'{R}/tables'
OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
DS = ['German', 'Student', 'COMPAS', 'Default', 'Bank', 'Adult', 'Diabetes', 'CensusKDD']
DSN = {'CensusKDD': 'Census-KDD'}
NEW = ['fairret-norm', 'fairret-kl', 'GDP', 'DiffDP', 'HSIC']
NAME = {'ZadehNet': 'FairTSK', 'DNN+FDP': 'DNN+FDP', 'fairret-norm': 'fairret (ℓ1)', 'fairret-kl': 'fairret (KL)',
        'GDP': 'GDP', 'DiffDP': 'DiffDP', 'HSIC': 'HSIC', 'ZadehNet0': 'FairTSK-0', 'ExpGrad': 'Exp. Gradient',
        'AdvDebias': 'Adv. debiasing'}
OLDMEM = {'ZadehNet': ['ZadehNet-noFair', 'ZadehNet'], 'ZadehNet0': ['ZadehNet0-noFair', 'ZadehNet0'],
          'DNN+FDP': ['DNN', 'DNN+FDP'], 'ExpGrad': ['ExpGrad'], 'AdvDebias': ['AdvDebias']}
def r3(x):
    v = str(Decimal(str(round(float(x), 6))).quantize(Decimal('0.001'), ROUND_HALF_UP)); return '0.000' if v == '-0.000' else v
def w(name, s):
    s = re.sub(r'(?<![A-Za-z0-9])-(?=\d)', '−', s); open(f'{OUT}/{name}.md', 'w').write(s.strip() + '\n')
def nb(d, ratio=0.2 / 0.6):
    d = np.asarray(d, float); k = len(d); se = np.sqrt((1 / k + ratio) * d.var(ddof=1))
    return 1.0 if se == 0 else float(2 * stats.t.sf(abs(d.mean() / se), k - 1))
def holm(p):
    order = sorted(p, key=p.get); out = {}; run = 0
    for i, k in enumerate(order): run = max(run, min(1, (len(order) - i) * p[k])); out[k] = run
    return out
def pfmt(p): return '< 0.001' if p < 0.0005 else r3(p)

MALL = pd.read_csv(f'{R}/main_all.csv')
def load(ds, ext):
    M = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/main_{ds}_[0-9]*.csv'))]) if ds == 'AdultAge' else MALL[MALL.dataset == ds]
    N = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/recent_{ds}_*.csv'))])
    if ext:
        for pre in ('ext', 'ext2'):
            fe = sorted(glob.glob(f'{R}/{pre}_{ds}_*.csv'))
            if fe:
                E = pd.concat([pd.read_csv(f) for f in fe]); N = pd.concat([N, E[E.method.isin(NEW)]]); M = pd.concat([M, E[~E.method.isin(NEW)]])
    return M, N

def families(ext):
    rows = []
    for ds in DS + ['AdultAge']:
        M, N = load(ds, ext); y = LOADERS[ds]()[1]; maj = max(y.mean(), 1 - y.mean())
        for seed in sorted(N.seed.unique()):
            g0 = M[M.seed == seed]; dnn = g0[g0.method == 'DNN']
            fam = {k: g0[g0.method.isin(v)] for k, v in OLDMEM.items()}
            for m in NEW: fam[m] = pd.concat([dnn, N[(N.seed == seed) & (N.method == m)]])
            for f, gf in fam.items():
                gf = gf.reset_index(drop=True); ok = gf[gf.va_fdp <= 0.05]
                s_ = ok.loc[ok.va_acc.idxmax()] if len(ok) else gf.loc[gf.va_fdp.idxmin()]
                rows.append(dict(ds=ds, seed=seed, family=f, npts=len(gf), hv=hypervolume(list(zip(gf.te_acc, gf.te_fdp)), maj),
                                 acc=s_.te_acc, fdp=s_.te_fdp, eo=s_.te_eo, feasible=len(ok) > 0))
    return pd.DataFrame(rows)

def compare(F, fams):
    """dataset-level Wilcoxon (N = 8) and AdultAge Nadeau-Bengio, FairTSK minus each family, Holm-adjusted."""
    D = F[F.ds.isin(DS)].groupby(['ds', 'family']).hv.mean().unstack()
    comp = [f for f in fams if f != 'ZadehNet']
    pw = holm({f: stats.wilcoxon(D['ZadehNet'] - D[f]).pvalue for f in comp})
    A = F[F.ds == 'AdultAge'].pivot(index='seed', columns='family', values='hv')
    pa = holm({f: nb(A['ZadehNet'] - A[f]) for f in comp})
    fr = stats.friedmanchisquare(*[D[f] for f in fams]).pvalue
    rk = D[fams].rank(axis=1, ascending=False).mean()
    return D, A, pw, pa, fr, rk

if __name__ == '__main__':
    F0 = families(False); F0.to_csv(f'{T}/recent_fam_base.csv', index=False)
    fams = ['ZadehNet', 'DNN+FDP'] + NEW
    D, A, pw, pa, fr, rk = compare(F0, fams)
    S = F0.groupby(['ds', 'family']).hv.agg(['mean', 'std'])
    # main-text table: HV per dataset (rows = methods), dataset-level summary, AdultAge
    hdr = '| **Method** | ' + ' | '.join(f'**{DSN.get(d, d)}**' for d in DS) + ' | **Mean rank** | **Δ HV, wins** ($p_{Holm}$) | **Adult, *young*** | **Δ HV** ($p_{Holm}$) |'
    out = [hdr, '|---|' + '---|' * (len(DS) + 4)]
    best = {d: max(float(r3(S.loc[(d, f), 'mean'])) for f in fams) for d in DS + ['AdultAge']}
    def cell(d, f):
        c = r3(S.loc[(d, f), 'mean']); return f'**{c}**' if float(c) == best[d] else c
    for f in fams:
        if f == 'ZadehNet': dl, da = '—', '—'
        else:
            dd = D['ZadehNet'] - D[f]; dl = f"{dd.mean():+.3f}, {int((dd > 0).sum())}/8 ({pfmt(pw[f])})"
            da = f"{(A['ZadehNet'] - A[f]).mean():+.3f} ({pfmt(pa[f])})"
        out.append(f"| {NAME[f]} | " + ' | '.join(cell(d, f) for d in DS) + f" | {rk[f]:.2f} | {dl} | {cell('AdultAge', f)} | {da} |")
    w('recent', '\n'.join(out))
    # supplement: operating points at eps = 0.05 (acc / FDP), feasibility share
    OP = F0.groupby(['ds', 'family'])[['acc', 'fdp', 'feasible']].mean()
    out = ['| **Method** | ' + ' | '.join(f'**{DSN.get(d, d)}**' for d in DS + ['AdultAge']).replace('**AdultAge**', '**Adult, *young***') + ' |',
           '|---|' + '---|' * (len(DS) + 1)]
    for f in fams:
        cells = []
        for d in DS + ['AdultAge']:
            a, p, fe = OP.loc[(d, f)]; cells.append(f"{r3(a)} / {r3(p)}" + ('' if fe == 1 else f" ({int(round(fe * 10 if d not in ('Diabetes', 'CensusKDD') else fe * 5))}/{10 if d not in ('Diabetes', 'CensusKDD') else 5})"))
        out.append(f"| {NAME[f]} | " + ' | '.join(cells) + ' |')
    w('recent_op', '\n'.join(out))
    print('BASE  Friedman p', round(fr, 3)); print('ranks', rk.round(2).to_dict())
    print('Wilcoxon Holm', {k: round(v, 3) for k, v in pw.items()}); print('AdultAge NB Holm', {k: round(v, 3) for k, v in pa.items()})
    print(S['mean'].unstack()[fams].round(3).to_string())
    # sensitivity: symmetric grid extension for every family with a trade-off parameter
    have2 = len(glob.glob(f'{R}/ext2_*.csv')) > 0
    if have2:
        F1 = families(True); F1.to_csv(f'{T}/recent_fam_ext.csv', index=False)
        allf = ['ZadehNet', 'ZadehNet0', 'DNN+FDP', 'ExpGrad', 'AdvDebias'] + NEW
        out = ['| **Method** | **Extended on** | **Mean HV, 8 datasets: fixed → extended** | **Mean rank: fixed → extended** | **Δ HV vs FairTSK, wins** ($p_{Holm}$), **extended** | **Adult, *young*: HV fixed → extended** | **Δ HV** ($p_{Holm}$), **extended** |',
               '|---|---|---|---|---|---|---|']
        r0 = compare(F0, allf); r1 = compare(F1, allf)
        ext_on = F1.merge(F0, on=['ds', 'seed', 'family'], suffixes=('', '_0')); ext_on = ext_on[ext_on.npts > ext_on.npts_0]
        for f in allf:
            on = ', '.join(DSN.get(d, d).replace('AdultAge', 'Adult (*young*)') for d in DS + ['AdultAge'] if ((ext_on.family == f) & (ext_on.ds == d)).any()) or '—'
            if f == 'ZadehNet': dl, da = '—', '—'
            else:
                dd = r1[0]['ZadehNet'] - r1[0][f]; dl = f"{dd.mean():+.3f}, {int((dd > 0).sum())}/8 ({pfmt(r1[2][f])})"
                da = f"{(r1[1]['ZadehNet'] - r1[1][f]).mean():+.3f} ({pfmt(r1[3][f])})"
            out.append(f"| {NAME[f]} | {on} | {r3(r0[0][f].mean())} → {r3(r1[0][f].mean())} | {r0[5][f]:.2f} → {r1[5][f]:.2f} | {dl} | {r3(r0[1][f].mean())} → {r3(r1[1][f].mean())} | {da} |")
        w('gridext', '\n'.join(out))
        print('EXT  Friedman p fixed', round(r0[4], 3), 'extended', round(r1[4], 3))
        print('ranks ext', r1[5].round(2).to_dict()); print('Wilcoxon Holm ext', {k: round(v, 3) for k, v in r1[2].items()})
        print('AdultAge NB Holm ext', {k: round(v, 3) for k, v in r1[3].items()})
        print('feasible share ext (AdultAge):', F1[F1.ds == 'AdultAge'].groupby('family').feasible.mean().round(1).to_dict())
