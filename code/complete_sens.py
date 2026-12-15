"""Sensitivity of the complete/partial displacement classification (|W| <= w and retained score-level gap >= r under the
rule-local penalty) to the thresholds r in {0.8, 0.9, 0.95} and w in {0.001, 0.002, 0.005}. Sources: results/main_all.csv
(eight datasets) and results/r11_*.csv, r13_*.csv (Folktables). Writes paper_v4/tables/completesens.md and results/tables/complete_sens.csv."""
import os, glob, json, pandas as pd
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
DSN = {'CensusKDD': 'Census-KDD', 'ACSIncome': 'ACSIncome CA (sex)', 'ACSIncomeAge': 'ACSIncome CA (*young*)', 'ACSIncomeNY': 'ACSIncome NY (sex)', 'ACSIncomeTX': 'ACSIncome TX (sex)', 'ACSEmployment': 'ACSEmployment CA (sex)'}
d = pd.read_csv(f'{R}/main_all.csv'); d['lam'] = d.cfg.apply(lambda c: json.loads(c).get('lam', 0)); d['gap'] = d.routing + d.within
rows = []
for ds in ['German', 'Student', 'COMPAS', 'Default', 'Bank', 'Adult', 'Diabetes', 'CensusKDD']:
    u = d[(d.dataset == ds) & (d.method == 'ZadehNet-noFair')]
    for lam in (30, 100):
        r = d[(d.dataset == ds) & (d.method == 'ZadehNet-rule') & (d.lam == lam)]; g0 = u.gap.mean()
        rows.append((ds, lam, r.within.mean(), r.gap.mean() / g0 if abs(g0) >= 0.005 else float('nan')))
a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/r11_*_[0-9].csv')) + sorted(glob.glob(f'{R}/r13_*_[0-9].csv'))]); a['gap'] = a.routing + a.within
for ds in ['ACSIncome', 'ACSIncomeAge', 'ACSIncomeNY', 'ACSIncomeTX', 'ACSEmployment']:
    u = a[(a.dataset == ds) & (a.model == 'U')]
    for m, lam in (('RL30', 30), ('RL', 100)):
        r = a[(a.dataset == ds) & (a.model == m)]; g0 = u.gap.mean(); rows.append((ds, lam, r.within.mean(), r.gap.mean() / g0 if abs(g0) >= 0.005 else float('nan')))
t = pd.DataFrame(rows, columns=['dataset', 'lam', 'W', 'retained'])
def cls(r, rt, wt): return '—' if r.retained != r.retained else ('complete' if abs(r.W) <= wt and r.retained >= rt else 'partial')
cfg = [(0.9, 0.002), (0.8, 0.002), (0.95, 0.002), (0.9, 0.001), (0.9, 0.005)]
for rt, wt in cfg: t[f'r{rt}_w{wt}'] = t.apply(lambda r: cls(r, rt, wt), axis=1)
t.to_csv(f'{R}/tables/complete_sens.csv', index=False)
hdr = '| **Dataset** | **λ** | $\\mathcal W$ | **retained** | ' + ' | '.join(f'**{rt} / {wt}**' for rt, wt in cfg) + ' |'
out = [hdr, '|' + '---|' * (4 + len(cfg))]
for _, r in t.iterrows():
    ret = '—' if r.retained != r.retained else f'{r.retained:.2f}'
    w = f'{r.W:+.4f}'.replace('-', '−') if abs(r.W) >= 5e-5 else '0.0000'
    out.append(f'| {DSN.get(r.dataset, r.dataset)} | {r.lam} | {w} | {ret} | ' + ' | '.join(r[f'r{rt}_w{wt}'] for rt, wt in cfg) + ' |')
open(f'{OUT}/completesens.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
