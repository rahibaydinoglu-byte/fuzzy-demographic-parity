"""Run counts of the synthetic study (results/synth_*.csv: linear scenario; synth2_*.csv: nonlinear scenario).
Writes paper_v4/tables/synthcount.md."""
import os, glob, pandas as pd
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
fr = []
for pat, sc in (('synth_[0-9].csv', 'linear'), ('synth2_[0-9].csv', 'nonlinear')):
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{R}/{pat}'))]); d['sc'] = sc; fr.append(d)
a = pd.concat(fr)
MODE = {'train': 'first-order, trainable antecedents', 'fixed': 'first-order, fixed antecedents', 'zero': 'zero-order, trainable antecedents', 'fixedzero': 'zero-order, fixed antecedents'}
def kind(r):
    if r.fair == 'total': return f'total penalty (λ = {r.lam:g})'
    if r.mode in ('zero', 'fixedzero'): return 'no penalty (W = 0 by construction)'
    return 'no penalty' if r.lam == 0 else f'rule-local penalty (λ = {r.lam:g})'
a['kind'] = a.apply(kind, axis=1)
a['Ls'] = a.groupby(['sc', 'rho', 'mode', 'kind']).L.transform(lambda x: ', '.join(str(int(v)) for v in sorted(x.unique())))
rows = ['| **Scenario** | **ρ** | **Rule base** | **L** | **Training** | **Runs** |', '|---|---|---|---|---|---|']
for (sc, mode, k, Ls), g in a.groupby(['sc', 'mode', 'kind', 'Ls'], sort=True):
    rhos = ', '.join(f'{x:g}' for x in sorted(g.rho.unique()))
    rows.append(f'| {sc} | {rhos} | {MODE[mode]} | {Ls} | {k} | {len(g)} |')
rows.append(f'| **Total** | | | | | **{len(a)}** |')
open(f'{OUT}/synthcount.md', 'w').write('\n'.join(rows) + '\n'); print('\n'.join(rows))
