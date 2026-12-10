"""Plain protocol on real data (log-loss and rule-local penalty only, 100 epochs, last iterate; align.py, 10 splits):
review item B4. Writes paper_v4/tables/plainreal.md."""
import os, re, pandas as pd
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
rows = ['| **Dataset** | **Penalty** | $\\mathcal R$ | $\\mathcal W$ | **score-level gap** | **FDP (decisions)** | **Accuracy** |', '|---|---|---|---|---|---|---|']
for ds in ['COMPAS', 'Adult']:
    d = pd.read_csv(f'{R}/align_real_{ds}.csv'); g = d.groupby('lam')[['routing', 'within', 'score_gap', 'te_fdp', 'te_acc']].mean()
    for lam, r in g.iterrows():
        rows.append(f'| {ds} | {"none" if lam == 0 else f"rule-local, λ={int(lam)}"} | {r.routing:+.3f} | {r.within:+.3f} | {r.score_gap:+.3f} | {r.te_fdp:.3f} | {r.te_acc:.3f} |')
s = re.sub(r'(?<![A-Za-z0-9])-(?=\d)', '−', '\n'.join(rows)).replace('+0.000', '0.000').replace('−0.000', '0.000')
open(f'{OUT}/plainreal.md', 'w').write(s + '\n'); print(s)
