"""Synthetic study, linear scenario: retained score gap for rho in {0.3, 0.6, 0.9} (review item B14). rho = 0 is
omitted because the unconstrained gap is then about zero and the ratio undefined. Writes paper_v4/tables/synthrho.md."""
import os, glob, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(__file__), '..', 'results'); OUT = os.path.join(os.path.dirname(__file__), '..', 'paper_v4', 'tables')
d = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/synth_[0-9]*.csv')])
rows = ['| $\\rho$ | **Antecedents** | $L$ | $\\Delta_0$ | **Retained, rule-local** $\\lambda=100$ | **Retained, total** $\\lambda=100$ | $|\\mathcal W|$ **after rule-local** |', '|---|---|---|---|---|---|---|']
for rho in (0.3, 0.6, 0.9):
    for mode in ('train', 'fixed'):
        for L in sorted(d[(d['mode'] == mode)].L.unique()):
            g = d[(d.rho == rho) & (d['mode'] == mode) & (d.L == L)]
            b = g[(g.fair == 'rule') & (g.lam == 0)].set_index('seed'); rl = g[(g.fair == 'rule') & (g.lam == 100)].set_index('seed')
            tt = g[(g.fair == 'total') & (g.lam == 100)].set_index('seed')
            if b.empty or rl.empty: continue
            r1 = (rl.delta / b.delta).dropna(); r2 = (tt.delta / b.delta).dropna()
            rows.append(f'| {rho} | {"trainable" if mode == "train" else "fixed"} | {int(L)} | {b.delta.mean():+.3f} | {r1.mean():.2f} ± {r1.std():.2f} | '
                        f'{"—" if r2.empty else f"{r2.mean():.2f} ± {r2.std():.2f}"} | {rl.within.abs().mean():.4f} |')
import re
open(f'{OUT}/synthrho.md', 'w').write(re.sub(r'(?<![A-Za-z0-9])-(?=\d)', '−', '\n'.join(rows)) + '\n'); print('\n'.join(rows))
