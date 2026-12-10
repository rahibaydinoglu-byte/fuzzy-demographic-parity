"""Per-split summary of Exponentiated Gradient with a LightGBM base learner (egb.py results) for Table S11:
HV of its 4-point test front, the operating point at validation FDP <= 0.05 (else smallest validation FDP), and the
HV of Exponentiated Gradient (LR) and FairTSK on the same split (main_all.csv). Writes results/tables/r6_egb_perseed.csv."""
import os, glob, numpy as np, pandas as pd
from analyze_revision import hypervolume
from data import LOADERS
R = os.path.join(os.path.dirname(__file__), '..', 'results'); T = f'{R}/tables'
main = pd.read_csv(f'{R}/main_all.csv'); rows = []; maj = {}
for f in sorted(glob.glob(f'{R}/egb_*_[0-9]*.csv')):
    g = pd.read_csv(f); ds, seed = g.dataset.iloc[0], int(g.seed.iloc[0])
    if ds not in maj: y = LOADERS[ds]()[1]; maj[ds] = max(y.mean(), 1 - y.mean())
    ok = g[g.va_fdp <= 0.05]; op = ok.loc[ok.va_acc.idxmax()] if len(ok) else g.loc[g.va_fdp.idxmin()]
    m = main[(main.dataset == ds) & (main.seed == seed)]
    hv = lambda d: hypervolume(list(zip(d.te_acc, d.te_fdp)), maj[ds])
    rows.append(dict(dataset=ds, seed=seed, hv_egb=hv(g), acc=op.te_acc, fdp=op.te_fdp, hv_eg=hv(m[m.method == 'ExpGrad']),
                     hv_tsk=hv(m[m.method.isin(['ZadehNet-noFair', 'ZadehNet'])]), npts=len(g), feas=bool(len(ok))))
pd.DataFrame(rows).to_csv(f'{T}/r6_egb_perseed.csv', index=False); print(len(rows), 'rows')
