"""A1 follow-up: re-apply the pre-declared grid-extension rule to ExpGrad after randomized re-evaluation.
AdvDebias rows of ext2 are unaffected (deterministic, same seeds) and are kept. Old ExpGrad ext2 rows are dropped;
ExpGrad is re-extended only where the rule now fires (computed by extend.infeasible_pairs on the patched results)."""
import glob, os, pandas as pd, extend
P = {k: v for k, v in extend.infeasible_pairs().items() if k[1] == 'ExpGrad'}
print('ExpGrad pairs needing extension:', P, flush=True)
R = extend.R
for f in sorted(glob.glob(f'{R}/ext2_*_[0-9].csv')):
    d = pd.read_csv(f); d = d[d.method != 'ExpGrad']; d.to_csv(f, index=False)
extend.PREFIX = 'ext2eg'
for (ds, m), l in sorted(P.items()):
    extend.run(ds, [(m, l)], range(5 if ds in ('Diabetes', 'CensusKDD') else 10))
for f in sorted(glob.glob(f'{R}/ext2eg_*_[0-9].csv')):
    ds_seed = os.path.basename(f)[len('ext2eg_'):]
    tgt = f'{R}/ext2_{ds_seed}'
    base = pd.read_csv(tgt) if os.path.exists(tgt) else pd.DataFrame()
    pd.concat([base, pd.read_csv(f)]).to_csv(tgt, index=False); os.remove(f)
print('ext2 fixed', flush=True)
