"""Re-evaluation of the randomized baselines (v1.2 correction). Exponentiated Gradient (LR and LightGBM base learners)
and Threshold Optimizer return randomized classifiers; v1.1 thresholded their decision probabilities at 0.5, which
derandomizes them and removes their parity guarantee. This script refits them exactly as run.py / egb.py do and
evaluates expected decisions (run.metrics(..., randomized=True)). Output: results/rand_{dataset}_{seed}.csv.
Then python rand_fix.py --patch replaces the corresponding rows of main_all.csv, main_AdultAge_*.csv and egb_*.csv
(originals kept as *_derand.csv)."""
import sys, os, glob, json, time, warnings, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from fairlearn.postprocessing import ThresholdOptimizer
from data import LOADERS, split_and_encode
from run import metrics
warnings.filterwarnings('ignore')
R = os.path.join(os.path.dirname(__file__), '..', 'results')

def run(name, seeds):
    X, y, s, mu, z, groups, meta = LOADERS[name]()
    for seed in seeds:
        fn = f'{R}/rand_{name}_{seed}.csv'
        if os.path.exists(fn): continue
        sp, _ = split_and_encode(X, y, s, mu, groups, seed, max_train=60000 if name == 'CensusKDD' else None)
        (Xtr, ytr, str_, mutr, _), (Xva, yva, sva, muva, _), (Xte, yte, ste, mute, _) = sp['tr'], sp['va'], sp['te']
        rows = []
        def rec(method, cfg, pva, pte, t):
            r = dict(dataset=name, seed=seed, method=method, cfg=json.dumps(cfg))
            r.update(metrics(pva, yva, sva, muva, 'va_', True)); r.update(metrics(pte, yte, ste, mute, 'te_', True))
            r['train_time'] = time.time() - t; rows.append(r)
        for eps in [0.01, 0.02, 0.05, 0.1]:
            t = time.time()
            eg = ExponentiatedGradient(LogisticRegression(max_iter=2000), DemographicParity(difference_bound=eps), eps=0.01, max_iter=50)
            eg.fit(Xtr, ytr, sensitive_features=str_); rec('ExpGrad', {'eps': eps}, eg._pmf_predict(Xva)[:, 1], eg._pmf_predict(Xte)[:, 1], t)
        t = time.time()
        gb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=seed, n_jobs=1).fit(Xtr, ytr)
        to = ThresholdOptimizer(estimator=gb, constraints='demographic_parity', prefit=True, predict_method='predict_proba')
        to.fit(Xva, yva, sensitive_features=sva)
        rec('ThreshOpt', {}, to._pmf_predict(Xva, sensitive_features=sva)[:, 1], to._pmf_predict(Xte, sensitive_features=ste)[:, 1], t)
        if name != 'AdultAge':
            for eps in [0.01, 0.02, 0.05, 0.1]:
                t = time.time()
                base = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, num_leaves=31, verbose=-1, random_state=seed, n_jobs=1)
                eg = ExponentiatedGradient(base, DemographicParity(difference_bound=eps), eps=0.01, max_iter=50)
                eg.fit(Xtr, ytr, sensitive_features=str_); rec('ExpGrad-GBM', {'eps': eps}, eg._pmf_predict(Xva)[:, 1], eg._pmf_predict(Xte)[:, 1], t)
        pd.DataFrame(rows).to_csv(fn, index=False); print(name, seed, 'done', flush=True)

def patch():
    N = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/rand_*.csv')])
    def rep(df, keep_cols):
        key = ['dataset', 'seed', 'method', 'cfg']; meth = df.method.isin(['ExpGrad', 'ThreshOpt', 'ExpGrad-GBM'])
        new = df[meth][key].merge(N, on=key, how='left')
        assert new.va_acc.notna().all(), 'missing rand rows'
        for c in keep_cols:
            if c not in new: new[c] = np.nan
        return pd.concat([df[~meth], new[df.columns.intersection(new.columns)]]).sort_values(['dataset', 'seed']).reset_index(drop=True)
    for f in [f'{R}/main_all.csv'] + sorted(glob.glob(f'{R}/main_AdultAge_[0-9]*.csv')) + sorted(glob.glob(f'{R}/egb_*.csv')):
        df = pd.read_csv(f); bak = f.replace('.csv', '_derand.csv')
        if not os.path.exists(bak): df.to_csv(bak, index=False)
        else: df = pd.read_csv(bak)
        out = rep(df, df.columns); out = out[df.columns]; out.to_csv(f, index=False)
    print('patched')

if __name__ == '__main__':
    if sys.argv[1] == '--patch': patch()
    else: run(sys.argv[1], [int(a) for a in sys.argv[2:]])
