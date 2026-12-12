"""Lower bound of Theorem 2(iv) on the routing term in the synthetic study (rho = 0.6, trainable antecedents,
rule-local penalty lambda = 100), with epsilon_Omega bounded by the zero-order excess risk. Prints the bound and |R|."""
import os, glob, numpy as np, pandas as pd
R = os.path.join(os.path.dirname(__file__), '..', 'results')
for pat, sc in (('synth_[0-9].csv', 'linear'), ('synth2_[0-9].csv', 'nonlinear')):
    d = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/{pat}')]); d = d[d.rho == 0.6]
    z = d[d['mode'] == 'zero'].groupby('L').kl.mean()
    r = d[(d['mode'] == 'train') & (d.fair == 'rule') & (d.lam == 100)].groupby('L')[['delta_bayes', 'routing', 'kappa', 'pi']].mean()
    for L in [2, 4, 8, 16, 32]:
        e = z[L]; x = r.loc[L]; cert = x.kappa * np.sqrt(e / (2 * x.pi * (1 - x.pi))); w = np.sqrt(e / 100)
        print(f'{sc:9s} L={L:2d} eps0={e:.3f} |Delta(eta)|={abs(x.delta_bayes):.3f} slack(ii)={cert:.3f} slack(iii)={w:.3f} '
              f'bound(iv)={abs(x.delta_bayes) - cert - w:+.3f} |R|={abs(x.routing):.3f}')
