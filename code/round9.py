"""adds the split-share penalty (routing and within shares penalised separately) to round 8.
Round 8 (v1.2): the share penalty (Proposition 4), which uses the rule-level decomposition, against the total
penalty, and the mixture-of-experts controls on all datasets.
Per split: FairTSK unconstrained, total penalty and share penalty (lambda in LAMS); a mixture of experts with a linear
softmax gate (Jacobs et al. 1991) and one with MLP experts and top-2 gating (Shazeer et al. 2017), each unconstrained,
with the rule-local penalty (lambda = 100), the total penalty (lambda = 10) and the share penalty (lambda = 10).
For every model: decision metrics (run.metrics), the Theorem 1 terms on test data, and the compensation
C = sum_l |s_l| - |sum_l s_l| of the centred rule shares s_l (Section 4.2), with max_l |s_l|.
Usage: python round8.py DATASET SEED ... -> results/r8_{dataset}_{seed}.csv"""
import sys, os, json, time, warnings, numpy as np, pandas as pd, torch, torch.nn as nn
from data import LOADERS, split_and_encode
from models import ZadehNet, train_torch, predict, rule_terms, share_penalty, split_penalty, fdp_cov
from run import metrics, LAMS
warnings.filterwarnings('ignore'); torch.set_num_threads(1)
R = os.path.join(os.path.dirname(__file__), '..', 'results')

class MoE(nn.Module):
    """Linear softmax gate, sigmoid-linear experts (as in rev3.py)."""
    def __init__(self, d, L=16, seed=0):
        super().__init__(); torch.manual_seed(seed)
        self.gate = nn.Linear(d, L); self.A = nn.Parameter(torch.zeros(L, d)); self.b = nn.Parameter(torch.zeros(L)); self.L = L
        nn.init.normal_(self.gate.weight, std=0.5)
    def forward(self, x, return_parts=False):
        W = torch.softmax(self.gate(x), 1); G = torch.sigmoid(x @ self.A.T + self.b); p = (W * G).sum(1)
        return (p, W, G) if return_parts else p
    def l1(self): return self.A.abs().mean()

class MoEMLP(nn.Module):
    """MLP experts (one hidden layer of H ReLU units each) and sparse top-k gating: the gate logits outside the k
    largest are set to -inf before the softmax (Shazeer et al. 2017)."""
    def __init__(self, d, L=16, H=16, k=2, seed=0):
        super().__init__(); torch.manual_seed(seed)
        self.gate = nn.Linear(d, L); self.k, self.L = k, L
        self.W1 = nn.Parameter(torch.randn(L, d, H) * (2 / d) ** 0.5); self.b1 = nn.Parameter(torch.zeros(L, H))
        self.w2 = nn.Parameter(torch.randn(L, H) * (1 / H) ** 0.5); self.b2 = nn.Parameter(torch.zeros(L))
        nn.init.normal_(self.gate.weight, std=0.5)
    def forward(self, x, return_parts=False):
        logits = self.gate(x); thr = logits.topk(self.k, 1).values[:, -1:]
        W = torch.softmax(logits.masked_fill(logits < thr, float('-inf')), 1)
        h = torch.relu(torch.einsum('nd,ldh->nlh', x, self.W1) + self.b1)
        G = torch.sigmoid((h * self.w2).sum(-1) + self.b2); p = (W * G).sum(1)
        return (p, W, G) if return_parts else p
    def l1(self): return self.W1.abs().mean()

def train_moe(m, Xtr, ytr, mutr, Xva, yva, muva, lam, fair, batch, seed, epochs=100, patience=10):
    """Same objective and protocol as rev3._train (the mixture-of-experts table of Online Resource 1): BCE + penalty + load balancing + l1, Adam lr 1e-2."""
    import torch.nn.functional as F
    torch.manual_seed(seed); T = lambda a: torch.as_tensor(a, dtype=torch.float32)
    Xtr, ytr, mutr, Xva, yva, muva = map(T, (Xtr, ytr, mutr, Xva, yva, muva))
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    def obj(X, y, mu):
        p, W, G = m(X, return_parts=True); p = p.clamp(1e-6, 1 - 1e-6); loss = F.binary_cross_entropy(p, y)
        if lam > 0 and 0 < mu.sum() < len(mu):
            if fair == 'total': loss = loss + lam * fdp_cov(mu, p) ** 2
            elif fair == 'share': loss = loss + lam * share_penalty(mu, W, G, p)
            elif fair == 'split': loss = loss + lam * split_penalty(mu, W, G, p)
            else:
                _, _, mG, mN, rG, rN = rule_terms(mu, W, G); loss = loss + lam * (((mG + mN) / 2) * (rG - rN) ** 2).sum()
        u = W.mean(0); loss = loss + 0.1 * (u * torch.log(u * m.L + 1e-12)).sum() + 1e-2 * m.l1()
        return loss
    best, bs, bad = np.inf, None, 0
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(ytr))
        for i in range(0, len(ytr), batch):
            idx = perm[i:i + batch]
            if len(idx) < 8: continue
            opt.zero_grad(); obj(Xtr[idx], ytr[idx], mutr[idx]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = np.mean([float(obj(Xva[i:i + 4096], yva[i:i + 4096], muva[i:i + 4096])) for i in range(0, len(yva), 4096)])
        if v < best - 1e-5: best, bad, bs = v, 0, {k: t.clone() for k, t in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(bs); m.eval(); return dict(epochs=ep + 1)

def audit(m, X, mu):
    with torch.no_grad():
        P, W, G = [], [], []
        for i in range(0, len(X), 4096):
            p, w, g = m(torch.as_tensor(X[i:i + 4096]), return_parts=True); P.append(p); W.append(w); G.append(g)
        P, W, G = torch.cat(P), torch.cat(W), torch.cat(G)
        ro, wi, mG, mN, rG, rN = rule_terms(torch.as_tensor(mu, dtype=torch.float32), W, G)
        rho = (mG - mN) * ((rG + rN) / 2 - P.mean()); om = (mG + mN) / 2 * (rG - rN); s = rho + om
    return P.numpy(), dict(routing=float(ro.sum()), within=float(wi.sum()), share_abs=float(s.abs().sum()),
                           compensation=float(s.abs().sum() - s.sum().abs()), share_max=float(s.abs().max()),
                           split_abs=float(rho.abs().sum() + om.abs().sum()), comp_split=float(rho.abs().sum() + om.abs().sum() - s.sum().abs()),
                           within_abs=float(om.abs().sum()), rw_excess=float(ro.sum().abs() + wi.sum().abs() - s.sum().abs()))

def main(name, seeds):
    X, y, s, mu, z, groups, meta = LOADERS[name]()
    for seed in seeds:
        fn = f'{R}/r9{"s" if SPLIT_ONLY else ""}_{name}_{seed}.csv'
        if os.path.exists(fn): continue
        sp, _ = split_and_encode(X, y, s, mu, groups, seed, max_train=60000 if name == 'CensusKDD' else None)
        (Xtr, ytr, str_, mutr, _), (Xva, yva, sva, muva, _), (Xte, yte, ste, mute, _) = sp['tr'], sp['va'], sp['te']
        d = Xtr.shape[1]; batch = 64 if len(ytr) < 5000 else (256 if len(ytr) < 20000 else 1024); rows = []
        def rec(model, method, lam, m, info):
            pte, a = audit(m, Xte, mute); pva, _ = audit(m, Xva, muva)
            r = dict(dataset=name, seed=seed, model=model, method=method, cfg=json.dumps({'lam': lam}))
            r.update(metrics(pva, yva, sva, muva, 'va_')); r.update(metrics(pte, yte, ste, mute, 'te_')); r.update(a); r.update(info)
            rows.append(r)
        init = Xtr[np.random.default_rng(seed).choice(len(Xtr), min(5000, len(Xtr)), replace=False)]
        for fair, lam in ([] if SPLIT_ONLY else [('total', 0)]) + [(f, l) for f in (('split',) if SPLIT_ONLY else ('total', 'share', 'split')) for l in LAMS[1:]]:
            t = time.time(); m = ZadehNet(d, L=16, Xinit=init, seed=seed)
            info = train_torch(m, Xtr, ytr, mutr, Xva, yva, muva, lam_f=lam, fair=fair, lr=1e-2, lam_g=0.01, lam_a=1e-2, batch=batch, seed=seed)
            info = {'epochs': info.get('epochs', np.nan), 'train_time': time.time() - t}
            rec('TSK', 'unconstrained' if lam == 0 else fair, lam, m, info)
        for model, cls in [('MoE-linear', MoE), ('MoE-MLP-top2', MoEMLP)]:
            for fair, lam in ([('split', 10)] if SPLIT_ONLY else [('total', 0), ('rule', 100), ('total', 10), ('share', 10), ('split', 10)]):
                t = time.time(); m = cls(d, seed=seed)
                info = train_moe(m, Xtr, ytr, mutr, Xva, yva, muva, lam, fair, batch, seed); info['train_time'] = time.time() - t
                rec(model, 'unconstrained' if lam == 0 else fair, lam, m, info)
        pd.DataFrame(rows).to_csv(fn, index=False); print(name, seed, 'done', flush=True)

SPLIT_ONLY = False
if __name__ == '__main__':
    if sys.argv[1] == '--split-only': SPLIT_ONLY = True; sys.argv.pop(1)   # only the split-share penalty; the other rows are identical to round 8
    main(sys.argv[1], [int(a) for a in sys.argv[2:]])
