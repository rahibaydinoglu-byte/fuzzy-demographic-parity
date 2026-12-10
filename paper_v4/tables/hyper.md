
| **Hyperparameter** | **Value** | **Origin** |
|---|---|---|
| Number of rules $L$ | 16 | A priori; ablation over 4–64 in Section S9 |
| Firing temperature $\tau$ | 1 | A priori; ablation with 0.5 and 2 in Section S9 |
| Load-balancing weight $\lambda_b$ | 0.1 | A priori; ablation without it in Section S9 |
| Consequent sparsity $\lambda_a$ | $10^{-2}$ | Pilot, from $\{10^{-3},10^{-2},3\cdot10^{-2}\}$; no effect on accuracy |
| Gate penalty $\lambda_\gamma$ | $10^{-2}$ | Pilot, from $\{10^{-3},10^{-2},3\cdot10^{-2},10^{-1}\}$ |
| Initialisation | $k$-means++ seeding of centres on ≤5,000 training points; $s_{lj} = 1$; $\gamma_{lj} = 0.73$ | A priori |
| Learning rate (Adam) | $10^{-2}$ for TSK models and the penalised logistic regressions, $10^{-3}$ for networks | A priori |
| Mini-batch size | 64 / 256 / 1024 for training sets <5,000 / <20,000 / larger | Pilot (the zero-order model did not leave its initial constant prediction on German with batches of 256) |
| Epochs, early-stopping patience | 100, 10 | A priori |
| DNN architecture | 2 hidden layers × 64 ReLU units | A priori |
| LightGBM | 300 trees, learning rate 0.05, 31 leaves | A priori |
| LightGBM base learner of Exponentiated Gradient (sensitivity analysis) | 100 trees, learning rate 0.1, 31 leaves | A priori; smaller than above because the reduction refits the base learner up to 50 times per configuration |
| Share and split-share penalties $\Omega_S$, $\Omega_{RW}$ (8) | $\lambda \in \{1,3,10,30,100\}$, the grid of the total penalty; all other settings of FairTSK unchanged | A priori |
| Mixtures of experts | 16 experts; linear softmax gate with sigmoid-linear experts, or MLP experts (one hidden layer of 16 ReLU units) with top-2 gating; load balancing 0.1, $\ell_1$ weight $10^{-2}$, Adam $10^{-2}$; penalties: rule-local $\lambda = 100$, total, share and split-share $\lambda = 10$ | A priori (same objective and protocol as FairTSK) |
