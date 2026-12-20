---
title: "Online Resource 1 — Supplementary Material for: Disparity displacement and compensation: when within-component fairness constraints fail in Takagi–Sugeno–Kang and mixture-of-experts classifiers"
---

Online Resource 1 to the article submitted to the *International Journal of Machine Learning and Cybernetics*.

Rahib Imamguluyev (Department of Information Technologies), Nail Abbasov and Maleyka Abbasova (Department of Humanities), Baku Business University, 88A H. Zardabi Str., Baku AZ1122, Azerbaijan; corresponding author: rahib.aydinoglu@gmail.com

Section, equation, proposition and table numbers without the prefix S refer to the main article. All numbers below were computed by the released code (Imamguluyev 2026).

# S1. Hyperparameters and protocol details

**Table S1** Hyperparameters and their origin. "A priori": fixed before any experiment. "Pilot": chosen in pilot runs on split 0 of Adult and German for rule sparsity and training stability. "Validation": selected per split on validation data. Grids: Exponentiated Gradient $\epsilon \in \{0.01,0.02,0.05,0.1\}$; adversarial debiasing $\alpha \in \{0.3,1,3\}$; DNN+FDP, FairTSK and FairTSK-0 $\lambda_f \in \{0,1,3,10,30,100\}$; FairTSK-rule $\lambda \in \{3,30,100\}$; covariance and HGR penalties $\lambda \in \{1,3,10,30,100,300\}$ ($\{0.3,\dots,100\}$ for HGR); fair tree $\theta \in \{0,0.1,0.2,0.3,0.5,0.7,0.9\}$, depth 4 or 6; FairCORELS maximum training unfairness $\{0.01,0.02,0.05,0.1\}$ and unconstrained, rules of one condition, minimum support 0.01, $c = 10^{-3}$, search budget $2 \times 10^5$ nodes, numeric inputs binarised at training quintiles. Recent penalties on the DNN (pilot: set on the validation data of split 0 to span unconstrained to constant predictions; seven values in half-decade steps, 1, 3, 10, …): fairret ℓ1 $\lambda \in \{0.003,0.01,0.03,0.1,0.3,1,3\}$, fairret KL $\{0.03,\dots,30\}$, GDP and DiffDP $\{0.01,\dots,10\}$, HSIC $\{0.3,\dots,300\}$ (Gaussian kernels $\exp(-d^2)$ on the score and on $\mu$, i.e. bandwidth $1/\sqrt 2$, as in the FFB implementation); GDP kernel bandwidth 0.5 s.d. of the standardised age (or group label).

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

**Pilot choices.** On Adult, gate penalties $\lambda_{\gamma} \in \{10^{-3},10^{-2},3\cdot10^{-2},10^{-1}\}$ gave accuracies of 0.8458–0.8464; $10^{-2}$ was chosen because larger values made the zero-order model on the small datasets nearly constant. $\lambda_{a} = 10^{-2}$ was chosen among $\{10^{-3},10^{-2},3\cdot10^{-2}\}$, which did not affect accuracy. The mini-batch size was made dependent on the training-set size after the zero-order model failed to leave its initial constant prediction on German with batches of 256. Split 0 is also an evaluation split; repeating all dataset-level tests without it leaves the conclusions unchanged (FairTSK minus DNN+FDP HV difference +0.0034, 90% CI [−0.0016, +0.0085]; Friedman $p = 0.018$).

# S2. Specification of the protected group

**Proposition S1 (Stability with respect to the membership function).** Let $\mu,\mu'$ satisfy $\|\mu - \mu'\|_{\infty} \leq \nu$, with means in $[\pi_{0},1 - \pi_{0}]$, and let $v_{0} := \pi_{0}(1 - \pi_{0})$. Then for any $h$ with values in $[0,1]$, $|\Delta_{G}(h) - \Delta_{G'}(h)| \leq \frac{\nu}{2v_{0}}(1 + v_{0}^{-1/2})$.

*Proof.* Let $v = \pi(1 - \pi)$ and $\Gamma = \mathrm{Cov}(\mu,h)$, and $v',\Gamma'$ analogously. (1) $|\Gamma - \Gamma'| = |\mathbb{E}[(\mu - \mu')(h - \mathbb{E}h)]| \leq \nu\sqrt{\mathrm{Var}\,h} \leq \nu/2$. (2) $\mathrm{Var}\,\mu \leq v$, so $|\Gamma| \leq \sqrt{v}/2$. (3) $|v - v'| \leq \nu$. Hence $|\Gamma/v - \Gamma'/v'| \leq |\Gamma - \Gamma'|/v' + |\Gamma|\,|v - v'|/(v v') \leq \nu/(2v_0) + \nu/(2v_0^{3/2})$. $\square$

For memberships $\mu_t(z) = S((t - z)/s)$ with a 1-Lipschitz $S$, $t \mapsto \Delta_{G_t}(h)$ is therefore Lipschitz with constant $(1 + v_{0}^{-1/2})/(2v_{0}s)$. On German ($v_0 \approx 0.0475$, $s = 10$ years) the constant is about 5.9 per year, larger than any gap, so the bound is qualitative. For crisp groups and integer ages, $t \mapsto \Delta_{\{z \leq t\}}$ is a step function with a jump at every atom.

**Measurement experiment.** On German, Bank and Adult (for Adult with age as the sensitive variable for this experiment only), DNN and FairTSK were trained without a penalty, with the penalty on the crisp group age ≤ 25 and with the penalty on *young* ($\lambda_f = 10$, 5 splits). For the test decisions of each of the 90 models, the crisp gap for $\{\text{age} \leq t\}$ and the fuzzy gap for a ramp of width 10 centred at $t$ were computed for $t$ from 20 to 40 in steps of 0.5 (both groups ≥ 5% of the data). A linear ramp is the average of crisp indicators over its window, so the fuzzy curve is a smoothed crisp curve by construction; the experiment measures the size of the effect. For all 90 models the crisp curve had the larger total variation (on average 0.158 versus 0.063) and the larger largest step (0.029 versus 0.004; Fig. S1). On German, moving the crisp threshold past a single integer age changes the measured gap of the same decisions by up to 0.16. Training against the fuzzy group did not make models more robust to the crisp threshold (Table S2): across the 30 paired runs, it gave a slightly larger maximum crisp gap (+0.014, Wilcoxon $p = 0.028$) and higher accuracy (+0.008, $p < 0.001$) than training against the crisp group.

![**Fig. S1** Gap of the same test decisions (unconstrained FairTSK, 5 splits) measured against crisp groups {age ≤ t} and against fuzzy groups with a ramp of width 10 centred at t](figures/fig_threshold.png)

**Table S2** Models trained without penalty, with the crisp-group penalty and with the fuzzy-group penalty ($\lambda_{f} = 10$, 5 splits). Gaps are measured on test decisions; "max" and "mean" over the valid thresholds given in parentheses, i.e. those with 5–95% of instances at or below $t$. On Bank, $t = 25$ lies outside this range; its gap is reported for comparison but does not enter the max and mean.

| **Dataset (valid** $t$**)** | **Model** | **Penalty group** | **Accuracy** | **Gap at** $t$**=25** | **Max gap over** $t$ | **Mean gap over** $t$ | **FDP (*young*)** |
|---|---|---|---|---|---|---|---|
| German (22--40)             | DNN       | none (λ=0)        | 0.748        | 0.105                 | 0.147 ± 0.037        | 0.073                 | 0.079             |
| German (22--40)             | DNN       | crisp, age ≤ 25   | 0.748        | 0.044                 | 0.107 ± 0.047        | 0.044                 | 0.022             |
| German (22--40)             | DNN       | fuzzy *young*     | 0.756        | 0.058                 | 0.102 ± 0.040        | 0.046                 | 0.032             |
| German (22--40)             | FairTSK  | none (λ=0)        | 0.754        | 0.114                 | 0.145 ± 0.060        | 0.064                 | 0.067             |
| German (22--40)             | FairTSK  | crisp, age ≤ 25   | 0.734        | 0.043                 | 0.104 ± 0.021        | 0.042                 | 0.026             |
| German (22--40)             | FairTSK  | fuzzy *young*     | 0.749        | 0.059                 | 0.106 ± 0.024        | 0.047                 | 0.030             |
| Bank (27--40)               | DNN       | none (λ=0)        | 0.893        | 0.071                 | 0.049 ± 0.020        | 0.021                 | 0.025             |
| Bank (27--40)               | DNN       | crisp, age ≤ 25   | 0.892        | 0.023                 | 0.020 ± 0.005        | 0.013                 | 0.011             |
| Bank (27--40)               | DNN       | fuzzy *young*     | 0.893        | 0.011                 | 0.017 ± 0.005        | 0.009                 | 0.006             |
| Bank (27--40)               | FairTSK  | none (λ=0)        | 0.894        | 0.062                 | 0.043 ± 0.016        | 0.018                 | 0.021             |
| Bank (27--40)               | FairTSK  | crisp, age ≤ 25   | 0.892        | 0.019                 | 0.015 ± 0.005        | 0.010                 | 0.009             |
| Bank (27--40)               | FairTSK  | fuzzy *young*     | 0.893        | 0.007                 | 0.014 ± 0.004        | 0.007                 | 0.004             |
| Adult (20--40)              | DNN       | none (λ=0)        | 0.849        | 0.224                 | 0.228 ± 0.006        | 0.191                 | 0.191             |
| Adult (20--40)              | DNN       | crisp, age ≤ 25   | 0.827        | 0.083                 | 0.104 ± 0.016        | 0.081                 | 0.093             |
| Adult (20--40)              | DNN       | fuzzy *young*     | 0.839        | 0.147                 | 0.149 ± 0.017        | 0.125                 | 0.128             |
| Adult (20--40)              | FairTSK  | none (λ=0)        | 0.849        | 0.225                 | 0.229 ± 0.005        | 0.193                 | 0.192             |
| Adult (20--40)              | FairTSK  | crisp, age ≤ 25   | 0.826        | 0.069                 | 0.099 ± 0.008        | 0.073                 | 0.084             |
| Adult (20--40)              | FairTSK  | fuzzy *young*     | 0.839        | 0.144                 | 0.146 ± 0.017        | 0.124                 | 0.128             |

**Location of the group.** Table S3 trains models against one specification of *young* (crisp ≤ 25, or ramps ending at 30, 35 or 45) and evaluates them against all four. The measured gap of the same unconstrained Bank DNN is 0.071 for the crisp group and 0.046, 0.025 and 0.008 for ramps ending at 30, 35 and 45. A model trained against the 25–35 ramp transfers well (Bank DNN: 0.006–0.011 under all four); one trained against the wide 25–45 ramp leaves a crisp gap of 0.042.

**Table S3** Cross-evaluation of group specifications ($\lambda = 10$; decision-level test gaps, means over splits).

| **Dataset** | **Model** | **Trained against** | **Accuracy** | **gap: crisp ≤25** | **gap: 25–30** | **gap: 25–35** | **gap: 25–45** |
|---|---|---|---|---|---|---|---|
| Bank (5 splits) | DNN | none (λ=0) | 0.893 | 0.071 | 0.046 | 0.025 | 0.008 |
| Bank (5 splits) | DNN | crisp ≤25 | 0.892 | 0.023 | 0.013 | 0.011 | 0.013 |
| Bank (5 splits) | DNN | 25–30 | 0.892 | 0.015 | 0.011 | 0.010 | 0.013 |
| Bank (5 splits) | DNN | 25–35 | 0.893 | 0.011 | 0.006 | 0.006 | 0.009 |
| Bank (5 splits) | DNN | 25–45 | 0.893 | 0.042 | 0.028 | 0.013 | 0.003 |
| Bank (5 splits) | FairTSK | none (λ=0) | 0.894 | 0.062 | 0.041 | 0.021 | 0.007 |
| Bank (5 splits) | FairTSK | crisp ≤25 | 0.892 | 0.019 | 0.011 | 0.009 | 0.010 |
| Bank (5 splits) | FairTSK | 25–30 | 0.892 | 0.010 | 0.007 | 0.007 | 0.009 |
| Bank (5 splits) | FairTSK | 25–35 | 0.893 | 0.007 | 0.005 | 0.004 | 0.007 |
| Bank (5 splits) | FairTSK | 25–45 | 0.893 | 0.034 | 0.023 | 0.010 | 0.004 |
| German (10 splits) | DNN | none (λ=0) | 0.748 | 0.094 | 0.066 | 0.069 | 0.044 |
| German (10 splits) | DNN | crisp ≤25 | 0.742 | 0.041 | 0.033 | 0.030 | 0.032 |
| German (10 splits) | DNN | 25–30 | 0.742 | 0.043 | 0.028 | 0.032 | 0.029 |
| German (10 splits) | DNN | 25–35 | 0.750 | 0.055 | 0.030 | 0.028 | 0.025 |
| German (10 splits) | DNN | 25–45 | 0.750 | 0.069 | 0.044 | 0.039 | 0.032 |
| German (10 splits) | FairTSK | none (λ=0) | 0.751 | 0.099 | 0.064 | 0.060 | 0.033 |
| German (10 splits) | FairTSK | crisp ≤25 | 0.737 | 0.036 | 0.036 | 0.027 | 0.031 |
| German (10 splits) | FairTSK | 25–30 | 0.743 | 0.048 | 0.034 | 0.030 | 0.037 |
| German (10 splits) | FairTSK | 25–35 | 0.748 | 0.053 | 0.033 | 0.032 | 0.031 |
| German (10 splits) | FairTSK | 25–45 | 0.753 | 0.046 | 0.029 | 0.027 | 0.025 |

**Shape of the transition.** Table S4 varies the shape at a fixed crossover ($\mu = 0.5$ at 30 years): linear 25–35, a C¹ Z-spline on the same support, a sigmoid with scale 2 years, and a plateau-free ramp 18–35 (crossover at 26.5 years). On Bank, models trained against any fuzzy specification have gaps of 0.003–0.006 under every fuzzy specification, and the three shapes with the same crossover measure the gap of the unconstrained DNN as 0.023–0.029. The normative content lies in the location of the group, not in the form of the transition.

**Table S4** Shape of the membership function ($\lambda = 10$; decision-level test gaps, means over splits).

| **Dataset** | **Model** | **Trained against** | **Accuracy** | **gap: crisp ≤25** | **gap: linear 25–35** | **gap: Z-spline 25–35** | **gap: sigmoid (30, 2)** | **gap: linear 18–35** |
|---|---|---|---|---|---|---|---|---|
| Bank (5 splits) | DNN | none (λ=0) | 0.893 | 0.071 | 0.025 | 0.029 | 0.023 | 0.026 |
| Bank (5 splits) | DNN | crisp ≤25 | 0.892 | 0.023 | 0.011 | 0.011 | 0.011 | 0.011 |
| Bank (5 splits) | DNN | linear 25–35 | 0.893 | 0.011 | 0.006 | 0.006 | 0.005 | 0.005 |
| Bank (5 splits) | DNN | Z-spline 25–35 | 0.892 | 0.008 | 0.006 | 0.006 | 0.006 | 0.005 |
| Bank (5 splits) | DNN | sigmoid (30, 2) | 0.892 | 0.014 | 0.005 | 0.006 | 0.005 | 0.004 |
| Bank (5 splits) | DNN | linear 18–35 | 0.892 | 0.007 | 0.005 | 0.006 | 0.005 | 0.005 |
| Bank (5 splits) | FairTSK | none (λ=0) | 0.894 | 0.062 | 0.021 | 0.024 | 0.020 | 0.022 |
| Bank (5 splits) | FairTSK | crisp ≤25 | 0.892 | 0.019 | 0.009 | 0.009 | 0.009 | 0.008 |
| Bank (5 splits) | FairTSK | linear 25–35 | 0.893 | 0.007 | 0.004 | 0.004 | 0.004 | 0.003 |
| Bank (5 splits) | FairTSK | Z-spline 25–35 | 0.893 | 0.008 | 0.004 | 0.004 | 0.004 | 0.004 |
| Bank (5 splits) | FairTSK | sigmoid (30, 2) | 0.893 | 0.008 | 0.004 | 0.004 | 0.004 | 0.003 |
| Bank (5 splits) | FairTSK | linear 18–35 | 0.893 | 0.006 | 0.004 | 0.004 | 0.004 | 0.003 |
| German (10 splits) | DNN | none (λ=0) | 0.748 | 0.094 | 0.069 | 0.072 | 0.065 | 0.056 |
| German (10 splits) | DNN | crisp ≤25 | 0.742 | 0.041 | 0.030 | 0.032 | 0.030 | 0.026 |
| German (10 splits) | DNN | linear 25–35 | 0.750 | 0.055 | 0.028 | 0.029 | 0.026 | 0.027 |
| German (10 splits) | DNN | Z-spline 25–35 | 0.746 | 0.053 | 0.024 | 0.025 | 0.023 | 0.023 |
| German (10 splits) | DNN | sigmoid (30, 2) | 0.752 | 0.051 | 0.026 | 0.029 | 0.025 | 0.023 |
| German (10 splits) | DNN | linear 18–35 | 0.751 | 0.057 | 0.037 | 0.041 | 0.036 | 0.032 |
| German (10 splits) | FairTSK | none (λ=0) | 0.751 | 0.099 | 0.060 | 0.061 | 0.056 | 0.051 |
| German (10 splits) | FairTSK | crisp ≤25 | 0.737 | 0.036 | 0.027 | 0.030 | 0.027 | 0.024 |
| German (10 splits) | FairTSK | linear 25–35 | 0.748 | 0.053 | 0.032 | 0.035 | 0.031 | 0.027 |
| German (10 splits) | FairTSK | Z-spline 25–35 | 0.743 | 0.057 | 0.030 | 0.033 | 0.028 | 0.024 |
| German (10 splits) | FairTSK | sigmoid (30, 2) | 0.750 | 0.044 | 0.027 | 0.030 | 0.027 | 0.025 |
| German (10 splits) | FairTSK | linear 18–35 | 0.743 | 0.048 | 0.027 | 0.029 | 0.026 | 0.024 |

# S3. Additional results of the main comparison

![**Fig. S2** Test accuracy versus FDP. Large markers joined by lines: non-dominated configurations of each family (means over splits); faint markers: all configurations; single markers: methods without a trade-off parameter. Lower FDP is fairer](figures/fig_pareto.png)

**Table S5** Normalised hypervolume (9) of the test accuracy–FDP front (mean ± s.d. over splits; higher is better). Best per dataset in bold.

| **Method** | **German** | **Student** | **COMPAS** | **Default** | **Bank** | **Adult** | **Diabetes** | **Census-KDD** |
|---|---|---|---|---|---|---|---|---|
| Reweighing | 0.121 ± 0.075 | 0.051 ± 0.060 | 0.012 ± 0.018 | 0.160 ± 0.017 | 0.083 ± 0.014 | 0.195 ± 0.017 | **0.013 ± 0.022** | 0.202 ± 0.024 |
| Exp. Gradient | 0.114 ± 0.041 | 0.068 ± 0.074 | 0.100 ± 0.019 | 0.131 ± 0.019 | 0.079 ± 0.013 | 0.325 ± 0.016 | 0.010 ± 0.021 | 0.199 ± 0.025 |
| Threshold Opt. | 0.098 ± 0.065 | 0.003 ± 0.009 | **0.180 ± 0.035** | 0.168 ± 0.020 | 0.086 ± 0.019 | **0.364 ± 0.020** | 0.012 ± 0.024 | 0.137 ± 0.026 |
| Adv. debiasing | 0.130 ± 0.041 | **0.096 ± 0.107** | 0.012 ± 0.023 | 0.161 ± 0.022 | 0.088 ± 0.012 | 0.182 ± 0.061 | 0.012 ± 0.022 | 0.190 ± 0.027 |
| DNN+FDP | 0.174 ± 0.032 | 0.081 ± 0.078 | 0.106 ± 0.020 | 0.173 ± 0.022 | **0.095 ± 0.009** | 0.354 ± 0.011 | 0.012 ± 0.022 | 0.216 ± 0.030 |
| FairTSK | 0.172 ± 0.037 | 0.080 ± 0.037 | 0.104 ± 0.022 | 0.179 ± 0.022 | **0.095 ± 0.011** | 0.354 ± 0.009 | 0.012 ± 0.022 | **0.219 ± 0.028** |
| FairTSK-0 | **0.176 ± 0.058** | 0.034 ± 0.054 | 0.090 ± 0.020 | **0.182 ± 0.018** | 0.082 ± 0.009 | 0.351 ± 0.014 | 0.011 ± 0.022 | 0.214 ± 0.027 |

**Table S6** Dataset-level comparison of FairTSK with each fairness-aware method ($N = 8$; one value per dataset). Δ = FairTSK minus competitor; wins = datasets with larger test-front HV; $p_{Holm}$: Wilcoxon signed-rank test, Holm-adjusted within each block of rows. Confidence intervals are not adjusted for multiplicity.

| **FairTSK vs.** | **DNN+FDP** | **FairTSK-0** | **Threshold Opt.** | **Exp. Gradient** | **Adv. debiasing** | **Reweighing** |
|---|---|---|---|---|---|---|
| **Test-front HV:** Δ | +0.0005 | +0.0093 | +0.0208 | +0.0236 | +0.0429 | +0.0472 |
| 90% CI | [−0.0012, +0.0022] | [−0.0016, +0.0202] | [−0.0157, +0.0573] | [+0.0100, +0.0372] | [+0.0016, +0.0843] | [+0.0112, +0.0832] |
| wins/8 | 3 | 6 | 5 | 8 | 6 | 7 |
| $p_{Holm}$ | 0.844 | 0.328 | 0.625 | 0.047 | 0.219 | 0.078 |
| **Validation-selected HV:** Δ | −0.0029 | +0.0045 | +0.0112 | +0.0161 | +0.0400 | +0.0377 |
| 90% CI | [−0.0077, +0.0019] | [−0.0035, +0.0125] | [−0.0212, +0.0436] | [+0.0023, +0.0299] | [+0.0003, +0.0796] | [+0.0012, +0.0741] |
| $p_{Holm}$ | 0.750 | 0.922 | 0.922 | 0.273 | 0.273 | 0.234 |
| **Accuracy at** $\epsilon = 0.05$**:** Δ | +0.0001 | +0.0020 | −0.0084 | +0.0021 | −0.0149 | −0.0165 |
| 90% CI | [−0.0006, +0.0009] | [+0.0001, +0.0038] | [−0.0290, +0.0121] | [−0.0010, +0.0052] | [−0.0397, +0.0099] | [−0.0393, +0.0064] |
| $p_{Holm}$ | 1.000 | 0.273 | 1.000 | 0.438 | 0.445 | 0.141 |

**Table S7** Recent in-processing penalties on the DNN backbone: normalised hypervolume (9) of the test accuracy–FDP front (mean over splits; best per dataset in bold). Mean rank and Δ HV (FairTSK minus method), wins and $p_{Holm}$ over the eight datasets: one value per dataset, Wilcoxon signed-rank test, Holm-adjusted over the six comparisons. Adult, *young*: fuzzy group *young* on Adult, 10 splits, Nadeau–Bengio test, Holm-adjusted over the six comparisons.

| **Dataset** | **FairTSK** | **DNN+FDP** | **fairret (ℓ1)** | **fairret (KL)** | **GDP** | **DiffDP** | **HSIC** |
|---|---|---|---|---|---|---|---|
| **German** | 0.172 | **0.174** | 0.154 | 0.165 | 0.151 | 0.164 | 0.158 |
| **Student** | 0.080 | 0.081 | **0.088** | 0.079 | 0.084 | 0.079 | 0.083 |
| **COMPAS** | 0.104 | **0.106** | 0.033 | 0.049 | 0.062 | 0.044 | 0.098 |
| **Default** | **0.179** | 0.173 | 0.173 | 0.173 | 0.174 | 0.176 | 0.174 |
| **Bank** | 0.095 | 0.095 | **0.096** | 0.094 | 0.092 | 0.093 | **0.096** |
| **Adult** | **0.354** | **0.354** | 0.343 | 0.223 | 0.341 | 0.345 | 0.347 |
| **Diabetes** | 0.012 | 0.012 | **0.013** | **0.013** | **0.013** | 0.012 | 0.012 |
| **Census-KDD** | **0.219** | 0.216 | 0.214 | 0.212 | 0.215 | 0.215 | 0.213 |
| **Mean rank** | 2.88 | 3.25 | 4.13 | 5.25 | 4.25 | 4.50 | 3.75 |
| **Δ HV** (FairTSK minus method) | — | +0.000 | +0.013 | +0.026 | +0.010 | +0.011 | +0.004 |
| wins/8 ($p_{Holm}$) | — | 3/8 (0.844) | 5/8 (0.391) | 7/8 (0.094) | 6/8 (0.313) | 7/8 (0.117) | 5/8 (0.328) |
| **Adult, *young*:** HV | 0.188 | 0.150 | 0.188 | 0.194 | 0.203 | 0.206 | **0.256** |
| Δ HV ($p_{Holm}$) | — | +0.038 (0.524) | +0.001 (1.000) | −0.005 (1.000) | −0.015 (1.000) | −0.017 (1.000) | −0.067 (0.024) |

**Table S8** Test accuracy / FDP at the operating point selected on validation data for $\epsilon = 0.05$ (mean over 10 splits; 5 for Diabetes and Census-KDD).

| **Method** | **German** | **Student** | **COMPAS** | **Default** | **Bank** | **Adult** | **Diabetes** | **Census-KDD** |
|---|---|---|---|---|---|---|---|---|
| LR | 0.744 / 0.071 | 0.855 / 0.034 | 0.678 / 0.222 | 0.810 / 0.015 | 0.892 / 0.021 | 0.848 / 0.183 | 0.889 / 0.001 | 0.952 / 0.049 |
| LightGBM | 0.746 / 0.058 | 0.853 / 0.045 | 0.667 / 0.203 | 0.819 / 0.023 | 0.894 / 0.022 | 0.868 / 0.184 | 0.890 / 0.001 | 0.955 / 0.052 |
| Reweighing | 0.749 / 0.061 | 0.852 / 0.037 | 0.663 / 0.195 | 0.819 / 0.021 | 0.894 / 0.017 | 0.865 / 0.114 | 0.890 / 0.001 | 0.953 / 0.036 |
| Exp. Gradient | 0.740 / 0.045 | 0.850 / 0.042 | 0.571 / 0.037 | 0.810 / 0.015 | 0.892 / 0.010 | 0.832 / 0.029 | 0.889 / 0.001 | 0.952 / 0.048 |
| Threshold Opt. | 0.737 / 0.054 | 0.841 / 0.022 | 0.648 / 0.041 | 0.818 / 0.009 | 0.894 / 0.008 | 0.846 / 0.007 | 0.890 / 0.001 | 0.947 / 0.003 |
| Adv. debiasing | 0.747 / 0.063 | 0.855 / 0.027 | 0.671 / 0.210 | 0.818 / 0.024 | 0.893 / 0.017 | 0.845 / 0.106 | 0.890 / 0.000 | 0.952 / 0.045 |
| DNN+FDP | 0.744 / 0.044 | 0.852 / 0.043 | 0.565 / 0.024 | 0.818 / 0.022 | 0.893 / 0.014 | 0.838 / 0.043 | 0.890 / 0.001 | 0.952 / 0.045 |
| FairTSK | 0.742 / 0.032 | 0.852 / 0.026 | 0.565 / 0.020 | 0.819 / 0.018 | 0.893 / 0.014 | 0.840 / 0.049 | 0.889 / 0.000 | 0.953 / 0.044 |
| FairTSK-0 | 0.740 / 0.042 | 0.848 / 0.011 | 0.557 / 0.006 | 0.820 / 0.021 | 0.891 / 0.009 | 0.838 / 0.039 | 0.890 / 0.000 | 0.952 / 0.041 |

**Table S9** Full results at the operating point for $\epsilon = 0.05$ (mean ± s.d. over splits). EO diff.: equalised-odds difference (crisp group). HV of the test front for families with a trade-off. For Exponentiated Gradient and Threshold Optimizer, accuracy, F1, FDP and EO diff. use expected decisions, and AUC ranks by the probability of a positive decision; that AUC is not comparable with the score-based AUC of the other methods.

| **Dataset** | **Method** | **Accuracy** | **AUC** | **F1** | **FDP** | **EO diff.** | **HV** |
|---|---|---|---|---|---|---|---|
| German | LR | 0.744 ± 0.022 | 0.774 ± 0.034 | 0.826 ± 0.013 | 0.071 ± 0.032 | 0.143 ± 0.070 | — |
| German | LightGBM | 0.746 ± 0.017 | 0.755 ± 0.032 | 0.827 ± 0.012 | 0.058 ± 0.046 | 0.099 ± 0.076 | — |
| German | Reweighing | 0.749 ± 0.023 | 0.755 ± 0.026 | 0.829 ± 0.017 | 0.061 ± 0.050 | 0.136 ± 0.059 | 0.121 ± 0.075 |
| German | Exp. Gradient | 0.740 ± 0.021 | 0.662 ± 0.033 | 0.824 ± 0.014 | 0.045 ± 0.026 | 0.152 ± 0.073 | 0.114 ± 0.041 |
| German | Threshold Opt. | 0.737 ± 0.025 | 0.672 ± 0.025 | 0.824 ± 0.025 | 0.054 ± 0.044 | 0.161 ± 0.101 | 0.098 ± 0.065 |
| German | Adv. debiasing | 0.747 ± 0.013 | 0.774 ± 0.032 | 0.828 ± 0.008 | 0.063 ± 0.038 | 0.205 ± 0.068 | 0.130 ± 0.041 |
| German | DNN+FDP | 0.744 ± 0.027 | 0.774 ± 0.033 | 0.833 ± 0.012 | 0.044 ± 0.037 | 0.137 ± 0.082 | 0.174 ± 0.032 |
| German | FairTSK | 0.742 ± 0.014 | 0.775 ± 0.025 | 0.834 ± 0.010 | 0.032 ± 0.034 | 0.107 ± 0.071 | 0.172 ± 0.037 |
| German | FairTSK-0 | 0.740 ± 0.032 | 0.767 ± 0.030 | 0.831 ± 0.020 | 0.042 ± 0.029 | 0.120 ± 0.073 | 0.176 ± 0.058 |
| Student | LR | 0.855 ± 0.013 | 0.792 ± 0.050 | 0.918 ± 0.007 | 0.034 ± 0.037 | 0.210 ± 0.137 | — |
| Student | LightGBM | 0.853 ± 0.009 | 0.793 ± 0.046 | 0.916 ± 0.005 | 0.045 ± 0.034 | 0.191 ± 0.134 | — |
| Student | Reweighing | 0.852 ± 0.014 | 0.799 ± 0.035 | 0.916 ± 0.008 | 0.037 ± 0.024 | 0.178 ± 0.148 | 0.051 ± 0.060 |
| Student | Exp. Gradient | 0.850 ± 0.015 | 0.615 ± 0.043 | 0.915 ± 0.009 | 0.042 ± 0.030 | 0.245 ± 0.150 | 0.068 ± 0.074 |
| Student | Threshold Opt. | 0.841 ± 0.006 | 0.650 ± 0.061 | 0.912 ± 0.005 | 0.022 ± 0.024 | 0.107 ± 0.079 | 0.003 ± 0.009 |
| Student | Adv. debiasing | 0.855 ± 0.015 | 0.808 ± 0.070 | 0.920 ± 0.008 | 0.027 ± 0.049 | 0.115 ± 0.156 | 0.096 ± 0.107 |
| Student | DNN+FDP | 0.852 ± 0.019 | 0.822 ± 0.055 | 0.918 ± 0.010 | 0.043 ± 0.050 | 0.130 ± 0.147 | 0.081 ± 0.078 |
| Student | FairTSK | 0.852 ± 0.007 | 0.819 ± 0.050 | 0.918 ± 0.004 | 0.026 ± 0.045 | 0.082 ± 0.154 | 0.080 ± 0.037 |
| Student | FairTSK-0 | 0.848 ± 0.010 | 0.816 ± 0.057 | 0.917 ± 0.005 | 0.011 ± 0.011 | 0.091 ± 0.128 | 0.034 ± 0.054 |
| COMPAS | LR | 0.678 ± 0.007 | 0.731 ± 0.010 | 0.730 ± 0.007 | 0.222 ± 0.024 | 0.247 ± 0.029 | — |
| COMPAS | LightGBM | 0.667 ± 0.010 | 0.709 ± 0.012 | 0.711 ± 0.010 | 0.203 ± 0.024 | 0.193 ± 0.020 | — |
| COMPAS | Reweighing | 0.663 ± 0.011 | 0.704 ± 0.011 | 0.709 ± 0.011 | 0.195 ± 0.019 | 0.183 ± 0.020 | 0.012 ± 0.018 |
| COMPAS | Exp. Gradient | 0.571 ± 0.009 | 0.553 ± 0.039 | 0.685 ± 0.014 | 0.037 ± 0.018 | 0.079 ± 0.030 | 0.100 ± 0.019 |
| COMPAS | Threshold Opt. | 0.648 ± 0.010 | 0.656 ± 0.015 | 0.689 ± 0.011 | 0.041 ± 0.028 | 0.083 ± 0.049 | 0.180 ± 0.035 |
| COMPAS | Adv. debiasing | 0.671 ± 0.017 | 0.721 ± 0.018 | 0.723 ± 0.015 | 0.210 ± 0.037 | 0.235 ± 0.020 | 0.012 ± 0.023 |
| COMPAS | DNN+FDP | 0.565 ± 0.010 | 0.644 ± 0.023 | 0.711 ± 0.004 | 0.024 ± 0.014 | 0.037 ± 0.023 | 0.106 ± 0.020 |
| COMPAS | FairTSK | 0.565 ± 0.012 | 0.661 ± 0.024 | 0.712 ± 0.004 | 0.020 ± 0.013 | 0.030 ± 0.017 | 0.104 ± 0.022 |
| COMPAS | FairTSK-0 | 0.557 ± 0.006 | 0.666 ± 0.016 | 0.709 ± 0.002 | 0.006 ± 0.007 | 0.013 ± 0.010 | 0.090 ± 0.020 |
| Default | LR | 0.810 ± 0.004 | 0.722 ± 0.007 | 0.888 ± 0.003 | 0.015 ± 0.005 | 0.015 ± 0.010 | — |
| Default | LightGBM | 0.819 ± 0.004 | 0.773 ± 0.007 | 0.891 ± 0.003 | 0.023 ± 0.010 | 0.023 ± 0.012 | — |
| Default | Reweighing | 0.819 ± 0.004 | 0.772 ± 0.007 | 0.891 ± 0.003 | 0.021 ± 0.010 | 0.025 ± 0.015 | 0.160 ± 0.017 |
| Default | Exp. Gradient | 0.810 ± 0.004 | 0.606 ± 0.006 | 0.888 ± 0.003 | 0.015 ± 0.005 | 0.014 ± 0.010 | 0.131 ± 0.019 |
| Default | Threshold Opt. | 0.818 ± 0.004 | 0.665 ± 0.009 | 0.890 ± 0.003 | 0.009 ± 0.007 | 0.044 ± 0.025 | 0.168 ± 0.020 |
| Default | Adv. debiasing | 0.818 ± 0.005 | 0.772 ± 0.007 | 0.890 ± 0.003 | 0.024 ± 0.010 | 0.027 ± 0.014 | 0.161 ± 0.022 |
| Default | DNN+FDP | 0.818 ± 0.005 | 0.772 ± 0.008 | 0.890 ± 0.003 | 0.022 ± 0.010 | 0.027 ± 0.013 | 0.173 ± 0.022 |
| Default | FairTSK | 0.819 ± 0.004 | 0.772 ± 0.008 | 0.891 ± 0.002 | 0.018 ± 0.007 | 0.024 ± 0.013 | 0.179 ± 0.022 |
| Default | FairTSK-0 | 0.820 ± 0.004 | 0.774 ± 0.004 | 0.892 ± 0.002 | 0.021 ± 0.008 | 0.022 ± 0.014 | 0.182 ± 0.018 |
| Bank | LR | 0.892 ± 0.001 | 0.767 ± 0.008 | 0.286 ± 0.013 | 0.021 ± 0.005 | 0.082 ± 0.044 | — |
| Bank | LightGBM | 0.894 ± 0.003 | 0.797 ± 0.008 | 0.364 ± 0.020 | 0.022 ± 0.009 | 0.068 ± 0.053 | — |
| Bank | Reweighing | 0.894 ± 0.002 | 0.796 ± 0.007 | 0.359 ± 0.016 | 0.017 ± 0.006 | 0.057 ± 0.034 | 0.083 ± 0.014 |
| Bank | Exp. Gradient | 0.892 ± 0.001 | 0.583 ± 0.005 | 0.275 ± 0.013 | 0.010 ± 0.005 | 0.034 ± 0.022 | 0.079 ± 0.013 |
| Bank | Threshold Opt. | 0.894 ± 0.002 | 0.619 ± 0.022 | 0.328 ± 0.045 | 0.008 ± 0.005 | 0.116 ± 0.031 | 0.086 ± 0.019 |
| Bank | Adv. debiasing | 0.893 ± 0.001 | 0.785 ± 0.008 | 0.354 ± 0.024 | 0.017 ± 0.005 | 0.039 ± 0.022 | 0.088 ± 0.012 |
| Bank | DNN+FDP | 0.893 ± 0.002 | 0.787 ± 0.009 | 0.347 ± 0.037 | 0.014 ± 0.006 | 0.064 ± 0.046 | 0.095 ± 0.009 |
| Bank | FairTSK | 0.893 ± 0.002 | 0.787 ± 0.008 | 0.315 ± 0.013 | 0.014 ± 0.011 | 0.067 ± 0.051 | 0.095 ± 0.011 |
| Bank | FairTSK-0 | 0.891 ± 0.001 | 0.778 ± 0.011 | 0.303 ± 0.020 | 0.009 ± 0.007 | 0.070 ± 0.035 | 0.082 ± 0.009 |
| Adult | LR | 0.848 ± 0.003 | 0.903 ± 0.003 | 0.663 ± 0.008 | 0.183 ± 0.008 | 0.095 ± 0.021 | — |
| Adult | LightGBM | 0.868 ± 0.004 | 0.925 ± 0.003 | 0.712 ± 0.008 | 0.184 ± 0.006 | 0.082 ± 0.014 | — |
| Adult | Reweighing | 0.865 ± 0.004 | 0.922 ± 0.003 | 0.696 ± 0.010 | 0.114 ± 0.007 | 0.101 ± 0.027 | 0.195 ± 0.017 |
| Adult | Exp. Gradient | 0.832 ± 0.003 | 0.730 ± 0.011 | 0.595 ± 0.008 | 0.029 ± 0.009 | 0.252 ± 0.027 | 0.325 ± 0.016 |
| Adult | Threshold Opt. | 0.846 ± 0.003 | 0.759 ± 0.007 | 0.640 ± 0.014 | 0.007 ± 0.005 | 0.316 ± 0.015 | 0.364 ± 0.020 |
| Adult | Adv. debiasing | 0.845 ± 0.003 | 0.898 ± 0.006 | 0.647 ± 0.013 | 0.106 ± 0.031 | 0.113 ± 0.061 | 0.182 ± 0.061 |
| Adult | DNN+FDP | 0.838 ± 0.004 | 0.891 ± 0.008 | 0.614 ± 0.015 | 0.043 ± 0.022 | 0.239 ± 0.054 | 0.354 ± 0.011 |
| Adult | FairTSK | 0.840 ± 0.004 | 0.893 ± 0.007 | 0.618 ± 0.014 | 0.049 ± 0.018 | 0.222 ± 0.037 | 0.354 ± 0.009 |
| Adult | FairTSK-0 | 0.838 ± 0.003 | 0.893 ± 0.005 | 0.610 ± 0.008 | 0.039 ± 0.015 | 0.247 ± 0.037 | 0.351 ± 0.014 |
| Diabetes | LR | 0.889 ± 0.002 | 0.672 ± 0.008 | 0.941 ± 0.001 | 0.001 ± 0.000 | 0.004 ± 0.002 | — |
| Diabetes | LightGBM | 0.890 ± 0.003 | 0.672 ± 0.008 | 0.942 ± 0.001 | 0.001 ± 0.001 | 0.008 ± 0.005 | — |
| Diabetes | Reweighing | 0.890 ± 0.003 | 0.672 ± 0.007 | 0.942 ± 0.001 | 0.001 ± 0.001 | 0.006 ± 0.003 | 0.013 ± 0.022 |
| Diabetes | Exp. Gradient | 0.889 ± 0.002 | 0.505 ± 0.002 | 0.941 ± 0.001 | 0.001 ± 0.000 | 0.004 ± 0.002 | 0.010 ± 0.021 |
| Diabetes | Threshold Opt. | 0.890 ± 0.003 | 0.510 ± 0.004 | 0.942 ± 0.002 | 0.001 ± 0.001 | 0.008 ± 0.003 | 0.012 ± 0.024 |
| Diabetes | Adv. debiasing | 0.890 ± 0.003 | 0.675 ± 0.009 | 0.942 ± 0.001 | 0.000 ± 0.001 | 0.004 ± 0.004 | 0.012 ± 0.022 |
| Diabetes | DNN+FDP | 0.890 ± 0.003 | 0.676 ± 0.008 | 0.942 ± 0.001 | 0.001 ± 0.001 | 0.002 ± 0.003 | 0.012 ± 0.022 |
| Diabetes | FairTSK | 0.889 ± 0.003 | 0.677 ± 0.008 | 0.941 ± 0.001 | 0.000 ± 0.000 | 0.002 ± 0.002 | 0.012 ± 0.022 |
| Diabetes | FairTSK-0 | 0.890 ± 0.003 | 0.671 ± 0.009 | 0.942 ± 0.001 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.011 ± 0.022 |
| Census-KDD | LR | 0.952 ± 0.002 | 0.940 ± 0.003 | 0.500 ± 0.014 | 0.049 ± 0.002 | 0.176 ± 0.010 | — |
| Census-KDD | LightGBM | 0.955 ± 0.001 | 0.946 ± 0.002 | 0.546 ± 0.010 | 0.052 ± 0.003 | 0.154 ± 0.019 | — |
| Census-KDD | Reweighing | 0.953 ± 0.002 | 0.942 ± 0.004 | 0.510 ± 0.012 | 0.036 ± 0.004 | 0.055 ± 0.036 | 0.202 ± 0.024 |
| Census-KDD | Exp. Gradient | 0.952 ± 0.002 | 0.688 ± 0.008 | 0.498 ± 0.014 | 0.048 ± 0.002 | 0.170 ± 0.010 | 0.199 ± 0.025 |
| Census-KDD | Threshold Opt. | 0.947 ± 0.002 | 0.647 ± 0.016 | 0.386 ± 0.016 | 0.003 ± 0.002 | 0.215 ± 0.037 | 0.137 ± 0.026 |
| Census-KDD | Adv. debiasing | 0.952 ± 0.002 | 0.940 ± 0.003 | 0.504 ± 0.011 | 0.045 ± 0.003 | 0.136 ± 0.036 | 0.190 ± 0.027 |
| Census-KDD | DNN+FDP | 0.952 ± 0.002 | 0.940 ± 0.003 | 0.506 ± 0.029 | 0.045 ± 0.007 | 0.146 ± 0.027 | 0.216 ± 0.030 |
| Census-KDD | FairTSK | 0.953 ± 0.002 | 0.942 ± 0.003 | 0.492 ± 0.020 | 0.044 ± 0.005 | 0.156 ± 0.015 | 0.219 ± 0.028 |
| Census-KDD | FairTSK-0 | 0.952 ± 0.002 | 0.940 ± 0.004 | 0.488 ± 0.018 | 0.041 ± 0.004 | 0.139 ± 0.028 | 0.214 ± 0.027 |

**Operating points.** On COMPAS the operating points of the penalty methods at $\epsilon = 0.05$ are close to trivial: accuracy 0.557–0.565 against a majority rate of 0.545, balanced accuracy 0.51–0.52 and F1 0.71 (0.705 for predicting the positive class for everybody). On Adult, accuracy at the operating point is 0.8 points below LR and 2.8 below LightGBM.

**Table S10** Equalised-odds difference at the operating point ($\epsilon = 0.05$; mean over splits).

| **Method** | **German** | **Student** | **COMPAS** | **Default** | **Bank** | **Adult** | **Diabetes** | **Census-KDD** |
|---|---|---|---|---|---|---|---|---|
| LR | 0.143 | 0.210 | 0.247 | 0.015 | 0.082 | 0.095 | 0.004 | 0.176 |
| LightGBM | 0.099 | 0.191 | 0.193 | 0.023 | 0.068 | 0.082 | 0.008 | 0.154 |
| Reweighing | 0.136 | 0.178 | 0.183 | 0.025 | 0.057 | 0.101 | 0.006 | 0.055 |
| Exp. Gradient | 0.152 | 0.245 | 0.079 | 0.014 | 0.034 | 0.252 | 0.004 | 0.170 |
| Threshold Opt. | 0.161 | 0.107 | 0.083 | 0.044 | 0.116 | 0.316 | 0.008 | 0.215 |
| Adv. debiasing | 0.205 | 0.115 | 0.235 | 0.027 | 0.039 | 0.113 | 0.004 | 0.136 |
| DNN+FDP | 0.137 | 0.130 | 0.037 | 0.027 | 0.064 | 0.239 | 0.002 | 0.146 |
| FairTSK | 0.107 | 0.082 | 0.030 | 0.024 | 0.067 | 0.222 | 0.002 | 0.156 |
| FairTSK-0 | 0.120 | 0.091 | 0.013 | 0.022 | 0.070 | 0.247 | 0.000 | 0.139 |

**Table S11** Sensitivity of the dataset-level comparison to the HV reference point and to excluding the Diabetes control. Cells: mean HV difference FairTSK minus competitor (Holm-adjusted Wilcoxon $p$).

| **Reference FDP** | **Datasets** | **Friedman** $p$ | **vs DNN+FDP** | **vs FairTSK-0** | **vs Threshold Opt.** | **vs Exp. Gradient** | **vs Adv. debiasing** | **vs Reweighing** |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 8 | 0.050 | 0.0000 (1.000) | +0.0077 (0.273) | +0.0127 (1.000) | +0.0235 (0.273) | +0.0553 (0.273) | +0.0666 (0.094) |
| 0.1 | 7 (without Diabetes) | 0.022 | +0.0001 (1.000) | +0.0088 (0.313) | +0.0145 (1.000) | +0.0266 (0.313) | +0.0632 (0.234) | +0.0763 (0.094) |
| 0.2 | 8 | 0.016 | +0.0005 (0.844) | +0.0093 (0.328) | +0.0208 (0.625) | +0.0236 (0.047) | +0.0429 (0.219) | +0.0472 (0.078) |
| 0.2 | 7 (without Diabetes) | 0.012 | +0.0006 (1.000) | +0.0106 (0.328) | +0.0238 (0.594) | +0.0267 (0.094) | +0.0491 (0.188) | +0.0541 (0.094) |
| 0.3 | 8 | 0.007 | +0.0008 (0.547) | +0.0089 (0.328) | +0.0290 (0.328) | +0.0248 (0.047) | +0.0318 (0.313) | +0.0341 (0.078) |
| 0.3 | 7 (without Diabetes) | 0.004 | +0.0010 (0.375) | +0.0102 (0.328) | +0.0332 (0.328) | +0.0281 (0.094) | +0.0364 (0.313) | +0.0392 (0.094) |

**Table S12** Dataset-level comparison with split 0, which was also used in the pilot runs, removed (Wilcoxon over datasets, Holm-adjusted; confidence intervals unadjusted).

| **FairTSK vs.** | **Δ HV, test front [90% CI]** | **wins/8** | $p_{Holm}$ | **Δ acc@0.05 [90% CI]** | $p_{Holm}$ |
|---|---|---|---|---|---|
| DNN+FDP | +0.0034 [−0.0016, +0.0085] | 4 | 0.586 | +0.0004 [−0.0010, +0.0017] | 1.000 |
| FairTSK-0 | +0.0088 [−0.0025, +0.0202] | 6 | 0.586 | +0.0019 [+0.0000, +0.0038] | 0.547 |
| Threshold Opt. | +0.0217 [−0.0155, +0.0590] | 5 | 0.586 | −0.0081 [−0.0284, +0.0123] | 1.000 |
| Exp. Gradient | +0.0255 [+0.0115, +0.0395] | 8 | 0.047 | +0.0023 [−0.0010, +0.0055] | 0.547 |
| Adv. debiasing | +0.0461 [+0.0074, +0.0849] | 7 | 0.078 | −0.0143 [−0.0389, +0.0103] | 0.586 |
| Reweighing | +0.0502 [+0.0135, +0.0869] | 7 | 0.078 | −0.0160 [−0.0386, +0.0067] | 0.281 |

**Evaluation against the crisp core group.** On German and Bank the fuzzy-group methods are trained against *young*, whereas the crisp baselines are trained against its core (age ≤ 25). To check that this does not favour the fuzzy-group methods, Table S13 evaluates every family against the crisp core: the HV of the front of accuracy against the crisp gap, and the operating point selected on the validation crisp gap ($\epsilon = 0.05$). Against the classical crisp baselines, the fuzzy-penalty families keep the larger HV on both datasets (German: FairTSK-0 0.174, FairTSK 0.161, DNN+FDP 0.158 against at most 0.110; Bank: DNN+FDP and FairTSK 0.093 against at most 0.087). The gap penalty DiffDP, trained on the crisp group itself, does as well on German (0.160) and almost as well on Bank (0.090), as does GDP on age on Bank (0.090; German 0.131): evaluated against the crisp core, the fuzzy specification is not a disadvantage, and not an advantage over a penalty on the crisp group.

**Table S13** German and Bank evaluated against the crisp group age ≤ 25 (means over 10 splits).

| **Method** | **German: HV (crisp)** | **German: acc / crisp gap** | **Bank: HV (crisp)** | **Bank: acc / crisp gap** |
|---|---|---|---|---|
| Reweighing | 0.100 | 0.749 / 0.085 | 0.072 | 0.894 / 0.043 |
| Exp. Gradient | 0.101 | 0.741 / 0.056 | 0.077 | 0.892 / 0.018 |
| Threshold Opt. | 0.081 | 0.737 / 0.077 | 0.087 | 0.894 / 0.007 |
| Adv. debiasing | 0.110 | 0.748 / 0.095 | 0.080 | 0.894 / 0.039 |
| DiffDP (crisp group) | 0.160 | 0.732 / 0.033 | 0.090 | 0.893 / 0.025 |
| GDP (age) | 0.131 | 0.730 / 0.036 | 0.090 | 0.893 / 0.035 |
| DNN+FDP | 0.158 | 0.736 / 0.043 | 0.093 | 0.893 / 0.019 |
| FairTSK | 0.161 | 0.745 / 0.060 | 0.093 | 0.894 / 0.024 |
| FairTSK-0 | 0.174 | 0.736 / 0.029 | 0.080 | 0.892 / 0.022 |

**Table S14** Exponentiated Gradient with a LightGBM base learner (100 trees, learning rate 0.1, 31 leaves; same grid $\epsilon \in \{0.01,0.02,0.05,0.1\}$) compared with the LR base learner of the main comparison and with FairTSK: test-front HV and operating point at $\epsilon = 0.05$ (means over splits). On COMPAS no configuration met $\epsilon = 0.05$ on validation data in any split (on German in 2 of 10), and the least unfair one is reported. Both base learners are evaluated as randomised classifiers (Section 5). Dataset-level difference FairTSK minus Exponentiated Gradient (LightGBM): +0.007, Wilcoxon $p = 0.46$.

| **Dataset** | **Exp. Gradient (LR): HV** | **Exp. Gradient (LightGBM): HV** | **acc / FDP at** $\epsilon = 0.05$ | **FairTSK: HV** |
|---|---|---|---|---|
| German | 0.114 | 0.117 | 0.736 / 0.034 | 0.172 |
| Student | 0.068 | 0.062 | 0.851 / 0.031 | 0.080 |
| COMPAS | 0.100 | 0.085 | 0.622 / 0.125 | 0.104 |
| Default | 0.131 | 0.167 | 0.819 / 0.021 | 0.179 |
| Bank | 0.079 | 0.094 | 0.894 / 0.013 | 0.095 |
| Adult | 0.325 | 0.386 | 0.851 / 0.033 | 0.354 |
| Diabetes | 0.010 | 0.012 | 0.890 / 0.001 | 0.012 |
| Census-KDD | 0.199 | 0.235 | 0.954 / 0.048 | 0.219 |

With a LightGBM base learner on the same grid, Exponentiated Gradient has a larger HV than with LR on six datasets; FairTSK is better on four datasets (by 0.012–0.055), within 0.001 on Bank and Diabetes and worse on Adult and Census-KDD (by 0.032 and 0.016; mean difference +0.007, Wilcoxon $p = 0.46$). Excluding the uninformative Diabetes control, the comparison with the LR base learner gives $p_{Holm} = 0.09$–$0.31$ across reference points (Table S11), whereas no difference from DNN+FDP is detected at any reference point.

**Table S15** Recent in-processing penalties: test accuracy / FDP at the operating point selected on validation data for $\epsilon = 0.05$ (mean over splits). Where only some splits had a configuration that met $\epsilon$ on validation data, their number is given in parentheses; in the other splits the least unfair configuration is used.

| **Method** | **German** | **Student** | **COMPAS** | **Default** | **Bank** | **Adult** | **Diabetes** | **Census-KDD** | **Adult, *young*** |
|---|---|---|---|---|---|---|---|---|---|
| FairTSK | 0.742 / 0.032 | 0.852 / 0.026 | 0.565 / 0.020 | 0.819 / 0.018 | 0.893 / 0.014 | 0.840 / 0.049 | 0.889 / 0.000 | 0.953 / 0.044 | 0.820 / 0.087 (0/10) |
| DNN+FDP | 0.744 / 0.044 | 0.852 / 0.043 | 0.565 / 0.024 | 0.818 / 0.022 | 0.893 / 0.014 | 0.838 / 0.043 | 0.890 / 0.001 | 0.952 / 0.045 | 0.835 / 0.118 (0/10) |
| fairret (ℓ1) | 0.745 / 0.042 | 0.848 / 0.030 | 0.557 / 0.012 | 0.818 / 0.023 | 0.894 / 0.010 | 0.835 / 0.036 | 0.890 / 0.001 | 0.952 / 0.046 | 0.767 / 0.017 |
| fairret (KL) | 0.733 / 0.044 | 0.852 / 0.041 | 0.643 / 0.156 (0/10) | 0.818 / 0.024 | 0.894 / 0.020 | 0.802 / 0.058 (4/10) | 0.890 / 0.001 | 0.953 / 0.047 | 0.791 / 0.057 (4/10) |
| GDP | 0.743 / 0.042 | 0.848 / 0.031 | 0.546 / 0.001 | 0.818 / 0.024 | 0.893 / 0.019 | 0.838 / 0.036 | 0.890 / 0.001 | 0.953 / 0.046 | 0.794 / 0.048 (2/10) |
| DiffDP | 0.744 / 0.041 | 0.850 / 0.032 | 0.545 / 0.000 | 0.818 / 0.024 | 0.893 / 0.015 | 0.829 / 0.007 | 0.890 / 0.001 | 0.952 / 0.047 | 0.770 / 0.021 |
| HSIC | 0.743 / 0.036 | 0.849 / 0.034 | 0.609 / 0.092 (0/10) | 0.818 / 0.025 | 0.894 / 0.018 | 0.836 / 0.033 | 0.889 / 0.001 | 0.952 / 0.049 | 0.807 / 0.030 |

**Table S16** Recent in-processing penalties: normalised hypervolume (9) of the *validation-selected* front (configurations non-dominated on validation data, evaluated on test data; mean over splits; best per dataset in bold). Mean rank, Δ HV (FairTSK minus method), wins and $p_{Holm}$ as in Table S7.

| **Dataset** | **FairTSK** | **DNN+FDP** | **fairret (ℓ1)** | **fairret (KL)** | **GDP** | **DiffDP** | **HSIC** |
|---|---|---|---|---|---|---|---|
| **German** | 0.149 | **0.156** | 0.139 | 0.124 | 0.142 | 0.137 | 0.146 |
| **Student** | 0.047 | 0.064 | 0.059 | 0.054 | 0.059 | 0.046 | **0.068** |
| **COMPAS** | 0.104 | **0.106** | 0.033 | 0.046 | 0.062 | 0.043 | 0.098 |
| **Default** | **0.174** | 0.170 | 0.171 | 0.169 | 0.172 | 0.172 | 0.173 |
| **Bank** | 0.091 | 0.091 | 0.089 | 0.091 | 0.089 | 0.089 | **0.094** |
| **Adult** | 0.345 | **0.351** | 0.338 | 0.223 | 0.340 | 0.343 | 0.347 |
| **Diabetes** | 0.011 | 0.011 | **0.012** | 0.011 | **0.012** | **0.012** | 0.011 |
| **Census-KDD** | **0.218** | 0.213 | 0.212 | 0.212 | 0.213 | 0.212 | 0.211 |
| **Mean rank** | 3.25 | 2.63 | 5.00 | 5.25 | 3.75 | 5.00 | 3.13 |
| **Δ HV** (FairTSK minus method) | — | −0.003 | +0.011 | +0.026 | +0.006 | +0.011 | −0.001 |
| wins/8 ($p_{Holm}$) | — | 2/8 (0.977) | 6/8 (0.977) | 5/8 (0.977) | 6/8 (0.977) | 7/8 (0.141) | 4/8 (0.977) |
| **Adult, *young*:** HV | 0.188 | 0.149 | 0.188 | 0.193 | 0.203 | 0.206 | **0.256** |
| Δ HV ($p_{Holm}$) | — | +0.039 (0.503) | +0.001 (1.000) | −0.005 (1.000) | −0.015 (1.000) | −0.017 (1.000) | −0.067 (0.025) |

**The ℓ1 loss of fairret.** By Remark 1(d) of the main article, it penalises the same parity gap as DNN+FDP, scaled by $1/E[h]$, but in absolute rather than squared form. On COMPAS its front is much smaller (HV 0.033 against 0.106), because its grid jumps from FDP 0.203 ($\lambda = 0.3$) to 0.012 ($\lambda = 1$) and accuracy from 0.671 to 0.557 (test means over splits): the absolute-value loss produces an abrupt trade-off where the squared penalty traces a gradual one. Equal targets therefore do not imply equal fronts on a finite grid. On Adult with *young*, the HSIC penalty reaches accuracy 0.807 at FDP 0.030 at $\epsilon = 0.05$, and its front is larger than that of every method of Table S17, Threshold Optimizer included (0.232).

**Table S17** Adult with the fuzzy group *young* as protected group (age and sex are not inputs; 10 splits; means, HV with s.d.). Operating point: Exponentiated Gradient met validation FDP $\leq 0.05$ in all 10 splits and Threshold Optimizer in 5; no other family met it with the grid of the main comparison, and for these the least unfair configuration is reported. Crisp gap: decision-rate difference for the core age $\leq 25$. Δ HV: FairTSK minus competitor, Nadeau–Bengio test, Holm-adjusted over six comparisons.

| **Method** | **HV (FDP, young)** | **acc / FDP at** $\epsilon = 0.05$ | **crisp gap (age ≤ 25)** | **HV (crisp gap)** | **Δ HV vs FairTSK** ($p_{Holm}$) |
|---|---|---|---|---|---|
| LR | — | 0.847 / 0.191 | 0.222 | — | — |
| LightGBM | — | 0.864 / 0.197 | 0.225 | — | — |
| Reweighing | 0.036 ± 0.010 | 0.862 / 0.183 | 0.210 | 0.000 | +0.152 (< 0.001) |
| Exp. Gradient | 0.220 ± 0.010 | 0.799 / 0.040 | 0.022 | 0.239 | −0.032 (0.278) |
| Threshold Opt. | 0.232 ± 0.011 | 0.828 / 0.048 | 0.009 | 0.293 | −0.044 (0.212) |
| Adv. debiasing | 0.060 ± 0.028 | 0.845 / 0.169 | 0.196 | 0.018 | +0.129 (0.003) |
| DNN+FDP | 0.150 ± 0.017 | 0.835 / 0.118 | 0.134 | 0.122 | +0.038 (0.278) |
| FairTSK | 0.188 ± 0.031 | 0.820 / 0.087 | 0.098 | 0.165 | — |
| FairTSK-0 | 0.146 ± 0.021 | 0.835 / 0.121 | 0.138 | 0.110 | +0.042 (0.278) |

**Adult with *young*.** Exponentiated Gradient has the largest test-front HV among the methods of this table that do not use the group at prediction time (0.220 against 0.188 for FairTSK, $p_{Holm} = 0.28$) and is the only in-processing method of this table that reaches validation FDP ≤ 0.05 on all ten splits (accuracy 0.799, FDP 0.040); among the recent penalties, fairret-ℓ1, DiffDP and HSIC also reach it on all ten (Table S15). FairTSK has a larger front than DNN+FDP (0.150) and FairTSK-0 (0.146) ($p_{Holm} = 0.28$ for both) and than Reweighing and adversarial debiasing ($p_{Holm} \leq 0.003$). The FDP-penalty families do not reach the target with the grid of the main comparison (FairTSK: accuracy 0.820, FDP 0.087): the squared penalty is too weak at $\lambda \leq 100$ and changes abruptly above it. With the extended grid ($\lambda \in \{300, 1000, 3000\}$, Table S18), DNN+FDP reaches test FDP 0.065 at accuracy 0.805 ($\lambda = 300$) and 0.002 at 0.754 ($\lambda = 1000$), against a majority rate of 0.752; FairTSK reaches 0.049 at 0.795 and 0.015 at 0.765.

**Table S18** Sensitivity to a symmetric extension of the trade-off grids. Rule, fixed before the extension runs and applied with validation data only: if for some split no configuration of a family reaches validation FDP $\leq 0.05$ on a dataset, that family's grid is extended on all splits of the dataset by three stronger values ($\lambda_{\max} \times \{3, 10, 30\}$; Exponentiated Gradient: bound $\epsilon_{\min}/\{3,10,30\}$; adversarial debiasing: $\alpha_{\max} \times \{3,10,30\}$). Reweighing and Threshold Optimizer have no trade-off parameter. HV of the test front; mean rank among the ten families of this table over the eight datasets; Δ HV = FairTSK minus method, Wilcoxon over the eight datasets and Nadeau–Bengio over the 10 splits of Adult with *young*, each Holm-adjusted over the nine comparisons.

| **Method** | **Extended on** | **Mean HV, 8 datasets: fixed → extended** | **Mean rank: fixed → extended** | **Δ HV vs FairTSK, wins** ($p_{Holm}$), **extended** | **Adult, *young*: HV fixed → extended** | **Δ HV** ($p_{Holm}$), **extended** |
|---|---|---|---|---|---|---|
| FairTSK | Adult (*young*) | 0.152 → 0.152 | 3.38 → 3.50 | — | 0.188 → 0.230 | — |
| FairTSK-0 | Adult (*young*) | 0.143 → 0.143 | 5.50 → 5.50 | +0.009, 6/8 (0.547) | 0.146 → 0.200 | +0.030 (0.040) |
| DNN+FDP | Adult (*young*) | 0.151 → 0.151 | 3.63 → 3.63 | +0.000, 3/8 (0.844) | 0.150 → 0.207 | +0.023 (0.062) |
| Exp. Gradient | German, Student | 0.128 → 0.129 | 8.63 → 8.75 | +0.023, 8/8 (0.070) | 0.220 → 0.220 | +0.010 (0.343) |
| Adv. debiasing | German, Student, COMPAS, Adult, Adult (*young*) | 0.109 → 0.119 | 8.00 → 7.88 | +0.033, 6/8 (0.547) | 0.060 → 0.110 | +0.121 (0.041) |
| fairret (ℓ1) | — | 0.139 → 0.139 | 4.88 → 4.88 | +0.013, 5/8 (0.586) | 0.188 → 0.188 | +0.043 (0.186) |
| fairret (KL) | COMPAS, Adult, Adult (*young*) | 0.126 → 0.131 | 6.25 → 6.13 | +0.021, 7/8 (0.125) | 0.194 → 0.206 | +0.025 (0.305) |
| GDP | Adult (*young*) | 0.142 → 0.142 | 5.00 → 5.25 | +0.010, 6/8 (0.469) | 0.203 → 0.203 | +0.027 (0.040) |
| DiffDP | — | 0.141 → 0.141 | 5.25 → 5.25 | +0.011, 7/8 (0.164) | 0.206 → 0.206 | +0.024 (0.343) |
| HSIC | COMPAS | 0.148 → 0.149 | 4.50 → 4.25 | +0.003, 4/8 (0.625) | 0.256 → 0.256 | −0.025 (0.072) |

![**Fig. S3** Mean ranks of the fairness-aware methods by dataset-level hypervolume (test fronts, lower is better), with the Nemenyi critical difference at α = 0.05](figures/fig_cd.png)

**Table S19** FairTSK versus interpretable fairness-aware models: test accuracy / FDP at the operating point ($\epsilon = 0.05$), HV of the test front and of the validation-selected front, and model size at the operating point (leaves; rules of the list including the default rule). Means over splits. Dataset-level differences FairTSK minus fair tree / FairCORELS: test-front HV +0.047 (90% CI [+0.006, +0.088]) / +0.063 ([+0.006, +0.119]), Holm-adjusted $p = 0.11$ for both; validation-selected fronts $p = 0.30$.

| **Dataset** | **FairTSK: acc / FDP** | **HV test / val.** | **Fair tree: acc / FDP** | **HV test / val.** | **Leaves** | **FairCORELS: acc / FDP** | **HV test / val.** | **Rules** |
|---|---|---|---|---|---|---|---|---|
| German | 0.742 / 0.032 | 0.172/0.149 | 0.716 / 0.029 | 0.089/0.049 | 15.8 | 0.703 / 0.047 | 0.045/0.035 | 5.0 |
| Student | 0.852 / 0.026 | 0.080/0.047 | 0.842 / 0.036 | 0.091/0.071 | 18.4 | 0.851 / 0.040 | 0.080/0.076 | 5.1 |
| COMPAS | 0.565 / 0.020 | 0.104/0.104 | 0.570 / 0.020 | 0.070/0.066 | 17.8 | 0.572 / 0.026 | 0.106/0.106 | 4.7 |
| Default | 0.819 / 0.018 | 0.179/0.174 | 0.819 / 0.022 | 0.178/0.176 | 20.8 | 0.819 / 0.016 | 0.173/0.173 | 2.2 |
| Bank | 0.893 / 0.014 | 0.095/0.091 | 0.893 / 0.007 | 0.091/0.087 | 53.6 | 0.893 / 0.008 | 0.084/0.084 | 2.2 |
| Adult | 0.840 / 0.049 | 0.354/0.345 | 0.804 / 0.047 | 0.225/0.224 | 33.2 | 0.791 / 0.035 | 0.180/0.178 | 5.0 |
| Diabetes | 0.889 / 0.000 | 0.012/0.011 | 0.890 / 0.001 | 0.013/0.011 | 24.2 | 0.890 / 0.000 | 0.011/0.011 | 1.0 |
| Census-KDD | 0.953 / 0.044 | 0.219/0.218 | 0.943 / 0.014 | 0.081/0.072 | 60.6 | 0.940 / 0.006 | 0.033/0.033 | 2.8 |

The fair decision tree reaches about the same front as FairTSK or a better one on Student, Default, Bank and Diabetes, and FairCORELS on Student, COMPAS (0.106 against 0.104), Default and Diabetes (on Bank it is lower, 0.084 against 0.095). On the datasets with many informative features they are clearly worse (test-front HV on Adult 0.354 for FairTSK against 0.225 and 0.180; Census-KDD 0.219 against 0.081 and 0.033; German 0.172 against 0.089 and 0.045), but across all eight datasets neither difference is significant after Holm adjustment ($p = 0.11$).

**Table S20** FDP for the fuzzy group *young* versus continuous-attribute penalties (10 splits; means, standard deviations of HV 0.008–0.039). HV on the front of accuracy against FDP for *young*; operating point at $\epsilon = 0.05$; abs. corr(age): absolute correlation between test decisions and age. Δ HV = method minus DNN+FDP; $p_{Holm}$: Nadeau–Bengio test, Holm-adjusted over eight comparisons.

| **Penalty** | **Bank: HV** | **acc / FDP (young) / abs. corr(age)** | **Δ HV vs DNN+FDP ($p_{Holm}$)** | **German: HV** | **acc / FDP (young) / abs. corr(age)** | **Δ HV vs DNN+FDP ($p_{Holm}$)** |
|---|---|---|---|---|---|---|
| DNN+FDP (fuzzy *young*) | 0.095 | 0.893 / 0.014 / 0.086 | — | 0.174 | 0.744 / 0.044 / 0.047 | — |
| DNN+Cov(age) | 0.086 | 0.893 / 0.028 / 0.032 | −0.009 (0.592) | 0.152 | 0.739 / 0.046 / 0.058 | −0.021 (0.677) |
| DNN+HGR(age) | 0.089 | 0.893 / 0.017 / 0.027 | −0.006 (0.733) | 0.132 | 0.734 / 0.053 / 0.045 | −0.041 (0.232) |
| LR+Cov(s) (Zafar et al. 2017) | 0.084 | 0.893 / 0.012 / 0.058 | −0.011 (0.677) | 0.160 | 0.744 / 0.041 / 0.065 | −0.014 (0.733) |
| LR+Cov(age) | 0.079 | 0.892 / 0.024 / 0.022 | −0.016 (0.456) | 0.144 | 0.737 / 0.045 / 0.088 | −0.029 (0.481) |
| Unconstrained DNN | — | 0.893 / 0.024 / 0.055 | — | — | 0.748 / 0.069 / 0.051 | — |

The covariance and HGR penalties on age lower the overall age correlation of decisions to 0.022–0.032 but leave the gap for the young at 0.017–0.028; FDP lowers that gap to 0.014. None of the HV differences is significant (all $p_{Holm} \geq 0.23$). On Bank, FDP *increases* the age correlation of decisions from 0.055 to 0.086; Table S21 shows that this is because it raises the advantage of the over-60s (DNN: from 0.268 to 0.323 above the overall rate, Nadeau–Bengio $p = 0.010$; FairTSK: 0.217 to 0.259, $p = 0.19$).

# S4. Where FDP moves disparity along the age axis

**Table S21** Decision rate in each age band minus the overall decision rate (test data, means over 10 splits), without penalty ($\lambda = 0$) and with the FDP penalty for *young* ($\lambda = 10$). The last rows give the mean number of test instances per band; the German bands above 45 are small.

| **Dataset** | **Model** | λ | **Accuracy** | **abs. corr(age)** | **≤25** | **26–30** | **31–35** | **36–45** | **46–60** | **>60** |
|---|---|---|---|---|---|---|---|---|---|---|
| Bank | DNN | 0 | 0.893 | 0.055 | +0.067 | +0.020 | −0.012 | −0.018 | −0.012 | +0.268 |
| Bank | DNN | 10 | 0.893 | 0.122 | +0.001 | −0.001 | −0.013 | −0.014 | −0.005 | +0.323 |
| Bank | FairTSK | 0 | 0.894 | 0.043 | +0.062 | +0.016 | −0.009 | −0.015 | −0.011 | +0.217 |
| Bank | FairTSK | 10 | 0.893 | 0.106 | +0.002 | +0.000 | −0.009 | −0.012 | −0.005 | +0.259 |
| German | DNN | 0 | 0.748 | 0.051 | −0.065 | −0.030 | +0.031 | +0.081 | −0.035 | +0.060 |
| German | DNN | 10 | 0.751 | 0.057 | −0.012 | +0.001 | +0.016 | +0.042 | −0.068 | +0.010 |
| German | FairTSK | 0 | 0.752 | 0.046 | −0.076 | −0.006 | +0.026 | +0.077 | −0.046 | +0.036 |
| German | FairTSK | 10 | 0.749 | 0.068 | −0.023 | +0.013 | +0.021 | +0.033 | −0.067 | +0.006 |
| Bank | test instances per band | | | | 267 | 1123 | 1974 | 2777 | 2657 | 245 |
| German | test instances per band | | | | 38 | 48 | 35 | 42 | 29 | 8 |

# S5. Decomposition: further results

**Corollary S1 (Bound).** With $D := \max_{l}\bar{r}_{l} - \min_{l}\bar{r}_{l}$ and $TV(m^{G},m^{\neg G}) = \frac{1}{2}\sum_{l}|m_{l}^{G} - m_{l}^{\neg G}|$, $\mathrm{FDP}_{G}(\hat{y}) \leq TV\cdot D + \sum_{l}\bar{m}_{l}\,|r_{l}^{G} - r_{l}^{\neg G}|$. *Proof.* Choose $c$ as the midpoint of the $\bar r_l$ in $\mathcal R = \sum_l (m_l^G - m_l^{\neg G})(\bar r_l - c)$; the second term is the triangle inequality. $\square$ Hence $\mathrm{FDP}_G(\hat y) = 0$ if $r_l^G = r_l^{\neg G}$ for all $l$ and either $m^G = m^{\neg G}$ or all $\bar r_l$ are equal.

![**Fig. S4** Theorem 1 decomposition of the score-level gap (mean over splits) for the unconstrained model (Unc.), the rule-local penalty (Rule, λ = 30 and 100) and the total penalty (Total, λ = 10)](figures/fig_displacement.png)

**Table S22** Pearson correlation between the absolute score-level gap and the decision-level FDP over the trained TSK models of the main comparison (FairTSK, FairTSK-0, FairTSK-rule; all splits and penalty weights). On Diabetes both gaps are essentially zero.

| **Dataset** | **Models** | **Pearson** $r$ |
|---|---|---|
| Adult | 150 | 0.99 |
| Bank | 150 | 0.70 |
| COMPAS | 150 | 0.86 |
| Census-KDD | 75 | 0.98 |
| Default | 150 | 0.87 |
| Diabetes | 75 | −0.04 |
| German | 150 | 0.79 |
| Student | 150 | 0.71 |
| All | 1050 | 0.82 |

**Table S23** Displacement across splits: change from the unconstrained FairTSK to FairTSK-rule (rule-local penalty (5)) on the same split, mean over splits (10; 5 for Diabetes and Census-KDD), with the paired Nadeau–Bengio corrected resampled $t$-test. Retained score gap: mean score-level gap of FairTSK-rule divided by that of the unconstrained model, computed from unrounded means over splits (not given where the unconstrained gap is below 0.005). Δ abs. score-level gap: change of the absolute score-level gap (negative = smaller gap). No adjustment for multiplicity.

| **Dataset** | **λ** | **retained score gap** | **Δ$\mathcal R$** ($p$) | **Δ abs. score-level gap** ($p$) | **Δ FDP** ($p$) |
|---|---|---|---|---|---|
| German | 30 | 1.00 | −0.049 (0.014) | 0.000 (0.986) | +0.011 (0.740) |
| German | 100 | 0.48 | −0.025 (0.204) | −0.021 (0.245) | −0.024 (0.458) |
| Student | 30 | 0.50 | −0.004 (0.376) | −0.012 (0.190) | −0.010 (0.575) |
| Student | 100 | 0.19 | 0.000 (0.918) | −0.016 (0.115) | −0.033 (0.238) |
| COMPAS | 30 | 1.01 | −0.064 (< 0.001) | +0.002 (0.203) | +0.005 (0.414) |
| COMPAS | 100 | 1.01 | −0.064 (< 0.001) | +0.001 (0.404) | +0.010 (0.011) |
| Default | 30 | 0.99 | +0.013 (< 0.001) | 0.000 (0.783) | +0.001 (0.823) |
| Default | 100 | 0.99 | +0.013 (< 0.001) | 0.000 (0.897) | +0.001 (0.702) |
| Bank | 30 | 0.93 | +0.024 (< 0.001) | −0.002 (0.253) | −0.006 (0.220) |
| Bank | 100 | 0.98 | +0.025 (< 0.001) | −0.001 (0.604) | +0.002 (0.605) |
| Adult | 30 | 0.99 | −0.085 (< 0.001) | −0.001 (0.699) | +0.001 (0.856) |
| Adult | 100 | 1.00 | −0.087 (< 0.001) | +0.001 (0.805) | −0.001 (0.605) |
| Diabetes | 30 | — | +0.001 (0.281) | +0.001 (0.591) | 0.000 (0.727) |
| Diabetes | 100 | — | 0.000 (0.418) | +0.001 (0.570) | 0.000 (0.789) |
| Census-KDD | 30 | 0.93 | −0.051 (< 0.001) | −0.004 (0.077) | −0.007 (0.068) |
| Census-KDD | 100 | 0.82 | −0.046 (0.007) | −0.011 (0.269) | −0.010 (0.238) |

**Table S24** Smallest change of the gap excluded by the corrected 90% interval, with and without the rule-local penalty (FairTSK-rule minus unconstrained FairTSK on the same split). Unconstr. gap: score-level gap of the unconstrained model. Δ gap: mean change of the signed score-level gap with its Nadeau–Bengio corrected 95% confidence interval; $d_z$: mean change divided by its standard deviation over splits. Margin $b$: the smallest equivalence margin for which the two one-sided corrected $t$-tests at level 0.05 (equivalently, the corrected 90% interval inside $[-b, b]$) would declare the change equivalent to zero at that margin; rel.: $b$ divided by the absolute unconstrained gap (not given where it is below 0.005). The last two columns give the same for decision-level FDP. Margins are reported rather than tested against a pre-specified bound, so the table states how small a change the data can exclude.

| **Dataset** | **λ** | **unconstr. gap** | **Δ gap [95% CI]** | **$d_z$** | **margin $b$ (rel.)** | **Δ FDP [95% CI]** | **margin $b$** |
|---|---|---|---|---|---|---|---|
| German | 30 | −0.050 | 0.000 [−0.026, +0.026] | +0.01 | 0.021 (0.42) | +0.011 [−0.062, +0.084] | 0.070 |
| German | 100 | −0.050 | +0.026 [−0.012, +0.064] | +1.02 | 0.057 (1.14) | −0.024 [−0.094, +0.046] | 0.081 |
| Student | 30 | −0.027 | +0.013 [−0.003, +0.030] | +1.25 | 0.027 (0.99) | −0.010 [−0.049, +0.029] | 0.042 |
| Student | 100 | −0.027 | +0.022 [+0.004, +0.040] | +1.82 | 0.036 (1.36) | −0.033 [−0.091, +0.026] | 0.080 |
| COMPAS | 30 | −0.117 | −0.002 [−0.004, +0.001] | −0.90 | 0.004 (0.03) | +0.005 [−0.008, +0.019] | 0.016 |
| COMPAS | 100 | −0.117 | −0.001 [−0.005, +0.002] | −0.58 | 0.004 (0.04) | +0.010 [+0.003, +0.017] | 0.016 |
| Default | 30 | 0.019 | 0.000 [−0.002, +0.002] | −0.19 | 0.002 (0.11) | +0.001 [−0.006, +0.007] | 0.006 |
| Default | 100 | 0.019 | 0.000 [−0.002, +0.002] | −0.09 | 0.002 (0.11) | +0.001 [−0.005, +0.008] | 0.006 |
| Bank | 30 | 0.033 | −0.002 [−0.007, +0.002] | −0.80 | 0.006 (0.17) | −0.006 [−0.016, +0.004] | 0.014 |
| Bank | 100 | 0.033 | −0.001 [−0.004, +0.002] | −0.35 | 0.003 (0.10) | +0.002 [−0.008, +0.013] | 0.011 |
| Adult | 30 | −0.187 | +0.001 [−0.005, +0.007] | +0.26 | 0.006 (0.03) | +0.001 [−0.007, +0.008] | 0.007 |
| Adult | 100 | −0.187 | −0.001 [−0.005, +0.004] | −0.17 | 0.004 (0.02) | −0.001 [−0.008, +0.005] | 0.006 |
| Diabetes | 30 | 0.000 | +0.002 [−0.001, +0.004] | +1.26 | 0.003 (—) | 0.000 [−0.002, +0.002] | 0.002 |
| Diabetes | 100 | 0.000 | 0.000 [−0.004, +0.004] | +0.13 | 0.003 (—) | 0.000 [−0.003, +0.002] | 0.002 |
| Census-KDD | 30 | −0.058 | +0.004 [−0.001, +0.009] | +1.73 | 0.008 (0.14) | −0.007 [−0.014, +0.001] | 0.013 |
| Census-KDD | 100 | −0.058 | +0.011 [−0.012, +0.034] | +0.94 | 0.028 (0.49) | −0.010 [−0.031, +0.010] | 0.026 |

**Table S25** Sensitivity of the classification of displacement as complete ($|\mathcal W| \leq w$ and at least a share $r$ of the score-level gap retained under the rule-local penalty) or partial, for the thresholds $r / w$ in the column heads; Section 6.3 uses 0.9 / 0.002. FairTSK, test data, means over splits; retained: score-level gap divided by that of the unconstrained model (not given where it is below 0.005 in absolute value).

| **Dataset** | **λ** | $\mathcal W$ | **retained** | **0.9 / 0.002** | **0.8 / 0.002** | **0.95 / 0.002** | **0.9 / 0.001** | **0.9 / 0.005** |
|---|---|---|---|---|---|---|---|---|
| German | 30 | +0.0002 | 1.00 | complete | complete | complete | complete | complete |
| German | 100 | +0.0017 | 0.48 | partial | partial | partial | partial | partial |
| Student | 30 | −0.0093 | 0.50 | partial | partial | partial | partial | partial |
| Student | 100 | −0.0053 | 0.19 | partial | partial | partial | partial | partial |
| COMPAS | 30 | −0.0008 | 1.01 | complete | complete | complete | complete | complete |
| COMPAS | 100 | −0.0005 | 1.01 | complete | complete | complete | complete | complete |
| Default | 30 | +0.0002 | 0.99 | complete | complete | complete | complete | complete |
| Default | 100 | 0.0000 | 0.99 | complete | complete | complete | complete | complete |
| Bank | 30 | +0.0006 | 0.93 | complete | complete | partial | complete | complete |
| Bank | 100 | +0.0005 | 0.98 | complete | complete | complete | complete | complete |
| Adult | 30 | −0.0003 | 0.99 | complete | complete | complete | complete | complete |
| Adult | 100 | +0.0002 | 1.00 | complete | complete | complete | complete | complete |
| Diabetes | 30 | +0.0009 | — | — | — | — | — | — |
| Diabetes | 100 | −0.0001 | — | — | — | — | — | — |
| Census-KDD | 30 | −0.0017 | 0.93 | complete | complete | partial | partial | complete |
| Census-KDD | 100 | −0.0005 | 0.82 | partial | complete | partial | partial | partial |
| ACSIncome CA (sex) | 30 | −0.0003 | 0.83 | partial | complete | partial | partial | partial |
| ACSIncome CA (sex) | 100 | +0.0003 | 0.97 | complete | complete | complete | complete | complete |
| ACSIncome CA (*young*) | 30 | −0.0001 | 0.98 | complete | complete | complete | complete | complete |
| ACSIncome CA (*young*) | 100 | +0.0005 | 0.98 | complete | complete | complete | complete | complete |
| ACSIncome NY (sex) | 30 | −0.0013 | 0.80 | partial | complete | partial | partial | partial |
| ACSIncome NY (sex) | 100 | +0.0001 | 0.96 | complete | complete | complete | complete | complete |
| ACSIncome TX (sex) | 30 | −0.0005 | 0.89 | partial | complete | partial | partial | partial |
| ACSIncome TX (sex) | 100 | +0.0002 | 0.97 | complete | complete | complete | complete | complete |
| ACSEmployment CA (sex) | 30 | −0.0001 | — | — | — | — | — | — |
| ACSEmployment CA (sex) | 100 | 0.0000 | — | — | — | — | — | — |

**Table S26** Agreement with the unconstrained FairTSK (U) of the same split on test data (Adult with sex and with *young*, COMPAS; 10 splits each, $L = 16$). U, other seed: unconstrained FairTSK with another initialisation and mini-batch order; rule-local, total and split-share penalties with $\lambda$ in parentheses. Corr.: Pearson correlation of the test scores; mean abs. score change: mean $|\hat y - \hat y_U|$; changed decisions: share of test instances whose decision at 0.5 differs from U. RL − U2: paired difference, rule-local minus other seed, with the Nadeau–Bengio corrected test.

| **Dataset** | **Model** | **$\mathcal R$ / $\mathcal W$ / score gap** | **FDP** | **corr. with U** | **mean abs. score change** | **changed decisions** |
|---|---|---|---|---|---|---|
| Adult (sex) | U, other seed | −0.095 / −0.091 / −0.187 | 0.187 | 0.993 | 0.019 | 2.1% |
| Adult (sex) | rule-local (100) | −0.188 / 0.000 / −0.188 | 0.187 | 0.988 | 0.025 | 2.7% |
| Adult (sex) | total (10) | −0.030 / +0.003 / −0.027 | 0.015 | 0.904 | 0.090 | 9.8% |
| Adult (sex) | split-share (10) | −0.009 / −0.021 / −0.029 | 0.012 | 0.903 | 0.090 | 10.1% |
| | RL − U2, corr | | | −0.005 [−0.009, −0.002] (0.006) | |  |
| | RL − U2, flip | | |  | | +0.6 [−0.1, +1.3] (0.066) pts |
| Adult (*young*) | U, other seed | −0.113 / −0.087 / −0.200 | 0.191 | 0.994 | 0.017 | 1.8% |
| Adult (*young*) | rule-local (100) | −0.201 / 0.000 / −0.201 | 0.189 | 0.989 | 0.023 | 2.4% |
| Adult (*young*) | total (10) | −0.042 / +0.014 / −0.028 | 0.127 | 0.864 | 0.099 | 6.1% |
| Adult (*young*) | split-share (10) | −0.008 / −0.024 / −0.032 | 0.119 | 0.854 | 0.108 | 7.5% |
| | RL − U2, corr | | | −0.004 [−0.013, +0.005] (0.311) | |  |
| | RL − U2, flip | | |  | | +0.5 [−0.5, +1.6] (0.266) pts |
| COMPAS | U, other seed | −0.058 / −0.060 / −0.119 | 0.231 | 0.995 | 0.016 | 2.9% |
| COMPAS | rule-local (100) | −0.118 / 0.000 / −0.118 | 0.237 | 0.989 | 0.022 | 3.9% |
| COMPAS | total (10) | −0.011 / −0.028 / −0.038 | 0.177 | 0.890 | 0.107 | 12.4% |
| COMPAS | split-share (10) | −0.007 / −0.032 / −0.039 | 0.178 | 0.931 | 0.111 | 13.5% |
| | RL − U2, corr | | | −0.005 [−0.013, +0.002] (0.150) | |  |
| | RL − U2, flip | | |  | | +1.0 [−1.7, +3.7] (0.427) pts |

**Table S27** FairTSK with and without the load-balancing term of (3) ($\lambda_b = 0.1$ and 0), unconstrained and with the rule-local penalty ($\lambda = 100$); test data, means over 10 splits; $\mathcal R$, $\mathcal W$ and the gap at score level.

| **Dataset** | **Model** | **load balancing** | **acc.** | **FDP** | **$\mathcal R$** | **$\mathcal W$** | **score gap** |
|---|---|---|---|---|---|---|---|
| Adult (sex) | unconstrained | yes | 0.852 | 0.189 | −0.101 | −0.086 | −0.187 |
| Adult (sex) | unconstrained | no | 0.851 | 0.184 | −0.050 | −0.136 | −0.185 |
| Adult (sex) | rule-local (100) | yes | 0.853 | 0.187 | −0.188 | 0.000 | −0.188 |
| Adult (sex) | rule-local (100) | no | 0.852 | 0.186 | −0.185 | 0.000 | −0.185 |
| Adult (*young*) | unconstrained | yes | 0.848 | 0.191 | −0.116 | −0.085 | −0.200 |
| Adult (*young*) | unconstrained | no | 0.849 | 0.190 | −0.030 | −0.171 | −0.200 |
| Adult (*young*) | rule-local (100) | yes | 0.849 | 0.189 | −0.201 | 0.000 | −0.201 |
| Adult (*young*) | rule-local (100) | no | 0.850 | 0.191 | −0.199 | 0.000 | −0.200 |
| COMPAS | unconstrained | yes | 0.681 | 0.227 | −0.054 | −0.063 | −0.117 |
| COMPAS | unconstrained | no | 0.681 | 0.227 | −0.064 | −0.054 | −0.118 |
| COMPAS | rule-local (100) | yes | 0.683 | 0.237 | −0.118 | 0.000 | −0.118 |
| COMPAS | rule-local (100) | no | 0.683 | 0.230 | −0.118 | 0.000 | −0.119 |

**Table S28** Decision-level gap of the unconstrained (U) and rule-local (RL, $\lambda = 100$) FairTSK at thresholds $t$ from 0.3 to 0.7, and the share of decisions that differ from U for RL and for U trained with another seed (U2); paired differences with Nadeau–Bengio 95% intervals. Test data, means over 10 splits.

| **Dataset** | **threshold** | **decision gap U / RL** | **Δ gap RL − U** [95% CI] | **changed decisions RL / U2** | **RL − U2** [95% CI] ($p$) |
|---|---|---|---|---|---|
| Adult (sex) | 0.3 | −0.282 / −0.289 | −0.007 [−0.019, +0.006] | 3.4% / 2.6% | +0.8 [+0.2, +1.5] (0.021) |
| Adult (sex) | 0.4 | −0.235 / −0.236 | −0.001 [−0.012, +0.010] | 3.3% / 2.5% | +0.7 [+0.2, +1.3] (0.018) |
| Adult (sex) | 0.5 | −0.189 / −0.187 | +0.001 [−0.005, +0.008] | 2.7% / 2.1% | +0.6 [−0.1, +1.3] (0.066) |
| Adult (sex) | 0.6 | −0.147 / −0.143 | +0.005 [−0.002, +0.011] | 2.4% / 1.9% | +0.5 [+0.2, +0.9] (0.007) |
| Adult (sex) | 0.7 | −0.111 / −0.103 | +0.008 [+0.001, +0.015] | 2.1% / 1.7% | +0.5 [0.0, +1.0] (0.063) |
| Adult (*young*) | 0.3 | −0.281 / −0.280 | +0.001 [−0.006, +0.007] | 3.0% / 2.3% | +0.7 [−0.6, +2.0] (0.248) |
| Adult (*young*) | 0.4 | −0.233 / −0.229 | +0.003 [−0.006, +0.012] | 2.7% / 2.0% | +0.7 [−0.8, +2.1] (0.308) |
| Adult (*young*) | 0.5 | −0.191 / −0.189 | +0.002 [−0.006, +0.009] | 2.4% / 1.8% | +0.5 [−0.5, +1.6] (0.266) |
| Adult (*young*) | 0.6 | −0.156 / −0.154 | +0.001 [−0.007, +0.009] | 2.1% / 1.6% | +0.5 [−0.7, +1.7] (0.359) |
| Adult (*young*) | 0.7 | −0.116 / −0.117 | −0.001 [−0.012, +0.010] | 2.0% / 1.6% | +0.4 [−0.9, +1.7] (0.481) |
| COMPAS | 0.3 | −0.130 / −0.145 | −0.015 [−0.028, −0.001] | 3.0% / 1.7% | +1.3 [−0.5, +3.1] (0.135) |
| COMPAS | 0.4 | −0.187 / −0.194 | −0.007 [−0.028, +0.013] | 3.9% / 2.4% | +1.5 [−1.3, +4.3] (0.261) |
| COMPAS | 0.5 | −0.227 / −0.237 | −0.010 [−0.017, −0.003] | 3.9% / 2.9% | +1.0 [−1.7, +3.7] (0.427) |
| COMPAS | 0.6 | −0.235 / −0.236 | −0.001 [−0.011, +0.009] | 3.0% / 2.6% | +0.4 [−1.3, +2.1] (0.610) |
| COMPAS | 0.7 | −0.214 / −0.215 | −0.001 [−0.016, +0.014] | 3.5% / 2.5% | +1.0 [−2.6, +4.6] (0.535) |

**Table S29** Softmax temperature $\tau$ of (2): Theorem 1 decomposition (score level) of the unconstrained (U) and rule-local (RL, $\lambda = 100$) FairTSK, retained score-level gap, decision-level FDP and accuracy. Test data, means over 10 splits.

| **Dataset** | **τ** | **U:** $\mathcal R$ / $\mathcal W$ / **gap** | **RL:** $\mathcal R$ / $\mathcal W$ / **gap** | **retained** | **FDP U / RL** | **acc. U / RL** |
|---|---|---|---|---|---|---|
| Adult (sex) | 0.5 | −0.117 / −0.070 / −0.187 | −0.188 / 0.000 / −0.188 | 1.00 | 0.190 / 0.188 | 0.852 / 0.852 |
| Adult (sex) | 1 | −0.101 / −0.086 / −0.187 | −0.188 / 0.000 / −0.188 | 1.00 | 0.189 / 0.187 | 0.852 / 0.853 |
| Adult (sex) | 2 | −0.075 / −0.111 / −0.187 | −0.188 / 0.000 / −0.188 | 1.01 | 0.188 / 0.187 | 0.851 / 0.852 |
| Adult (*young*) | 0.5 | −0.130 / −0.070 / −0.201 | −0.201 / 0.000 / −0.201 | 1.00 | 0.192 / 0.189 | 0.849 / 0.850 |
| Adult (*young*) | 1 | −0.116 / −0.085 / −0.200 | −0.201 / 0.000 / −0.201 | 1.00 | 0.191 / 0.189 | 0.848 / 0.849 |
| Adult (*young*) | 2 | −0.088 / −0.112 / −0.200 | −0.202 / 0.000 / −0.202 | 1.01 | 0.190 / 0.191 | 0.849 / 0.849 |
| COMPAS | 0.5 | −0.062 / −0.056 / −0.118 | −0.118 / 0.000 / −0.118 | 1.00 | 0.231 / 0.236 | 0.682 / 0.683 |
| COMPAS | 1 | −0.054 / −0.063 / −0.117 | −0.118 / 0.000 / −0.118 | 1.01 | 0.227 / 0.237 | 0.681 / 0.683 |
| COMPAS | 2 | −0.047 / −0.069 / −0.117 | −0.119 / 0.000 / −0.119 | 1.02 | 0.231 / 0.235 | 0.681 / 0.685 |

**Table S30** Smallest rule coverage per group on test data, $\min_l m_l^G$ and $\min_l m_l^{\neg G}$ (mean and minimum over 10 splits), and the implied expected number of members of the smaller of the two groups in that rule per mini-batch (batch size × group mass × coverage; batch sizes 1024 on Adult and 64 on COMPAS).

| **Dataset** | **Model** | **smallest coverage** $m_l^G$ / $m_l^{\neg G}$ (mean / min over splits) | **expected members per rule and mini-batch** (mean / min) |
|---|---|---|---|
| Adult (sex) | unconstrained | 0.0217 / 0.0442 (0.0097 / 0.0371) | 7.2 / 3.2 |
| Adult (sex) | rule-local, λ=100 | 0.0036 / 0.0409 (0.0002 / 0.0366) | 1.2 / 0.1 |
| Adult (sex) | total, λ=10 | 0.0403 / 0.0472 (0.0296 / 0.0379) | 13.4 / 9.9 |
| Adult (sex) | split-share, λ=10 | 0.0541 / 0.0570 (0.0514 / 0.0503) | 18.0 / 17.1 |
| Adult (*young*) | unconstrained | 0.0258 / 0.0454 (0.0190 / 0.0363) | 8.0 / 5.9 |
| Adult (*young*) | rule-local, λ=100 | 0.0154 / 0.0371 (0.0092 / 0.0242) | 4.8 / 2.9 |
| Adult (*young*) | total, λ=10 | 0.0302 / 0.0357 (0.0274 / 0.0285) | 9.4 / 8.5 |
| Adult (*young*) | split-share, λ=10 | 0.0401 / 0.0456 (0.0239 / 0.0361) | 12.5 / 7.4 |
| COMPAS | unconstrained | 0.0470 / 0.0448 (0.0418 / 0.0393) | 1.4 / 1.2 |
| COMPAS | rule-local, λ=100 | 0.0456 / 0.0418 (0.0358 / 0.0391) | 1.3 / 1.2 |
| COMPAS | total, λ=10 | 0.0472 / 0.0486 (0.0383 / 0.0425) | 1.5 / 1.3 |
| COMPAS | split-share, λ=10 | 0.0532 / 0.0512 (0.0493 / 0.0481) | 1.6 / 1.5 |

**Table S31** Adult without the census sampling weight fnlwgt (FairTSK, test data, means over 10 splits; $\mathcal R$, $\mathcal W$ and the gap at score level).

| **Model** | $\mathcal R$ | $\mathcal W$ | **score-level gap** | **FDP (decisions)** | **Accuracy** |
|---|---|---|---|---|---|
| unconstrained | −0.105 | −0.081 | −0.187 | 0.186 | 0.852 |
| rule-local, λ=30 | −0.187 | −0.001 | −0.188 | 0.191 | 0.852 |
| rule-local, λ=100 | −0.187 | 0.000 | −0.187 | 0.186 | 0.853 |
| total, λ=10 | −0.029 | +0.002 | −0.026 | 0.013 | 0.833 |

**Calibration.** Without a penalty, FairTSK and the DNN are equally well calibrated (ECE 0.010–0.012 on Adult, 0.035–0.038 on COMPAS). The parity penalty worsens calibration within groups for both, as expected when parity is enforced against unequal base rates: on Adult the within-group ECE rises from 0.016–0.019 to 0.066–0.106 at $\lambda_f = 10$, while the overall ECE stays below 0.02 (Table S32).

**Table S32** Calibration and bootstrap variability of the decomposition (test data, means over 10 splits). ECE: expected calibration error (15 bins), overall and within the crisp group and its complement; bootstrap s.d.: over 1,000 test-set resamples for the fixed trained model.

| **Dataset** | **Model** | **Acc.** | **FDP** | **ECE** | **ECE group / rest** | **Brier** | **Bootstrap s.d.: gap / $\mathcal R$ / $\mathcal W$** |
|---|---|---|---|---|---|---|---|
| German (10 splits) | DNN | 0.748 | 0.069 | 0.084 | 0.204 / 0.088 | 0.168 | — |
| German (10 splits) | DNN+FDP, λ=10 | 0.750 | 0.028 | 0.073 | 0.210 / 0.079 | 0.170 | — |
| German (10 splits) | FairTSK, λ=0 | 0.751 | 0.060 | 0.077 | 0.206 / 0.090 | 0.168 | 0.028 / 0.002 / 0.026 |
| German (10 splits) | FairTSK, λ=10 | 0.748 | 0.032 | 0.081 | 0.233 / 0.077 | 0.170 | 0.024 / 0.001 / 0.024 |
| German (10 splits) | FairTSK-rule, λ=100 | 0.734 | 0.036 | 0.086 | 0.207 / 0.088 | 0.176 | 0.019 / 0.014 / 0.006 |
| COMPAS (10 splits) | DNN | 0.683 | 0.235 | 0.038 | 0.048 / 0.053 | 0.206 | — |
| COMPAS (10 splits) | DNN+FDP, λ=10 | 0.658 | 0.171 | 0.086 | 0.097 / 0.082 | 0.223 | — |
| COMPAS (10 splits) | FairTSK, λ=0 | 0.681 | 0.227 | 0.035 | 0.052 / 0.051 | 0.206 | 0.011 / 0.006 / 0.006 |
| COMPAS (10 splits) | FairTSK, λ=10 | 0.660 | 0.177 | 0.089 | 0.097 / 0.090 | 0.224 | 0.005 / 0.002 / 0.004 |
| COMPAS (10 splits) | FairTSK-rule, λ=100 | 0.683 | 0.237 | 0.033 | 0.049 / 0.054 | 0.206 | 0.011 / 0.011 / 0.000 |
| Bank (10 splits) | DNN | 0.893 | 0.024 | 0.010 | 0.074 / 0.010 | 0.083 | — |
| Bank (10 splits) | DNN+FDP, λ=10 | 0.893 | 0.006 | 0.010 | 0.102 / 0.010 | 0.083 | — |
| Bank (10 splits) | FairTSK, λ=0 | 0.894 | 0.022 | 0.012 | 0.073 / 0.012 | 0.083 | 0.004 / 0.001 / 0.003 |
| Bank (10 splits) | FairTSK, λ=10 | 0.893 | 0.004 | 0.011 | 0.101 / 0.012 | 0.084 | 0.003 / 0.001 / 0.003 |
| Bank (10 splits) | FairTSK-rule, λ=100 | 0.893 | 0.024 | 0.010 | 0.080 / 0.010 | 0.083 | 0.004 / 0.004 / 0.001 |
| Adult (10 splits) | DNN | 0.851 | 0.184 | 0.012 | 0.016 / 0.019 | 0.102 | — |
| Adult (10 splits) | DNN+FDP, λ=10 | 0.833 | 0.015 | 0.017 | 0.106 / 0.066 | 0.116 | — |
| Adult (10 splits) | FairTSK, λ=0 | 0.852 | 0.189 | 0.010 | 0.017 / 0.016 | 0.102 | 0.006 / 0.003 / 0.004 |
| Adult (10 splits) | FairTSK, λ=10 | 0.833 | 0.015 | 0.019 | 0.106 / 0.066 | 0.116 | 0.006 / 0.002 / 0.004 |
| Adult (10 splits) | FairTSK-rule, λ=100 | 0.853 | 0.187 | 0.012 | 0.017 / 0.017 | 0.101 | 0.006 / 0.005 / 0.000 |

**Table S33** Theorem 1 decomposition for the fuzzy group *young* on Adult (FairTSK, test data, means over 10 splits; $\mathcal R$, $\mathcal W$ and the gap at score level).

| **Model** | $\mathcal R$ | $\mathcal W$ | **score-level gap** | **FDP (decisions)** | **Accuracy** |
|---|---|---|---|---|---|
| unconstrained | −0.116 | −0.085 | −0.200 | 0.191 | 0.848 |
| rule-local, λ=30 | −0.200 | −0.001 | −0.201 | 0.191 | 0.850 |
| rule-local, λ=100 | −0.201 | 0.000 | −0.201 | 0.189 | 0.849 |
| total, λ=10 | −0.042 | 0.014 | −0.028 | 0.127 | 0.838 |

**Table S34** Plain protocol on real data: FairTSK trained with the log-loss and the rule-local penalty only, 100 epochs, last iterate, no early stopping (test data, means over 10 splits).

| **Dataset** | **Penalty** | $\mathcal R$ | $\mathcal W$ | **score-level gap** | **FDP (decisions)** | **Accuracy** |
|---|---|---|---|---|---|---|
| COMPAS | none | −0.066 | −0.050 | −0.116 | 0.211 | 0.675 |
| COMPAS | rule-local, λ=100 | −0.116 | 0.000 | −0.116 | 0.218 | 0.681 |
| Adult | none | −0.087 | −0.099 | −0.186 | 0.183 | 0.851 |
| Adult | rule-local, λ=100 | −0.183 | 0.000 | −0.183 | 0.177 | 0.853 |

**Table S35** Mixtures of experts instead of fuzzy antecedents (16 experts; linear softmax gate with sigmoid-linear experts, or MLP experts with one hidden layer of 16 ReLU units and top-2 gating; load balancing, sparsity and training protocol of FairTSK; test data, means over splits). Each cell: $\mathcal R$ / $\mathcal W$ (score level) / decision-level FDP / total compensation $C_{RW}$ (Section 6.6 of the main article). Under the rule-local penalty the shift of $\mathcal R$ is significant for both models on Adult, Adult with *young*, COMPAS and Census-KDD (paired Nadeau–Bengio $p \leq 0.013$; results/tables/moe_shift.csv in the code archive). With top-2 gating an expert can receive no members of a group; its group rate is then undefined and set to zero, which changes the split between $\mathcal R$ and $\mathcal W$ for that expert, its shares and the penalty values, but not the sum $\mathcal R + \mathcal W$ (Theorem 1 holds for any value of an undefined rate).

| **Dataset** | **Model** | **unconstrained** | **rule-local, λ=100** | **total, λ=10** | **share, λ=10** | **split-share, λ=10** |
|---|---|---|---|---|---|---|
| German | linear gate | −0.048 / −0.011 / 0.056 / 0.053 | −0.056 / 0.000 / 0.061 / 0.048 | −0.017 / −0.003 / 0.047 / 0.063 | −0.011 / −0.007 / 0.027 / 0.042 | −0.005 / −0.010 / 0.024 / 0.024 |
| German | MLP experts, top-2 | −0.024 / −0.025 / 0.055 / 0.077 | −0.027 / −0.002 / 0.046 / 0.031 | −0.013 / −0.011 / 0.036 / 0.080 | −0.001 / −0.015 / 0.021 / 0.049 | −0.001 / −0.012 / 0.017 / 0.019 |
| Student | linear gate | −0.028 / −0.002 / 0.039 / 0.051 | −0.024 / −0.001 / 0.025 / 0.038 | −0.018 / 0.001 / 0.031 / 0.057 | −0.013 / −0.002 / 0.014 / 0.035 | −0.010 / −0.002 / 0.008 / 0.027 |
| Student | MLP experts, top-2 | −0.014 / −0.013 / 0.020 / 0.082 | 0.002 / 0.000 / 0.017 / 0.024 | 0.001 / −0.012 / 0.028 / 0.086 | −0.005 / −0.003 / 0.007 / 0.047 | −0.006 / 0.004 / 0.005 / 0.030 |
| COMPAS | linear gate | −0.081 / −0.037 / 0.228 / 0.000 | −0.118 / 0.000 / 0.231 / 0.001 | −0.022 / −0.017 / 0.168 / 0.007 | −0.019 / −0.020 / 0.172 / 0.002 | −0.015 / −0.024 / 0.172 / 0.000 |
| COMPAS | MLP experts, top-2 | −0.078 / −0.039 / 0.227 / 0.003 | −0.120 / 0.000 / 0.217 / 0.003 | −0.027 / −0.013 / 0.165 / 0.009 | −0.023 / −0.011 / 0.156 / 0.003 | −0.020 / −0.016 / 0.176 / 0.000 |
| Default | linear gate | 0.012 / 0.006 / 0.021 / 0.014 | 0.019 / 0.000 / 0.025 / 0.013 | 0.009 / 0.002 / 0.018 / 0.016 | 0.007 / 0.005 / 0.016 / 0.007 | 0.005 / 0.008 / 0.016 / 0.002 |
| Default | MLP experts, top-2 | 0.012 / 0.007 / 0.024 / 0.011 | 0.018 / 0.000 / 0.021 / 0.009 | 0.011 / 0.002 / 0.019 / 0.015 | 0.011 / 0.002 / 0.014 / 0.010 | 0.009 / 0.004 / 0.016 / 0.005 |
| Bank | linear gate | 0.019 / 0.014 / 0.020 / 0.012 | 0.034 / 0.000 / 0.025 / 0.009 | 0.006 / 0.002 / 0.004 / 0.025 | 0.006 / 0.004 / 0.004 / 0.012 | 0.005 / 0.005 / 0.005 / 0.001 |
| Bank | MLP experts, top-2 | 0.006 / 0.026 / 0.021 / 0.017 | 0.029 / 0.000 / 0.018 / 0.011 | 0.001 / 0.009 / 0.004 / 0.023 | 0.002 / 0.008 / 0.003 / 0.014 | 0.003 / 0.007 / 0.004 / 0.005 |
| Adult | linear gate | −0.153 / −0.032 / 0.185 / 0.027 | −0.185 / 0.000 / 0.184 / 0.040 | −0.039 / 0.012 / 0.027 / 0.095 | −0.025 / −0.006 / 0.020 / 0.036 | −0.020 / −0.012 / 0.016 / 0.000 |
| Adult | MLP experts, top-2 | −0.102 / −0.083 / 0.184 / 0.029 | −0.188 / 0.000 / 0.185 / 0.020 | −0.030 / 0.003 / 0.018 / 0.124 | −0.024 / −0.012 / 0.030 / 0.054 | −0.013 / −0.021 / 0.028 / 0.003 |
| Diabetes | linear gate | 0.001 / −0.002 / 0.001 / 0.011 | −0.004 / 0.000 / 0.000 / 0.010 | 0.001 / −0.001 / 0.001 / 0.011 | 0.001 / 0.000 / 0.000 / 0.007 | 0.000 / 0.000 / 0.000 / 0.005 |
| Diabetes | MLP experts, top-2 | 0.000 / −0.002 / 0.001 / 0.009 | −0.001 / 0.000 / 0.000 / 0.010 | 0.000 / −0.001 / 0.000 / 0.009 | 0.000 / 0.000 / 0.000 / 0.006 | 0.000 / 0.000 / 0.000 / 0.005 |
| Census-KDD | linear gate | −0.039 / −0.021 / 0.052 / 0.004 | −0.060 / 0.000 / 0.054 / 0.006 | −0.010 / −0.012 / 0.022 / 0.008 | −0.012 / −0.012 / 0.021 / 0.002 | −0.013 / −0.011 / 0.021 / 0.000 |
| Census-KDD | MLP experts, top-2 | −0.015 / −0.039 / 0.044 / 0.004 | −0.054 / −0.001 / 0.053 / 0.005 | −0.008 / −0.015 / 0.021 / 0.007 | −0.007 / −0.016 / 0.019 / 0.004 | −0.009 / −0.015 / 0.019 / 0.001 |
| Adult, *young* | linear gate | −0.173 / −0.026 / 0.191 / 0.026 | −0.198 / −0.001 / 0.189 / 0.044 | −0.024 / −0.004 / 0.120 / 0.149 | −0.002 / −0.033 / 0.129 / 0.066 | −0.018 / −0.016 / 0.126 / 0.001 |
| Adult, *young* | MLP experts, top-2 | −0.124 / −0.076 / 0.193 / 0.014 | −0.195 / −0.001 / 0.186 / 0.033 | −0.011 / −0.016 / 0.134 / 0.122 | −0.006 / −0.032 / 0.121 / 0.056 | −0.015 / −0.026 / 0.116 / 0.002 |

**Table S36** Fit and decomposition of first-order (FairTSK, $\lambda_f = 0$), rule-local (FairTSK-rule, $\lambda = 100$) and zero-order (FairTSK-0, $\lambda_f = 0$) rule bases (test data, means over 10 splits; s.d. of the log-loss at most 0.007). Cons. norm (mean ± s.d.): usage-weighted Euclidean norm of the consequent slopes per standard deviation of each input. $\mathcal R$ / $\mathcal W$ at score level with the midpoint weights of (4); reference ¬G: rates of ¬G in $\mathcal R$ and coverage of G in $\mathcal W$; reference G: the converse. All three sum to the gap.

| **Data** | **Model** | **Log-loss** | **Acc.** | **Cons. norm** | $\mathcal R$ / $\mathcal W$ **midpoint** | $\mathcal R$ / $\mathcal W$ **ref. ¬G** | $\mathcal R$ / $\mathcal W$ **ref. G** |
|---|---|---|---|---|---|---|---|
| Adult | first-order | 0.318 | 0.852 | 1.77 ± 0.07 | −0.101 / −0.086 | −0.112 / −0.076 | −0.090 / −0.097 |
| Adult | rule-local | 0.316 | 0.853 | 1.60 ± 0.11 | −0.188 / 0.000 | −0.188 / 0.000 | −0.188 / 0.000 |
| Adult | zero-order | 0.318 | 0.851 | — | −0.186 / 0.000 | −0.186 / 0.000 | −0.186 / 0.000 |
| COMPAS | first-order | 0.601 | 0.681 | 1.15 ± 0.12 | −0.054 / −0.063 | −0.051 / −0.066 | −0.056 / −0.061 |
| COMPAS | rule-local | 0.600 | 0.683 | 0.28 ± 0.06 | −0.118 / 0.000 | −0.118 / 0.000 | −0.118 / 0.000 |
| COMPAS | zero-order | 0.600 | 0.684 | — | −0.117 / 0.000 | −0.117 / 0.000 | −0.117 / 0.000 |

**Sanity checks.** In the three audited models of Table 4 of the main article, the rule shares sum to the directly computed score-level gap to four decimals, and the bound of Proposition 3 held in all 980 synthetic runs (largest ratio of deviation to bound 0.67). Lemma 1, Proposition 3 and Corollary 2 were also checked numerically on 2,000 random instances without violation. These checks verify the code, not the results.

# S6. Synthetic study: design and alignment of Theorem 2 with training

**Table S37** Runs of the synthetic study of Section 6.4 (seeds 0–6, seven runs per configuration and training mode). Zero-order rule bases have constant consequents, so $\mathcal W = 0$ without a penalty; their excess risk $\hat\varepsilon_0$ bounds $\varepsilon_\Omega$ of Theorem 2. Not included: the 80 alignment runs and the intermediate configurations reported below.

| **Scenario** | **ρ** | **Rule base** | **L** | **Training** | **Runs** |
|---|---|---|---|---|---|
| linear | 0, 0.3, 0.6, 0.9 | first-order, fixed antecedents | 4, 16 | no penalty | 56 |
| linear | 0, 0.3, 0.6, 0.9 | first-order, fixed antecedents | 4, 16 | rule-local penalty (λ = 100) | 56 |
| linear | 0.6 | zero-order, fixed antecedents | 4, 16 | no penalty | 14 |
| linear | 0, 0.3, 0.6, 0.9 | first-order, trainable antecedents | 1, 2, 4, 8, 16, 32 | no penalty | 168 |
| linear | 0, 0.3, 0.6, 0.9 | first-order, trainable antecedents | 1, 2, 4, 8, 16, 32 | rule-local penalty (λ = 100) | 168 |
| linear | 0, 0.3, 0.6, 0.9 | first-order, trainable antecedents | 1, 2, 4, 8, 16, 32 | total penalty (λ = 100) | 168 |
| linear | 0, 0.3, 0.6, 0.9 | zero-order, trainable antecedents | 1, 2, 4, 8, 16, 32 | no penalty | 168 |
| nonlinear | 0.6 | first-order, fixed antecedents | 4, 16 | no penalty | 14 |
| nonlinear | 0.6 | first-order, fixed antecedents | 4, 16 | rule-local penalty (λ = 100) | 14 |
| nonlinear | 0.6 | zero-order, fixed antecedents | 4, 16 | no penalty | 14 |
| nonlinear | 0.6 | first-order, trainable antecedents | 1, 2, 4, 8, 16, 32 | no penalty | 42 |
| nonlinear | 0.6 | first-order, trainable antecedents | 1, 2, 4, 8, 16, 32 | rule-local penalty (λ = 100) | 42 |
| nonlinear | 0.6 | first-order, trainable antecedents | 1, 16 | total penalty (λ = 100) | 14 |
| nonlinear | 0.6 | zero-order, trainable antecedents | 1, 2, 4, 8, 16, 32 | no penalty | 42 |
| **Total** | | | | | **980** |

**Table S38** Synthetic configurations with zero-order excess risk between the design points of Section 6.4 ($\rho = 0.6$, mean ± s.d. over 5 seeds, rule-local penalty $\lambda = 100$). Centres frozen: Gaussian centres fixed at their k-means++ initialisation, widths, feature gates and consequents trained; frozen: centres, widths and gates fixed. $\hat\varepsilon_0$: excess risk of a zero-order rule base with the same $L$ and antecedent mode; retained gap = $\Delta_\lambda/\Delta_0$ at score level.

| **Scenario** | **Antecedents** | $L$ | $\hat\varepsilon_0$ (nats) | **Retained gap** | $\mathcal W$ **after penalty** | **Accuracy: none / rule-local** |
|---|---|---|---|---|---|---|
| Linear | trainable | 3 | 0.001 ± 0.000 | 1.01 ± 0.01 | 0.000 | 0.787 / 0.787 |
| Linear | centres frozen | 4 | 0.029 ± 0.026 | 0.93 ± 0.12 | 0.000 | 0.787 / 0.777 |
| Linear | centres frozen | 16 | 0.005 ± 0.002 | 1.00 ± 0.01 | 0.000 | 0.786 / 0.784 |
| Linear | frozen | 32 | 0.129 ± 0.013 | 0.34 ± 0.03 | −0.003 | 0.787 / 0.753 |
| Linear | frozen | 64 | 0.132 ± 0.008 | 0.32 ± 0.02 | −0.004 | 0.787 / 0.753 |
| Linear | frozen | 128 | 0.131 ± 0.006 | 0.32 ± 0.02 | −0.004 | 0.787 / 0.751 |
| Nonlinear | trainable | 3 | 0.061 ± 0.001 | 0.88 ± 0.14 | −0.002 | 0.805 / 0.776 |
| Nonlinear | centres frozen | 4 | 0.125 ± 0.030 | 0.88 ± 0.13 | −0.001 | 0.800 / 0.750 |
| Nonlinear | centres frozen | 16 | 0.031 ± 0.008 | 0.97 ± 0.03 | 0.000 | 0.810 / 0.798 |
| Nonlinear | frozen | 32 | 0.220 ± 0.005 | 0.54 ± 0.04 | −0.002 | 0.783 / 0.699 |
| Nonlinear | frozen | 64 | 0.221 ± 0.003 | 0.52 ± 0.02 | −0.002 | 0.783 / 0.695 |
| Nonlinear | frozen | 128 | 0.221 ± 0.001 | 0.51 ± 0.01 | −0.002 | 0.782 / 0.696 |

**Table S39** Synthetic study, linear scenario: dependence on $\rho$, the share of group information in the inputs (mean ± s.d. over 7 seeds; $\rho = 0$ is omitted because the unconstrained gap is then near zero and the ratio is undefined).

| $\rho$ | **Antecedents** | $L$ | $\Delta_0$ | **Retained, rule-local** $\lambda=100$ | **Retained, total** $\lambda=100$ | $|\mathcal W|$ **after rule-local** |
|---|---|---|---|---|---|---|
| 0.3 | trainable | 1 | −0.107 | 0.07 ± 0.02 | 0.07 ± 0.02 | 0.0077 |
| 0.3 | trainable | 2 | −0.107 | 1.01 ± 0.01 | 0.08 ± 0.03 | 0.0000 |
| 0.3 | trainable | 4 | −0.108 | 1.00 ± 0.03 | 0.09 ± 0.03 | 0.0001 |
| 0.3 | trainable | 8 | −0.108 | 0.99 ± 0.02 | 0.08 ± 0.03 | 0.0000 |
| 0.3 | trainable | 16 | −0.108 | 0.99 ± 0.01 | 0.07 ± 0.02 | 0.0000 |
| 0.3 | trainable | 32 | −0.108 | 1.00 ± 0.01 | 0.08 ± 0.03 | 0.0000 |
| 0.3 | fixed | 4 | −0.106 | 0.29 ± 0.09 | — | 0.0064 |
| 0.3 | fixed | 16 | −0.106 | 0.34 ± 0.08 | — | 0.0055 |
| 0.6 | trainable | 1 | −0.216 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.0029 |
| 0.6 | trainable | 2 | −0.218 | 1.01 ± 0.01 | 0.00 ± 0.02 | 0.0000 |
| 0.6 | trainable | 4 | −0.218 | 1.01 ± 0.01 | 0.02 ± 0.02 | 0.0000 |
| 0.6 | trainable | 8 | −0.217 | 1.00 ± 0.02 | 0.01 ± 0.01 | 0.0000 |
| 0.6 | trainable | 16 | −0.216 | 1.01 ± 0.01 | 0.01 ± 0.01 | 0.0000 |
| 0.6 | trainable | 32 | −0.217 | 1.00 ± 0.01 | 0.01 ± 0.01 | 0.0000 |
| 0.6 | fixed | 4 | −0.215 | 0.22 ± 0.05 | — | 0.0034 |
| 0.6 | fixed | 16 | −0.214 | 0.31 ± 0.06 | — | 0.0032 |
| 0.9 | trainable | 1 | −0.317 | 0.01 ± 0.01 | 0.01 ± 0.01 | 0.0039 |
| 0.9 | trainable | 2 | −0.320 | 1.01 ± 0.02 | 0.01 ± 0.01 | 0.0000 |
| 0.9 | trainable | 4 | −0.317 | 1.01 ± 0.02 | 0.01 ± 0.01 | 0.0001 |
| 0.9 | trainable | 8 | −0.319 | 1.00 ± 0.02 | 0.01 ± 0.01 | 0.0000 |
| 0.9 | trainable | 16 | −0.318 | 1.00 ± 0.01 | 0.01 ± 0.01 | 0.0000 |
| 0.9 | trainable | 32 | −0.319 | 1.00 ± 0.02 | 0.01 ± 0.01 | 0.0000 |
| 0.9 | fixed | 4 | −0.316 | 0.31 ± 0.04 | — | 0.0029 |
| 0.9 | fixed | 16 | −0.316 | 0.33 ± 0.03 | — | 0.0022 |

**Table S40** Synthetic data ($\rho = 0.6$, trainable antecedents, rule-local penalty $\lambda = 100$, mean over 5 seeds). "Plain": log-loss and rule-local penalty only, 100 epochs, last iterate; "regularised": objective (3) with early stopping. $\Psi(f')$ and $\delta$: regulariser value of the zero-order reference and optimisation gap of Corollary 3 (both in nats), with $\Omega(f') = 0$ as Lemma 1(b) requires; certificate: the bound of Corollary 3 on $|\Delta_G(\hat f) - \Delta_G(\eta)|$. The certificate is computed with $\delta$ measured after training, so it cannot fail; the table is an accounting of how much of it the regulariser and the optimisation gap use. The largest ratio of deviation to certificate was 0.21.

| **Scenario** | $L$ | **Protocol** | **Retained score gap** | **Retained decision gap** | $\Psi(f')$ | $\delta$ | **Certificate** | **Deviation** |
|---|---|---|---|---|---|---|---|---|
| linear | 2 | plain | 0.99 ± 0.01 | 0.99 | 0.0000 | −0.0001 | 0.042 | 0.0057 |
| linear | 4 | plain | 0.99 ± 0.01 | 0.99 | 0.0000 | +0.0001 | 0.049 | 0.0057 |
| linear | 8 | plain | 0.99 ± 0.01 | 0.99 | 0.0000 | +0.0004 | 0.063 | 0.0047 |
| linear | 16 | plain | 0.99 ± 0.01 | 0.99 | 0.0000 | +0.0002 | 0.071 | 0.0046 |
| linear | 2 | regularised | 1.01 ± 0.01 | 1.00 | 0.0039 | 0.0000 | 0.105 | 0.0017 |
| linear | 4 | regularised | 1.01 ± 0.01 | 1.01 | 0.0066 | −0.0013 | 0.126 | 0.0031 |
| linear | 8 | regularised | 1.00 ± 0.01 | 0.99 | 0.0060 | −0.0008 | 0.126 | 0.0022 |
| linear | 16 | regularised | 1.01 ± 0.02 | 1.01 | 0.0040 | −0.0002 | 0.113 | 0.0024 |
| nonlinear | 2 | plain | 0.66 ± 0.19 | 0.86 | 0.0000 | −0.0345 | 0.606 | 0.0694 |
| nonlinear | 4 | plain | 0.99 ± 0.01 | 1.00 | 0.0000 | −0.0075 | 0.202 | 0.0034 |
| nonlinear | 8 | plain | 0.99 ± 0.02 | 1.00 | 0.0000 | +0.0024 | 0.155 | 0.0037 |
| nonlinear | 16 | plain | 1.00 ± 0.02 | 1.02 | 0.0000 | +0.0006 | 0.117 | 0.0030 |
| nonlinear | 2 | regularised | 0.59 ± 0.24 | 0.82 | 0.0055 | −0.0152 | 0.642 | 0.0833 |
| nonlinear | 4 | regularised | 0.98 ± 0.02 | 1.02 | 0.0127 | +0.0015 | 0.323 | 0.0087 |
| nonlinear | 8 | regularised | 1.01 ± 0.02 | 1.00 | 0.0072 | −0.0015 | 0.181 | 0.0033 |
| nonlinear | 16 | regularised | 1.01 ± 0.01 | 1.00 | 0.0060 | +0.0003 | 0.176 | 0.0023 |

**Table S41** What Corollary 3 guarantees for the runs of Table S40. Certificate as in Table S40 (mean over seeds); guaranteed gap and guaranteed routing: minimum–maximum over the seeds of the per-run lower bounds $[|\Delta_G(\eta)| - \text{certificate}]_+$ on $|\Delta_G(\hat f)|$ and $[|\Delta_G(\eta)| - \text{certificate} - \sqrt{\tilde\varepsilon/\lambda}]_+$ on $|\mathcal R(\hat f)|$ (Corollary 3 with Theorem 2(ii) and (iv)); 0 means that the bound is vacuous. Observed $\mathcal R$: routing term after training, mean over seeds ($|\Delta_G(\eta)| = 0.22$ in the linear and 0.20 in the nonlinear scenario).

| **Scenario** | $L$ | **Protocol** | **Certificate** | **Guaranteed gap** | **Guaranteed routing** | **Observed** $\mathcal R$ |
|---|---|---|---|---|---|---|
| linear | 2 | plain | 0.042 | 0.160–0.195 | 0.156–0.194 | −0.216 |
| linear | 4 | plain | 0.049 | 0.157–0.191 | 0.153–0.189 | −0.217 |
| linear | 8 | plain | 0.063 | 0.138–0.176 | 0.133–0.173 | −0.216 |
| linear | 16 | plain | 0.071 | 0.129–0.165 | 0.124–0.162 | −0.216 |
| linear | 2 | regularised | 0.105 | 0.113–0.117 | 0.106–0.110 | −0.220 |
| linear | 4 | regularised | 0.126 | 0.064–0.112 | 0.054–0.105 | −0.219 |
| linear | 8 | regularised | 0.126 | 0.070–0.113 | 0.061–0.107 | −0.218 |
| linear | 16 | regularised | 0.113 | 0.094–0.116 | 0.086–0.109 | −0.218 |
| nonlinear | 2 | plain | 0.606 | 0 (vacuous) | 0 (vacuous) | −0.125 |
| nonlinear | 4 | plain | 0.202 | 0.000–0.031 | 0.000–0.020 | −0.195 |
| nonlinear | 8 | plain | 0.155 | 0.000–0.105 | 0.000–0.099 | −0.194 |
| nonlinear | 16 | plain | 0.117 | 0.032–0.112 | 0.021–0.107 | −0.196 |
| nonlinear | 2 | regularised | 0.642 | 0 (vacuous) | 0 (vacuous) | −0.113 |
| nonlinear | 4 | regularised | 0.323 | 0 (vacuous) | 0 (vacuous) | −0.188 |
| nonlinear | 8 | regularised | 0.181 | 0.012–0.028 | 0.000–0.017 | −0.195 |
| nonlinear | 16 | regularised | 0.176 | 0.000–0.039 | 0.000–0.029 | −0.195 |

**Table S42** Decision-level bound of Proposition 6 for the rule-local runs of Table S40 (threshold 0.5; test data regenerated with the seeds of the runs). Deviation: $|\Delta_G(d_{0.5}(\hat f)) - \Delta_G(d_{0.5}(\eta))|$, mean and maximum over seeds; bound: the right-hand side of Proposition 6 with the measured excess risk, minimised over $a$ (mean over seeds); margin term: $P_G(|\eta - 0.5| < a) + P_{\neg G}(|\eta - 0.5| < a)$ at that $a$; share within $a$: fraction of the population with $|\eta - 0.5| < a$. The bound holds in every run but is not informative.

| **Scenario** | $L$ | **Protocol** | **Bayes decision gap** | **deviation (mean / max)** | **bound** | **optimal** $a$ | **margin term** | **share within** $a$ |
|---|---|---|---|---|---|---|---|---|
| linear | 2 | plain | −0.276 | 0.006 / 0.011 | 0.463 | 0.111 | 0.300 | 0.17 |
| linear | 4 | plain | −0.276 | 0.006 / 0.012 | 0.515 | 0.124 | 0.335 | 0.19 |
| linear | 8 | plain | −0.276 | 0.007 / 0.015 | 0.608 | 0.148 | 0.405 | 0.23 |
| linear | 16 | plain | −0.276 | 0.006 / 0.012 | 0.667 | 0.159 | 0.434 | 0.24 |
| linear | 2 | regularised | −0.276 | 0.003 / 0.005 | 0.404 | 0.101 | 0.271 | 0.15 |
| linear | 4 | regularised | −0.276 | 0.004 / 0.006 | 0.538 | 0.131 | 0.354 | 0.20 |
| linear | 8 | regularised | −0.276 | 0.004 / 0.008 | 0.563 | 0.135 | 0.369 | 0.21 |
| linear | 16 | regularised | −0.276 | 0.002 / 0.004 | 0.573 | 0.140 | 0.381 | 0.21 |
| nonlinear | 2 | plain | −0.238 | 0.069 / 0.099 | 3.512 | 0.465 | 1.546 | 0.81 |
| nonlinear | 4 | plain | −0.238 | 0.007 / 0.014 | 1.299 | 0.307 | 0.796 | 0.43 |
| nonlinear | 8 | plain | −0.238 | 0.007 / 0.018 | 1.057 | 0.261 | 0.661 | 0.35 |
| nonlinear | 16 | plain | −0.238 | 0.006 / 0.013 | 0.863 | 0.222 | 0.544 | 0.29 |
| nonlinear | 2 | regularised | −0.238 | 0.081 / 0.121 | 3.617 | 0.466 | 1.556 | 0.81 |
| nonlinear | 4 | regularised | −0.238 | 0.007 / 0.013 | 1.581 | 0.349 | 0.940 | 0.50 |
| nonlinear | 8 | regularised | −0.238 | 0.003 / 0.006 | 0.917 | 0.236 | 0.583 | 0.31 |
| nonlinear | 16 | regularised | −0.238 | 0.003 / 0.004 | 0.856 | 0.224 | 0.549 | 0.30 |

# S7. Compensation under the total, share and split-share penalties

**Table S43** Compensation with the centring of Section 4.4 ($c = \mathbb E[f]$) and the convention-free $C_{\min} = \min_c \sum_l |s_l(c)| - |\Delta_G|$, FairTSK on Adult (sex) and Adult with *young*, $\lambda \in \{3, 10, 30\}$ (test data, means over 10 splits; the models are those of Table S44, retrained with the same seeds, which reproduces their $C$ to $10^{-7}$).

| **Dataset** | **Penalty** | **λ** | **abs. score-level gap** | $C$**, centred at** $\mathbb{E}[f]$ | $C_{\min}$ | $\mathbb{E}[f]$ | **minimising** $c$ |
|---|---|---|---|---|---|---|---|
| Adult | share | 3 | 0.070 | 0.000 | 0.000 | 0.233 | 0.201 |
| Adult | share | 10 | 0.029 | 0.000 | 0.000 | 0.235 | 0.204 |
| Adult | share | 30 | 0.012 | 0.000 | 0.000 | 0.237 | 0.235 |
| Adult | total | 3 | 0.067 | 0.015 | 0.008 | 0.234 | 0.371 |
| Adult | total | 10 | 0.027 | 0.043 | 0.028 | 0.238 | 0.421 |
| Adult | total | 30 | 0.012 | 0.019 | 0.017 | 0.236 | 0.296 |
| Adult, *young* | share | 3 | 0.088 | 0.000 | 0.000 | 0.244 | 0.302 |
| Adult, *young* | share | 10 | 0.030 | 0.000 | 0.000 | 0.260 | 0.276 |
| Adult, *young* | share | 30 | 0.011 | 0.000 | 0.000 | 0.261 | 0.284 |
| Adult, *young* | total | 3 | 0.082 | 0.074 | 0.023 | 0.248 | 0.617 |
| Adult, *young* | total | 10 | 0.028 | 0.116 | 0.063 | 0.261 | 0.516 |
| Adult, *young* | total | 30 | 0.010 | 0.125 | 0.057 | 0.265 | 0.533 |

**Table S44** FairTSK with the total penalty $\lambda\Delta_G^2$ (T), the share penalty $\lambda\Omega_S$ (S) and the split-share penalty $\lambda\Omega_{RW}$ (RW) at each grid value (test data, means over splits). $C_{RW}$: total compensation (7); $C$ S: compensation between rules (7) under the share penalty; $E$ S: $|\mathcal R| + |\mathcal W| - |\Delta_G|$, the compensation between the routing and the within-rule term, under the share penalty; gap: absolute score-level gap. $p$: paired Nadeau–Bengio test over splits, total minus split-share; not adjusted for multiplicity.

| **Dataset** | **λ** | $C_{RW}$ **T** | $C_{RW}$ **S** | $C$ **S** | $E$ **S** | $C_{RW}$ **RW** ($p$) | **gap T** | **gap S** | **gap RW** | **acc T** | **acc RW** ($p$) | **FDP T** | **FDP RW** ($p$) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| German | 1 | 0.005 | 0.005 | 0.002 | 0.001 | 0.005 (0.766) | 0.038 | 0.038 | 0.038 | 0.750 | 0.750 (0.866) | 0.053 | 0.054 (0.828) |
| German | 3 | 0.003 | 0.003 | 0.000 | 0.000 | 0.005 (0.758) | 0.028 | 0.028 | 0.028 | 0.752 | 0.753 (0.795) | 0.034 | 0.038 (0.606) |
| German | 10 | 0.005 | 0.003 | 0.001 | 0.000 | 0.000 (0.522) | 0.021 | 0.021 | 0.021 | 0.749 | 0.747 (0.817) | 0.032 | 0.027 (0.645) |
| German | 30 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (0.356) | 0.015 | 0.015 | 0.015 | 0.736 | 0.737 (0.489) | 0.036 | 0.037 (0.640) |
| German | 100 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (0.032) | 0.010 | 0.010 | 0.010 | 0.709 | 0.709 (0.642) | 0.014 | 0.015 (0.642) |
| Student | 1 | 0.018 | 0.017 | 0.013 | 0.003 | 0.016 (0.453) | 0.022 | 0.022 | 0.023 | 0.855 | 0.853 (0.370) | 0.042 | 0.039 (0.800) |
| Student | 3 | 0.021 | 0.014 | 0.011 | 0.002 | 0.013 (0.329) | 0.019 | 0.019 | 0.019 | 0.855 | 0.856 (0.709) | 0.040 | 0.041 (0.798) |
| Student | 10 | 0.015 | 0.010 | 0.008 | 0.001 | 0.007 (0.262) | 0.016 | 0.016 | 0.017 | 0.852 | 0.852 (1.000) | 0.030 | 0.034 (0.720) |
| Student | 30 | 0.008 | 0.003 | 0.003 | 0.000 | 0.002 (0.365) | 0.014 | 0.014 | 0.015 | 0.851 | 0.851 (1.000) | 0.024 | 0.029 (0.636) |
| Student | 100 | 0.001 | 0.000 | 0.000 | 0.000 | 0.000 (0.523) | 0.011 | 0.011 | 0.011 | 0.846 | 0.846 (1.000) | 0.003 | 0.003 (1.000) |
| COMPAS | 1 | 0.003 | 0.000 | 0.000 | 0.000 | 0.000 (0.102) | 0.099 | 0.099 | 0.101 | 0.678 | 0.677 (0.852) | 0.220 | 0.222 (0.710) |
| COMPAS | 3 | 0.006 | 0.000 | 0.000 | 0.000 | 0.000 (0.022) | 0.075 | 0.075 | 0.075 | 0.675 | 0.676 (0.817) | 0.208 | 0.210 (0.773) |
| COMPAS | 10 | 0.016 | 0.002 | 0.000 | 0.000 | 0.000 (0.014) | 0.038 | 0.039 | 0.039 | 0.660 | 0.659 (0.897) | 0.177 | 0.178 (0.905) |
| COMPAS | 30 | 0.017 | 0.001 | 0.000 | 0.000 | 0.000 (0.005) | 0.017 | 0.017 | 0.017 | 0.633 | 0.617 (0.160) | 0.125 | 0.110 (0.481) |
| COMPAS | 100 | 0.011 | 0.000 | 0.000 | 0.000 | 0.000 (0.015) | 0.006 | 0.005 | 0.005 | 0.565 | 0.561 (0.643) | 0.020 | 0.017 (0.777) |
| Default | 1 | 0.009 | 0.006 | 0.002 | 0.000 | 0.004 (< 0.001) | 0.017 | 0.018 | 0.018 | 0.819 | 0.819 (0.810) | 0.020 | 0.020 (0.848) |
| Default | 3 | 0.009 | 0.005 | 0.001 | 0.000 | 0.002 (< 0.001) | 0.016 | 0.016 | 0.015 | 0.819 | 0.819 (0.932) | 0.019 | 0.017 (0.649) |
| Default | 10 | 0.013 | 0.005 | 0.000 | 0.000 | 0.000 (< 0.001) | 0.012 | 0.012 | 0.013 | 0.819 | 0.819 (0.715) | 0.018 | 0.016 (0.552) |
| Default | 30 | 0.014 | 0.003 | 0.000 | 0.000 | 0.001 (< 0.001) | 0.008 | 0.009 | 0.009 | 0.819 | 0.818 (0.948) | 0.012 | 0.013 (0.733) |
| Default | 100 | 0.017 | 0.004 | 0.001 | 0.001 | 0.001 (< 0.001) | 0.004 | 0.005 | 0.005 | 0.803 | 0.800 (0.159) | 0.005 | 0.003 (0.423) |
| Bank | 1 | 0.006 | 0.004 | 0.000 | 0.000 | 0.001 (0.006) | 0.025 | 0.026 | 0.026 | 0.894 | 0.893 (0.670) | 0.012 | 0.012 (0.994) |
| Bank | 3 | 0.009 | 0.005 | 0.000 | 0.000 | 0.000 (0.002) | 0.017 | 0.018 | 0.019 | 0.894 | 0.893 (0.804) | 0.005 | 0.006 (0.548) |
| Bank | 10 | 0.013 | 0.007 | 0.000 | 0.000 | 0.001 (< 0.001) | 0.009 | 0.010 | 0.010 | 0.893 | 0.893 (0.693) | 0.004 | 0.004 (0.924) |
| Bank | 30 | 0.014 | 0.008 | 0.001 | 0.002 | 0.001 (0.001) | 0.004 | 0.005 | 0.005 | 0.892 | 0.893 (0.677) | 0.005 | 0.004 (0.277) |
| Bank | 100 | 0.009 | 0.003 | 0.001 | 0.001 | 0.001 (0.002) | 0.002 | 0.003 | 0.003 | 0.892 | 0.892 (0.796) | 0.006 | 0.003 (0.092) |
| Adult | 1 | 0.015 | 0.013 | 0.000 | 0.000 | 0.000 (0.094) | 0.120 | 0.121 | 0.120 | 0.848 | 0.848 (0.765) | 0.106 | 0.106 (0.853) |
| Adult | 3 | 0.030 | 0.022 | 0.000 | 0.000 | 0.000 (0.001) | 0.067 | 0.070 | 0.070 | 0.841 | 0.841 (0.446) | 0.052 | 0.051 (0.968) |
| Adult | 10 | 0.064 | 0.038 | 0.000 | 0.009 | 0.000 (0.002) | 0.027 | 0.029 | 0.029 | 0.833 | 0.832 (0.944) | 0.015 | 0.012 (0.537) |
| Adult | 30 | 0.030 | 0.008 | 0.000 | 0.001 | 0.001 (0.002) | 0.012 | 0.012 | 0.012 | 0.826 | 0.827 (0.281) | 0.011 | 0.009 (0.491) |
| Adult | 100 | 0.014 | 0.004 | 0.000 | 0.000 | 0.000 (0.017) | 0.007 | 0.008 | 0.008 | 0.824 | 0.823 (0.598) | 0.013 | 0.014 (0.833) |
| Diabetes | 1 | 0.006 | 0.004 | 0.003 | 0.000 | 0.004 (0.178) | 0.001 | 0.001 | 0.001 | 0.889 | 0.889 (0.763) | 0.001 | 0.001 (0.926) |
| Diabetes | 3 | 0.006 | 0.004 | 0.002 | 0.000 | 0.003 (0.115) | 0.001 | 0.001 | 0.001 | 0.889 | 0.889 (0.410) | 0.001 | 0.001 (0.362) |
| Diabetes | 10 | 0.005 | 0.003 | 0.002 | 0.000 | 0.002 (0.043) | 0.001 | 0.001 | 0.001 | 0.889 | 0.889 (0.914) | 0.001 | 0.001 (0.586) |
| Diabetes | 30 | 0.005 | 0.003 | 0.001 | 0.001 | 0.001 (0.035) | 0.001 | 0.002 | 0.002 | 0.889 | 0.890 (0.251) | 0.001 | 0.000 (0.457) |
| Diabetes | 100 | 0.003 | 0.001 | 0.001 | 0.000 | 0.000 (0.080) | 0.002 | 0.002 | 0.001 | 0.890 | 0.890 (0.858) | 0.000 | 0.000 (0.676) |
| Census-KDD | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (0.208) | 0.051 | 0.051 | 0.051 | 0.953 | 0.953 (0.343) | 0.042 | 0.042 (0.873) |
| Census-KDD | 3 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 (0.364) | 0.040 | 0.040 | 0.040 | 0.952 | 0.952 (0.529) | 0.034 | 0.034 (0.718) |
| Census-KDD | 10 | 0.004 | 0.003 | 0.000 | 0.003 | 0.000 (0.248) | 0.023 | 0.023 | 0.023 | 0.950 | 0.950 (0.944) | 0.022 | 0.022 (0.670) |
| Census-KDD | 30 | 0.004 | 0.002 | 0.000 | 0.001 | 0.000 (0.110) | 0.009 | 0.009 | 0.009 | 0.949 | 0.949 (0.880) | 0.015 | 0.016 (0.300) |
| Census-KDD | 100 | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 (0.003) | 0.004 | 0.004 | 0.004 | 0.947 | 0.947 (0.955) | 0.011 | 0.012 (0.209) |
| Adult, *young* | 1 | 0.001 | 0.001 | 0.000 | 0.000 | 0.000 (0.305) | 0.170 | 0.170 | 0.170 | 0.848 | 0.848 (0.983) | 0.164 | 0.163 (0.672) |
| Adult, *young* | 3 | 0.090 | 0.056 | 0.000 | 0.000 | 0.000 (< 0.001) | 0.082 | 0.088 | 0.091 | 0.845 | 0.843 (0.054) | 0.149 | 0.142 (0.046) |
| Adult, *young* | 10 | 0.161 | 0.060 | 0.000 | 0.006 | 0.000 (< 0.001) | 0.028 | 0.030 | 0.032 | 0.838 | 0.836 (0.148) | 0.127 | 0.119 (0.072) |
| Adult, *young* | 30 | 0.159 | 0.051 | 0.000 | 0.014 | 0.001 (< 0.001) | 0.010 | 0.011 | 0.010 | 0.835 | 0.821 (0.016) | 0.116 | 0.086 (0.014) |
| Adult, *young* | 100 | 0.065 | 0.001 | 0.000 | 0.000 | 0.000 (0.118) | 0.005 | 0.005 | 0.005 | 0.819 | 0.806 (0.151) | 0.087 | 0.059 (0.157) |

**Table S45** Split-share minus total penalty on FairTSK, per dataset (test data; the operating point at $\epsilon = 0.05$ as in Table 5 of the main article): mean paired difference over splits with its Nadeau–Bengio corrected 95% confidence interval for the HV of the test front, the HV of the validation-selected front, accuracy and decision-level FDP at the operating point; rel.: difference in test-front HV divided by the HV of the total penalty. No margin was fixed in advance, so the intervals state which differences the data do and do not exclude; they are not tests of equivalence or non-inferiority.

**Table S46** Subgroup disparity on a partition that the model did not learn: 16 k-means cells fitted on the training inputs of each split. Subgroup mean: mean over cells of the absolute decision-level gap in the cell, weighted by the cell's share of the test data; subgroup max: largest product of a cell's share and its absolute gap, a cell-wise analogue of the subgroup unfairness of Kearns et al. (2018), which compares a subgroup's rate with the overall rate. $C_{RW}$ as in Section 6.6. T − RW: paired difference, total minus split-share penalty, with the Nadeau–Bengio corrected $p$ (not adjusted for multiplicity). Test data, means over 10 splits.

| **Dataset** | **Penalty (λ)** | **acc.** | **FDP** | **$C_{RW}$** | **subgroup mean** | **subgroup max** |
|---|---|---|---|---|---|---|
| Adult (sex) | none | 0.852 | 0.189 | 0.013 | 0.057 | 0.0170 |
| Adult (sex) | rule-local (100) | 0.853 | 0.187 | 0.065 | 0.056 | 0.0168 |
| Adult (sex) | total (10) | 0.833 | 0.015 | 0.064 | 0.233 | 0.0793 |
| Adult (sex) | split-share (10) | 0.832 | 0.012 | 0.000 | 0.234 | 0.0781 |
| Adult (sex) | total (30) | 0.826 | 0.011 | 0.030 | 0.245 | 0.0794 |
| Adult (sex) | split-share (30) | 0.827 | 0.009 | 0.001 | 0.248 | 0.0793 |
| | T − RW (10) | | +0.003 [−0.008, +0.015] (0.537) | | −0.001 [−0.013, +0.011] (0.862) | +0.0012 [−0.0026, +0.0049] (0.499) |
| | T − RW (30) | | +0.002 [−0.004, +0.008] (0.491) | | −0.003 [−0.014, +0.007] (0.512) | +0.0002 [−0.0043, +0.0047] (0.931) |
| Adult (*young*) | none | 0.848 | 0.191 | 0.003 | 0.055 | 0.0132 |
| Adult (*young*) | rule-local (100) | 0.849 | 0.189 | 0.053 | 0.055 | 0.0121 |
| Adult (*young*) | total (10) | 0.838 | 0.127 | 0.161 | 0.040 | 0.0093 |
| Adult (*young*) | split-share (10) | 0.836 | 0.119 | 0.000 | 0.032 | 0.0080 |
| Adult (*young*) | total (30) | 0.835 | 0.116 | 0.159 | 0.041 | 0.0090 |
| Adult (*young*) | split-share (30) | 0.821 | 0.086 | 0.001 | 0.036 | 0.0095 |
| | T − RW (10) | | +0.008 [−0.001, +0.016] (0.072) | | +0.008 [0.000, +0.017] (0.056) | +0.0013 [−0.0014, +0.0041] (0.305) |
| | T − RW (30) | | +0.030 [+0.008, +0.052] (0.014) | | +0.005 [−0.010, +0.019] (0.475) | −0.0004 [−0.0073, +0.0064] (0.891) |
| COMPAS | none | 0.681 | 0.227 | 0.001 | 0.067 | 0.0205 |
| COMPAS | rule-local (100) | 0.683 | 0.237 | 0.002 | 0.071 | 0.0262 |
| COMPAS | total (10) | 0.660 | 0.177 | 0.016 | 0.062 | 0.0162 |
| COMPAS | split-share (10) | 0.659 | 0.178 | 0.000 | 0.052 | 0.0151 |
| COMPAS | total (30) | 0.633 | 0.125 | 0.017 | 0.049 | 0.0134 |
| COMPAS | split-share (30) | 0.617 | 0.110 | 0.000 | 0.036 | 0.0134 |
| | T − RW (10) | | −0.001 [−0.023, +0.020] (0.905) | | +0.010 [−0.004, +0.024] (0.159) | +0.0011 [−0.0046, +0.0067] (0.677) |
| | T − RW (30) | | +0.015 [−0.030, +0.060] (0.481) | | +0.013 [−0.011, +0.037] (0.252) | 0.0000 [−0.0102, +0.0102] (0.999) |

**Table S47** Within-cell decision-level gap (cell-weighted mean of the absolute gap between $G$ and $\neg G$) on k-means partitions with 8–64 cells fitted on training inputs and on predefined intersectional subgroups (Adult with sex: race, White or not, × age band ≤ 30, 31–50, > 50; Adult with *young*: sex × race; COMPAS: sex × age band < 25, 25–45, > 45), for the unconstrained model (U) and the total (T) and split-share (RW) penalties. T − RW: paired difference with Nadeau–Bengio 95% interval and $p$, not adjusted for multiplicity. Test data, 10 splits.

| **Dataset** | **Partition** | **U** | **T10 / RW10** | **T − RW, λ=10** [95% CI] ($p$) | **T30 / RW30** | **T − RW, λ=30** [95% CI] ($p$) |
|---|---|---|---|---|---|---|
| Adult (sex) | k-means, 8 | 0.124 | 0.165 / 0.162 | +0.003 [−0.005, +0.011] (0.413) | 0.166 / 0.166 | 0.000 [−0.010, +0.011] (0.946) |
| Adult (sex) | k-means, 16 | 0.057 | 0.233 / 0.234 | −0.001 [−0.013, +0.011] (0.862) | 0.245 / 0.248 | −0.003 [−0.014, +0.007] (0.512) |
| Adult (sex) | k-means, 32 | 0.072 | 0.189 / 0.191 | −0.002 [−0.014, +0.010] (0.745) | 0.203 / 0.205 | −0.002 [−0.012, +0.008] (0.602) |
| Adult (sex) | k-means, 64 | 0.078 | 0.185 / 0.187 | −0.001 [−0.025, +0.022] (0.896) | 0.197 / 0.202 | −0.005 [−0.018, +0.008] (0.380) |
| Adult (sex) | intersectional | 0.165 | 0.029 / 0.031 | −0.002 [−0.009, +0.005] (0.502) | 0.038 / 0.039 | −0.001 [−0.008, +0.006] (0.866) |
| Adult (*young*) | k-means, 8 | 0.110 | 0.082 / 0.064 | +0.018 [+0.003, +0.032] (0.021) | 0.079 / 0.044 | +0.036 [−0.004, +0.075] (0.071) |
| Adult (*young*) | k-means, 16 | 0.055 | 0.040 / 0.032 | +0.008 [0.000, +0.017] (0.056) | 0.041 / 0.036 | +0.005 [−0.010, +0.019] (0.475) |
| Adult (*young*) | k-means, 32 | 0.043 | 0.035 / 0.030 | +0.005 [+0.001, +0.010] (0.031) | 0.036 / 0.032 | +0.004 [−0.003, +0.010] (0.213) |
| Adult (*young*) | k-means, 64 | 0.041 | 0.035 / 0.035 | +0.001 [−0.005, +0.007] (0.820) | 0.036 / 0.035 | +0.001 [−0.006, +0.009] (0.710) |
| Adult (*young*) | intersectional | 0.179 | 0.120 / 0.113 | +0.008 [0.000, +0.015] (0.048) | 0.110 / 0.083 | +0.027 [+0.006, +0.048] (0.016) |
| COMPAS | k-means, 8 | 0.096 | 0.079 / 0.070 | +0.009 [−0.013, +0.031] (0.375) | 0.062 / 0.045 | +0.017 [−0.007, +0.040] (0.148) |
| COMPAS | k-means, 16 | 0.067 | 0.062 / 0.052 | +0.010 [−0.004, +0.024] (0.159) | 0.049 / 0.036 | +0.013 [−0.011, +0.037] (0.252) |
| COMPAS | k-means, 32 | 0.056 | 0.062 / 0.047 | +0.015 [−0.004, +0.034] (0.116) | 0.052 / 0.035 | +0.017 [−0.008, +0.041] (0.165) |
| COMPAS | k-means, 64 | 0.056 | 0.060 / 0.050 | +0.010 [−0.004, +0.024] (0.140) | 0.054 / 0.036 | +0.018 [0.000, +0.035] (0.045) |
| COMPAS | intersectional | 0.193 | 0.154 / 0.156 | −0.002 [−0.029, +0.026] (0.899) | 0.106 / 0.101 | +0.005 [−0.035, +0.044] (0.789) |

**Max-share penalty.** $\Omega_{RW}$ squares an $\ell_1$ norm of the shares. Where it is differentiable and non-zero, a stationary point of $\mathcal L_{\log} + \lambda\Omega_{RW}$ is a stationary point of $\mathcal L_{\log} + \lambda'\sqrt{\Omega_{RW}}$ with $\lambda' = 2\lambda\sqrt{\Omega_{RW}}$, and conversely, so as $\lambda$ and $\lambda'$ range over $(0, \infty)$ the two families of objectives have the same stationary points where $\Omega_{RW} > 0$; the square changes how $\lambda$ maps to solutions, and it makes the penalty comparable in scale with $\lambda\Delta_G^2$. A max-share penalty $(\max_l \max(|\rho_l|,|\omega_l|))^2$ bounds every routing and within share but bounds $C_{RW}$ only by $2L$ times its square root. On the same three datasets ($\lambda$ from $10^2$ to $3 \times 10^4$) it also kept $C_{RW} \leq 0.002$ and traced about the same trade-off (Adult: accuracy 0.829 at FDP 0.013, against 0.832 at 0.012 for the split-share penalty at $\lambda = 10$; Adult with *young*: 0.831 at 0.112 against 0.836 at 0.119; Table S48), with $\lambda$ two to three orders of magnitude larger.

**Table S48** The max-share penalty $\lambda(\max_l\max(|\rho_l|,|\omega_l|))^2$ against the split-share penalty (test and validation data, means over 10 splits). Abs. score gap: absolute score-level gap.

| **Dataset** | **Penalty (λ)** | **acc.** | **FDP** | **abs. score gap** | **$C_{RW}$** | **val. acc.** | **val. FDP** |
|---|---|---|---|---|---|---|---|
| Adult (sex) | split-share (10) | 0.832 | 0.012 | 0.029 | 0.000 | 0.831 | 0.006 |
| Adult (sex) | split-share (30) | 0.827 | 0.009 | 0.012 | 0.001 | 0.826 | 0.011 |
| Adult (sex) | max-share (100) | 0.849 | 0.146 | 0.154 | 0.001 | 0.850 | 0.142 |
| Adult (sex) | max-share (1000) | 0.839 | 0.055 | 0.067 | 0.000 | 0.837 | 0.052 |
| Adult (sex) | max-share (3000) | 0.829 | 0.013 | 0.025 | 0.000 | 0.827 | 0.010 |
| Adult (sex) | max-share (10000) | 0.823 | 0.008 | 0.008 | 0.001 | 0.820 | 0.007 |
| Adult (sex) | max-share (30000) | 0.804 | 0.012 | 0.004 | 0.001 | 0.804 | 0.008 |
| Adult (*young*) | split-share (10) | 0.836 | 0.119 | 0.032 | 0.000 | 0.836 | 0.119 |
| Adult (*young*) | split-share (30) | 0.821 | 0.086 | 0.010 | 0.001 | 0.821 | 0.085 |
| Adult (*young*) | max-share (100) | 0.847 | 0.178 | 0.186 | 0.001 | 0.847 | 0.177 |
| Adult (*young*) | max-share (1000) | 0.834 | 0.122 | 0.077 | 0.000 | 0.834 | 0.122 |
| Adult (*young*) | max-share (3000) | 0.831 | 0.112 | 0.054 | 0.000 | 0.831 | 0.113 |
| Adult (*young*) | max-share (10000) | 0.808 | 0.066 | 0.010 | 0.001 | 0.807 | 0.067 |
| Adult (*young*) | max-share (30000) | 0.787 | 0.041 | 0.003 | 0.002 | 0.787 | 0.044 |
| COMPAS | split-share (10) | 0.659 | 0.178 | 0.039 | 0.000 | 0.671 | 0.192 |
| COMPAS | split-share (30) | 0.617 | 0.110 | 0.017 | 0.000 | 0.620 | 0.115 |
| COMPAS | max-share (100) | 0.681 | 0.230 | 0.114 | 0.000 | 0.691 | 0.243 |
| COMPAS | max-share (1000) | 0.677 | 0.210 | 0.092 | 0.000 | 0.685 | 0.224 |
| COMPAS | max-share (3000) | 0.668 | 0.191 | 0.066 | 0.000 | 0.671 | 0.202 |
| COMPAS | max-share (10000) | 0.629 | 0.141 | 0.028 | 0.000 | 0.626 | 0.142 |
| COMPAS | max-share (30000) | 0.573 | 0.038 | 0.009 | 0.000 | 0.571 | 0.041 |

# S8. Rule-level audit: proxy removal, compaction and stability

**Table S49** Adult with and without marital status and relationship (first-order FairTSK, test data, means over 10 splits, all s.d. below 0.01). Last columns: AUC for sex of the normalised firing of the four rules with the largest absolute share (selected on validation data; AUC on test data) versus the other twelve, and single-feature AUC for sex of the three most relevant features of those four rules versus all features.

| **Inputs** | **Model** | **Accuracy** | **FDP** | $\mathcal R$ / $\mathcal W$ | **Sex AUC of firing: top-4 / other rules** | **Sex AUC of features: top-4 rules / all** |
|---|---|---|---|---|---|---|
| all features | unconstrained | 0.852 | 0.189 | −0.101 / −0.086 | 0.631 / 0.604 | 0.593 / 0.522 |
| all features | rule-local, λ=100 | 0.853 | 0.187 | −0.188 / 0.000 | 0.699 / 0.686 | 0.600 / 0.522 |
| without marital, relationship | unconstrained | 0.825 | 0.108 | −0.056 / −0.052 | 0.586 / 0.554 | 0.552 / 0.512 |
| without marital, relationship | rule-local, λ=100 | 0.826 | 0.102 | −0.108 / 0.000 | 0.613 / 0.575 | 0.558 / 0.512 |
| without marital, relationship | total, λ=10 | 0.818 | 0.058 | −0.027 / −0.003 | — | — |
| without marital, relationship | total, λ=100 | 0.811 | 0.045 | −0.011 / +0.005 | — | — |

**Table S50** Compact rule bases with $k = 3$ antecedents per rule, ranked by $\varrho_{lj}$ (unconstrained and $\lambda_f = 10$ models, 3 splits). Fidelity: agreement of test decisions with the full model; abs. Δgap: absolute change of the score-level gap; contribution corr.: correlation of the 16 centred rule shares before and after compaction; top-4 overlap: share of the four largest-share rules that remain among the four largest. Active rules and consequent weights: selected first-order models.

| **Dataset** | $d$ | **FairTSK: active rules / non-zero consequent weights** | **FairTSK, k=3: fidelity / abs. Δgap / contribution corr. / top-4 overlap** | **FairTSK-0, k=3: fidelity / abs. Δgap / contribution corr. / top-4 overlap** |
|---|---|---|---|---|
| German | 60 | 16.0 / 57.5 | 0.993 / 0.000 / 0.90 / 0.79 | 0.803 / 0.021 / 0.52 / 0.33 |
| Student | 54 | 16.0 / 51.9 | 0.992 / 0.004 / 0.89 / 0.92 | 0.991 / 0.022 / 0.49 / 0.38 |
| COMPAS | 9 | 16.0 / 7.5 | 0.987 / 0.002 / 0.77 / 0.75 | 0.947 / 0.011 / 0.97 / 0.92 |
| Default | 31 | 16.0 / 27.8 | 0.972 / 0.002 / 0.97 / 0.88 | 0.921 / 0.013 / 0.88 / 0.62 |
| Bank | 49 | 16.0 / 43.6 | 0.975 / 0.003 / 0.74 / 0.62 | 0.619 / 0.020 / −0.01 / 0.46 |
| Adult | 86 | 16.0 / 56.3 | 0.944 / 0.018 / 0.71 / 0.75 | 0.821 / 0.058 / 0.12 / 0.38 |
| Diabetes | 221 | 16.0 / 169.3 | 1.000 / 0.000 / 0.98 / 0.96 | 1.000 / 0.002 / 0.62 / 0.50 |
| Census-KDD | 469 | 16.0 / 385.5 | 0.999 / 0.001 / 0.95 / 0.92 | 0.939 / 0.026 / 0.65 / 0.54 |
| **Mean** | | | 0.983 / 0.004 / 0.86 / 0.82 | 0.880 / 0.022 / 0.53 / 0.52 |

Compact rule bases keep the decisions of first-order models (mean fidelity 0.983) and the total gap (mean absolute change 0.004), but not the rule-level attribution: the shares correlate at 0.86 (first-order) and 0.53 (zero-order), the four largest-share rules are preserved in 82% and 52% of cases, and for zero-order models on Bank and Adult the correlation is −0.01 and 0.12. Ranking antecedents by $\varrho_{lj}$ instead of the non-identifiable gate leaves first-order fidelity unchanged (0.983 versus 0.984) and raises zero-order fidelity from 0.859 to 0.880. Compacting the consequents instead (the five terms with the largest $|a_{lj}|\,\mathrm{sd}(x_j)$ per rule) is less faithful (fidelity 0.84, share correlation 0.69, top-4 overlap 0.61) than compacting the antecedents (0.98, 0.87, 0.78 on this comparison, which uses splits 0–4 and $\lambda_f \in \{0, 10\}$, whereas Table S50 averages over its own runs: 0.983, 0.86, 0.82), and compacting both is worse still (0.83, 0.58, 0.53). Audits should therefore be computed on the full model.

**Table S51** Stability of the feature-level attribution. Each rule's centred share is distributed over its features in proportion to the normalised $\varrho_{lj}$, giving a profile $\phi_j$ that sums to the gap and does not depend on the numbering of the rules; for the fair tree, each leaf's share is distributed equally over the features on its path. Spearman: mean pairwise rank correlation of $|\phi_j|$; top-5: mean pairwise overlap of the five features with the largest $|\phi_j|$, across 5 splits ($L = 16$) and across $L \in \{8,16,32\}$; chance top-5 $= 5/d$. $\lambda = 10$ for FairTSK corresponds to $\theta = 0.3$ for the tree (depth 4).

| **Dataset** | $d$ | **λ** | **FairTSK: across splits (Spearman / top-5)** | **FairTSK: across L (Spearman / top-5)** | **Fair tree: across splits (Spearman / top-5)** | **Chance top-5** | **Most important features (FairTSK, L = 16)** |
|---|---|---|---|---|---|---|---|
| German | 60 | 0 | 0.83 / 0.76 | 0.89 / 0.80 | 0.50 / 0.54 | 0.08 | credit amount, duration, instalment rate, existing credits, dependants |
| German | 60 | 10 | 0.75 / 0.82 | 0.91 / 0.87 | 0.46 / 0.48 | 0.08 | credit amount, instalment rate, duration, dependants, existing credits |
| Student | 54 | 0 | 0.66 / 0.50 | 0.88 / 0.77 | 0.16 / 0.18 | 0.09 | family relations, free time, going out, age, travel time |
| Student | 54 | 10 | 0.72 / 0.32 | 0.91 / 0.76 | 0.12 / 0.12 | 0.09 | family relations, going out, weekend alcohol, mother education, free time |
| COMPAS | 9 | 0 | 0.85 / 0.92 | 0.98 / 0.96 | 0.73 / 0.76 | 0.56 | priors count, age, juv other count, juv misd count, juv fel count |
| COMPAS | 9 | 10 | 0.73 / 0.74 | 0.90 / 0.89 | 0.81 / 0.76 | 0.56 | priors count, age, juv misd count, juv other count, juv fel count |
| Default | 31 | 0 | 0.81 / 0.74 | 0.84 / 0.68 | 0.69 / 0.48 | 0.16 | PAY 0, PAY 2, AGE, PAY 5, PAY 3 |
| Default | 31 | 10 | 0.65 / 0.66 | 0.76 / 0.73 | 0.54 / 0.48 | 0.16 | PAY 0, PAY 2, AGE, PAY 4, PAY 5 |
| Bank | 49 | 0 | 0.84 / 0.66 | 0.90 / 0.81 | 0.71 / 0.62 | 0.10 | contact unknown, balance, pdays, contact cellular, housing yes |
| Bank | 49 | 10 | 0.70 / 0.50 | 0.80 / 0.59 | 0.66 / 0.58 | 0.10 | contact unknown, pdays, balance, contact cellular, month feb |
| Adult | 86 | 0 | 0.88 / 1.00 | 0.92 / 0.97 | 0.92 / 1.00 | 0.06 | age, hours-per-week, education-num, capital-gain, marital-status = married |
| Adult | 86 | 10 | 0.71 / 0.58 | 0.77 / 0.63 | 0.82 / 0.80 | 0.06 | age, hours-per-week, relationship = husband, occupation = craft-repair, occupation = other-service |
| Diabetes | 221 | 0 | 0.90 / 0.54 | 0.93 / 0.76 | 0.70 / 0.70 | 0.02 | number diagnoses, discharge disposition id 11, number emergency, number inpatient, age [50-60) |
| Diabetes | 221 | 10 | 0.90 / 0.46 | 0.94 / 0.68 | 0.67 / 0.74 | 0.02 | discharge disposition id 11, number diagnoses, number emergency, number inpatient, age [50-60) |
| Census-KDD | 469 | 0 | 0.98 / 0.84 | 0.99 / 0.83 | 0.69 / 0.82 | 0.01 | age, wage per hour, cap gain, dividends, weeks worked |
| Census-KDD | 469 | 10 | 0.99 / 0.76 | 0.99 / 0.81 | 0.79 / 0.72 | 0.01 | age, wage per hour, cap gain, dividends, household summary Spouse of householder |

The five features that carry most of the gap agree across splits in 50–100% of cases without a penalty (32–82% with $\lambda_f = 10$), against 1–56% by chance, and across rule-base sizes in 68–97% (59–89%). Without a penalty the fair tree's attributions are less stable on six of eight datasets, equally stable on Adult and more stable on Diabetes; with the penalty the comparison is mixed.

# S9. Ablation and computational cost

Each epoch of FairTSK costs $O(nLd)$ time and $O(BL + Ld)$ memory per mini-batch of size $B$, with $L(4d + 1)$ parameters: (2) evaluates $L \times d$ standardised distances per sample, the consequents are $L$ inner products of length $d$, and the softmax and the regularisers of (3) add $O(L)$ and $O(Ld)$.

**Table S52** Ablation (mean over 3 splits): accuracy at $\lambda_{f} = 0$, FDP at $\lambda_{f} = 10$, and normalised entropy of mean rule usage (1 = uniform) at $\lambda_{f} = 0$.

| **Variant**         | **COMPAS: acc (λ=0) / FDP (λ=10) / usage entropy** | **Bank: acc (λ=0) / FDP (λ=10) / usage entropy** | **Adult: acc (λ=0) / FDP (λ=10) / usage entropy** |
|---|---|---|---|
| full (L=16)         | 0.687 / 0.181 / 1.00                               | 0.894 / 0.004 / 1.00                             | 0.850 / 0.016 / 1.00                              |
| no load-balancing   | 0.687 / 0.178 / 0.96                               | 0.893 / 0.006 / 0.75                             | 0.850 / 0.023 / 0.56                              |
| no antecedent gates | 0.688 / 0.182 / 1.00                               | 0.893 / 0.006 / 1.00                             | 0.851 / 0.023 / 1.00                              |
| L=4                 | 0.687 / 0.182 / 1.00                               | 0.893 / 0.005 / 1.00                             | 0.850 / 0.024 / 1.00                              |
| L=8                 | 0.688 / 0.186 / 1.00                               | 0.894 / 0.005 / 1.00                             | 0.850 / 0.025 / 1.00                              |
| L=32                | 0.689 / 0.179 / 1.00                               | 0.893 / 0.005 / 1.00                             | 0.851 / 0.018 / 1.00                              |
| L=64                | 0.690 / 0.182 / 1.00                               | 0.893 / 0.004 / 1.00                             | 0.850 / 0.016 / 1.00                              |
| tau=0.5             | 0.687 / 0.181 / 1.00                               | 0.893 / 0.005 / 1.00                             | 0.850 / 0.021 / 1.00                              |
| tau=2               | 0.691 / 0.185 / 1.00                               | 0.894 / 0.003 / 1.00                             | 0.849 / 0.018 / 1.00                              |

Accuracy without a penalty changes by at most 0.4 points when the number of rules varies from 4 to 64 or the temperature or the gates change; FDP under $\lambda_f = 10$ varies by up to 0.009 on Adult. Without load balancing the normalised entropy of rule usage falls from 1.00 to 0.56 on Adult and 0.75 on Bank, i.e. a few rules absorb most samples, which makes an audit less informative.

**Table S53** Seconds per epoch (mean of 3 epochs, one CPU thread, batch size 1024) on Census-KDD.

| $n$ | **DNN** | **FairTSK L=16** | **FairTSK L=64** |
|---|---|---|---|
| 10,000 | 0.033 | 0.043 | 0.063 |
| 30,000 | 0.123 | 0.117 | 0.215 |
| 100,000 | 0.366 | 0.379 | 0.634 |
| 179,571 | 0.696 | 0.726 | 1.207 |

On Census-KDD ($d = 469$), the epoch time with 16 rules grows from 0.043 s at $n = 10{,}000$ to 0.726 s at $n = 179{,}571$, a factor of 16.9 for a 17.96-fold increase in $n$; at full size it is close to that of the DNN (0.696 s). Quadrupling the rules to 64 multiplies the epoch time by 1.66. On synthetic data with $n = 20{,}000$, increasing $d$ 32-fold from 25 to 800 multiplies it by 2.9 (Fig. S5). A grid-partitioned ANFIS with three terms per input would need $3^{86} \approx 10^{41}$ rules on Adult.

![**Fig. S5** Training time per epoch versus the number of instances (Census-KDD, d = 469) and versus input dimension (synthetic, n = 20,000), log–log axes](figures/fig_scaling.png)

# S10. Replication on Folktables ACSIncome and ACSEmployment

The ACSIncome task of Folktables (Ding et al. 2021) was built with folktables 0.0.12 from the 2018 American Community Survey 1-year person file for California (195,665 persons; the Folktables filter keeps persons over 16 with income above 100 USD and positive working hours; favourable outcome: income above 50,000 USD, base rate 0.41). Inputs: age, class of worker, education, marital status, occupation, place of birth, relationship, hours worked per week, race and (for the group *young*) sex; categorical codes are one-hot encoded (about 780 encoded features). The protected group is sex (women; sex is then not an input) or the fuzzy group *young* of Section 3 (age is then not an input). The subsampling is that of Census-KDD, with 10 random splits instead of 5, each with stratified subsamples of 60,000 training, 20,000 validation and 20,000 test instances, FairTSK with $L = 16$ and the regularisers and early stopping of Section 5.

**Table S54** Displacement on ACSIncome (FairTSK, test data, means over 10 splits). U: unconstrained; RL: rule-local penalty; T: total penalty. $\mathcal R$, $\mathcal W$ and the gap at score level; retained: score-level gap divided by that of U. Corr. with U and changed decisions: agreement with U of the same split, as in Table S26. Paired tests, including agreement relative to the reseeded model, are in Table S55.

| **Group** | **Model** | **acc.** | **FDP** | $\mathcal R$ | $\mathcal W$ | **score gap** | **retained** | **corr. with U** | **changed decisions** |
|---|---|---|---|---|---|---|---|---|---|
| sex | U | 0.822 | 0.088 | −0.038 | −0.037 | −0.074 | — | 1 | 0 |
| sex | U, other seed | 0.823 | 0.088 | −0.040 | −0.035 | −0.075 | 1.01 | 0.995 | 2.4% |
| sex | RL, λ=30 | 0.822 | 0.074 | −0.061 | 0.000 | −0.062 | 0.83 | 0.991 | 3.4% |
| sex | RL, λ=100 | 0.821 | 0.088 | −0.072 | 0.000 | −0.072 | 0.97 | 0.988 | 3.9% |
| sex | T, λ=10 | 0.816 | 0.022 | −0.028 | +0.010 | −0.018 | 0.24 | 0.981 | 5.2% |
| *young* | U | 0.818 | 0.296 | −0.071 | −0.191 | −0.261 | — | 1 | 0 |
| *young* | U, other seed | 0.818 | 0.294 | −0.074 | −0.187 | −0.260 | 1.00 | 0.996 | 2.0% |
| *young* | RL, λ=30 | 0.817 | 0.297 | −0.255 | 0.000 | −0.255 | 0.98 | 0.987 | 4.0% |
| *young* | RL, λ=100 | 0.815 | 0.297 | −0.256 | 0.000 | −0.255 | 0.98 | 0.985 | 4.3% |
| *young* | T, λ=10 | 0.785 | 0.127 | −0.047 | +0.021 | −0.026 | 0.10 | 0.867 | 10.9% |

**Table S55** Paired changes from U of the same split on ACSIncome (models as in Table S54), with the Nadeau–Bengio corrected $p$. 90% CI of Δ score gap: corrected 90% confidence interval of the change of the signed score-level gap; rel.: its largest absolute end divided by the absolute score-level gap of U. Δ corr. and Δ changed decisions vs U2: paired difference from the reseeded unconstrained model in the correlation with U and in the share of decisions that differ from U.

| **Group** | **Model** | **Δ$\mathcal R$** ($p$) | **Δ abs. score gap** ($p$) | **90% CI of Δ score gap** | **rel.** | **Δ corr. vs U2** ($p$) | **Δ changed decisions vs U2** ($p$) |
|---|---|---|---|---|---|---|---|
| sex | U, other seed | −0.002 (0.541) | +0.001 (0.733) | [−0.004, +0.002] | 0.05 | — | — |
| sex | RL, λ=30 | −0.024 (< 0.001) | −0.012 (< 0.001) | [+0.008, +0.017] | 0.23 | −0.005 (< 0.001) | +1.0 pts (0.001) |
| sex | RL, λ=100 | −0.035 (< 0.001) | −0.002 (0.097) | [0.000, +0.004] | 0.06 | −0.008 (< 0.001) | +1.6 pts (< 0.001) |
| sex | T, λ=10 | +0.010 (< 0.001) | −0.056 (< 0.001) | [+0.052, +0.060] | 0.81 | −0.014 (< 0.001) | +2.9 pts (< 0.001) |
| *young* | U, other seed | −0.003 (0.311) | −0.001 (0.644) | [−0.003, +0.004] | 0.02 | — | — |
| *young* | RL, λ=30 | −0.184 (< 0.001) | −0.006 (0.098) | [0.000, +0.012] | 0.05 | −0.009 (< 0.001) | +1.9 pts (0.001) |
| *young* | RL, λ=100 | −0.185 (< 0.001) | −0.006 (0.043) | [+0.001, +0.011] | 0.04 | −0.011 (< 0.001) | +2.3 pts (< 0.001) |
| *young* | T, λ=10 | +0.023 (0.001) | −0.235 (< 0.001) | [+0.227, +0.243] | 0.93 | −0.130 (< 0.001) | +8.9 pts (< 0.001) |

**Table S56** Total (T), share (S, $\lambda = 10$ only) and split-share (RW) penalties on ACSIncome (FairTSK, test data, means over 10 splits). $C_{RW}$ as in Section 6.6 of the main article; within-cell gap: mean over 16 k-means cells of the absolute decision-level gap, weighted by the cell's share, as in Table S46. $p$: paired Nadeau–Bengio test, total minus split-share; not adjusted for multiplicity.

| **Group** | **λ** | **acc. T / RW** ($p$) | **FDP T / RW** ($p$) | **abs. score gap T / S / RW** | $C_{RW}$ **T / S / RW** ($p$, T vs RW) | **within-cell gap T / RW** ($p$) |
|---|---|---|---|---|---|---|
| sex | 3 | 0.820 / 0.821 (0.200) | 0.047 / 0.050 (0.058) | 0.039 / — / 0.042 | 0.036 / — / 0.000 (< 0.001) | 0.038 / 0.040 (0.225) |
| sex | 10 | 0.816 / 0.816 (0.655) | 0.022 / 0.023 (0.652) | 0.018 / 0.019 / 0.020 | 0.055 / 0.028 / 0.000 (< 0.001) | 0.031 / 0.030 (0.550) |
| sex | 30 | 0.813 / 0.813 (0.480) | 0.011 / 0.010 (0.655) | 0.008 / — / 0.008 | 0.047 / — / 0.001 (< 0.001) | 0.030 / 0.030 (0.663) |
| *young* | 3 | 0.803 / 0.800 (0.116) | 0.189 / 0.179 (0.142) | 0.075 / — / 0.083 | 0.096 / — / 0.000 (< 0.001) | 0.065 / 0.062 (0.489) |
| *young* | 10 | 0.785 / 0.786 (0.936) | 0.127 / 0.130 (0.766) | 0.026 / 0.030 / 0.031 | 0.137 / 0.074 / 0.000 (< 0.001) | 0.062 / 0.053 (0.124) |
| *young* | 30 | 0.777 / 0.768 (< 0.001) | 0.099 / 0.081 (0.021) | 0.008 / — / 0.010 | 0.154 / — / 0.001 (< 0.001) | 0.063 / 0.053 (0.027) |

**Further Folktables settings.** ACSIncome for New York and Texas and ACSEmployment for California were built in the same way (data/README.md of the code archive) and run with the same protocol, with sex as protected group; the mixture of experts with a linear softmax gate of Table S35 (unconstrained, rule-local penalty $\lambda = 100$, total penalty $\lambda = 10$) was run on all Folktables settings. On ACSEmployment the favourable rates of women and men differ (0.42 and 0.49), but the score-level gap of the unconstrained model is only 0.005, so displacement is not defined there; the task is informative only about compensation.

**Table S57** Displacement on all Folktables settings (FairTSK, test data, means over 10 splits). U: unconstrained; RL: rule-local penalty at $\lambda$; retained: score-level gap divided by that of U; 90% CI of Δ gap: Nadeau–Bengio corrected interval of the change of the signed score-level gap and, in parentheses, its largest absolute end relative to the absolute gap of U; changed decisions: share of decisions that differ from U for RL and for U trained with another seed (U2), with the paired corrected $p$.

| **Task, group** | **U:** $\mathcal R$ / $\mathcal W$ / **gap** | **λ** | **RL:** $\mathcal R$ / $\mathcal W$ / **gap** | **retained** | **90% CI of Δ gap (rel.)** | **FDP U / RL** | **changed decisions RL / U2** ($p$) |
|---|---|---|---|---|---|---|---|
| Income CA, sex | −0.038 / −0.037 / −0.074 | 30 | −0.061 / 0.000 / −0.062 | 0.83 | [+0.008, +0.017] (0.23) | 0.088 / 0.074 | 3.4% / 2.4% (0.001) |
| Income CA, sex | −0.038 / −0.037 / −0.074 | 100 | −0.072 / 0.000 / −0.072 | 0.97 | [0.000, +0.004] (0.06) | 0.088 / 0.088 | 3.9% / 2.4% (< 0.001) |
| Income CA, *young* | −0.071 / −0.191 / −0.261 | 30 | −0.255 / 0.000 / −0.255 | 0.98 | [0.000, +0.012] (0.05) | 0.296 / 0.297 | 4.0% / 2.0% (0.001) |
| Income CA, *young* | −0.071 / −0.191 / −0.261 | 100 | −0.256 / 0.000 / −0.255 | 0.98 | [+0.001, +0.011] (0.04) | 0.296 / 0.297 | 4.3% / 2.0% (< 0.001) |
| Income NY, sex | −0.032 / −0.041 / −0.073 | 30 | −0.057 / −0.001 / −0.059 | 0.80 | [+0.008, +0.020] (0.28) | 0.086 / 0.070 | 3.9% / 2.8% (0.019) |
| Income NY, sex | −0.032 / −0.041 / −0.073 | 100 | −0.070 / 0.000 / −0.070 | 0.96 | [−0.001, +0.007] (0.10) | 0.086 / 0.085 | 4.9% / 2.8% (0.001) |
| Income TX, sex | −0.036 / −0.066 / −0.102 | 30 | −0.090 / −0.001 / −0.090 | 0.89 | [+0.008, +0.015] (0.15) | 0.125 / 0.113 | 4.5% / 2.9% (< 0.001) |
| Income TX, sex | −0.036 / −0.066 / −0.102 | 100 | −0.098 / 0.000 / −0.098 | 0.97 | [0.000, +0.006] (0.06) | 0.125 / 0.122 | 5.1% / 2.9% (< 0.001) |
| Employment CA, sex | +0.003 / +0.001 / +0.005 | 30 | +0.006 / 0.000 / +0.006 | 1.32 | [0.000, +0.003] (0.71) | 0.008 / 0.008 | 2.2% / 2.0% (0.237) |
| Employment CA, sex | +0.003 / +0.001 / +0.005 | 100 | +0.005 / 0.000 / +0.005 | 1.14 | [−0.001, +0.002] (0.52) | 0.008 / 0.007 | 2.4% / 2.0% (0.033) |

**Table S58** Total (T) and split-share (RW) penalties on all Folktables settings (FairTSK, test data, means over splits): accuracy, decision-level FDP, absolute score-level gap, total compensation $C_{RW}$ (paired corrected $p$, T minus RW) and within-cell gap on 16 k-means cells.

| **Task, group** | **λ** | **acc. T / RW** | **FDP T / RW** | **abs. score gap T / RW** | $C_{RW}$ **T / RW** ($p$) | **within-cell gap T / RW** ($p$) |
|---|---|---|---|---|---|---|
| Income CA, sex | 3 | 0.820 / 0.821 | 0.047 / 0.050 | 0.039 / 0.042 | 0.036 / 0.000 (< 0.001) | 0.038 / 0.040 (0.225) |
| Income CA, sex | 10 | 0.816 / 0.816 | 0.022 / 0.023 | 0.018 / 0.020 | 0.055 / 0.000 (< 0.001) | 0.031 / 0.030 (0.550) |
| Income CA, sex | 30 | 0.813 / 0.813 | 0.011 / 0.010 | 0.008 / 0.008 | 0.047 / 0.001 (< 0.001) | 0.030 / 0.030 (0.663) |
| Income CA, *young* | 3 | 0.803 / 0.800 | 0.189 / 0.179 | 0.075 / 0.083 | 0.096 / 0.000 (< 0.001) | 0.065 / 0.062 (0.489) |
| Income CA, *young* | 10 | 0.785 / 0.786 | 0.127 / 0.130 | 0.026 / 0.031 | 0.137 / 0.000 (< 0.001) | 0.062 / 0.053 (0.124) |
| Income CA, *young* | 30 | 0.777 / 0.768 | 0.099 / 0.081 | 0.008 / 0.010 | 0.154 / 0.001 (< 0.001) | 0.063 / 0.053 (0.027) |
| Income NY, sex | 3 | 0.803 / 0.804 | 0.042 / 0.044 | 0.036 / 0.039 | 0.049 / 0.001 (< 0.001) | 0.047 / 0.047 (0.917) |
| Income NY, sex | 10 | 0.800 / 0.801 | 0.019 / 0.018 | 0.017 / 0.018 | 0.061 / 0.000 (< 0.001) | 0.034 / 0.033 (0.592) |
| Income NY, sex | 30 | 0.799 / 0.798 | 0.007 / 0.006 | 0.007 / 0.008 | 0.061 / 0.001 (< 0.001) | 0.030 / 0.030 (0.802) |
| Income TX, sex | 3 | 0.809 / 0.810 | 0.059 / 0.062 | 0.048 / 0.050 | 0.035 / 0.000 (< 0.001) | 0.045 / 0.048 (0.074) |
| Income TX, sex | 10 | 0.804 / 0.804 | 0.026 / 0.027 | 0.021 / 0.023 | 0.046 / 0.000 (< 0.001) | 0.034 / 0.033 (0.752) |
| Income TX, sex | 30 | 0.800 / 0.799 | 0.010 / 0.009 | 0.008 / 0.007 | 0.046 / 0.002 (< 0.001) | 0.033 / 0.033 (0.682) |
| Employment CA, sex | 3 | 0.815 / 0.815 | 0.008 / 0.007 | 0.005 / 0.007 | 0.046 / 0.012 (< 0.001) | 0.043 / 0.044 (0.570) |
| Employment CA, sex | 10 | 0.815 / 0.814 | 0.006 / 0.007 | 0.005 / 0.005 | 0.044 / 0.002 (< 0.001) | 0.044 / 0.044 (0.914) |
| Employment CA, sex | 30 | 0.815 / 0.813 | 0.006 / 0.006 | 0.005 / 0.004 | 0.039 / 0.001 (< 0.001) | 0.044 / 0.045 (0.267) |

**Table S59** Mixture of experts with a linear softmax gate on the Folktables settings (test data, means over 10 splits): decomposition of the unconstrained model (U) and of the rule-local penalty (RL, $\lambda = 100$), retained score-level gap, shift of $\mathcal R$ with the paired corrected $p$, and FDP and accuracy of U, RL and the total penalty at $\lambda = 10$.

| **Task, group** | **MoE U:** $\mathcal R$ / $\mathcal W$ / **gap** | **MoE RL (λ=100):** $\mathcal R$ / $\mathcal W$ / **gap** | **retained** | **Δ$\mathcal R$** ($p$) | **FDP U / RL / T10** | **acc. U / RL / T10** |
|---|---|---|---|---|---|---|
| Income CA, sex | −0.070 / −0.007 / −0.076 | −0.077 / 0.000 / −0.077 | 1.01 | −0.008 (0.006) | 0.088 / 0.089 / 0.026 | 0.821 / 0.820 / 0.815 |
| Income CA, *young* | −0.217 / −0.042 / −0.259 | −0.257 / 0.000 / −0.258 | 0.99 | −0.040 (< 0.001) | 0.292 / 0.293 / 0.147 | 0.817 / 0.817 / 0.791 |
| Income NY, sex | −0.067 / −0.007 / −0.074 | −0.075 / 0.000 / −0.075 | 1.01 | −0.009 (< 0.001) | 0.086 / 0.086 / 0.016 | 0.804 / 0.803 / 0.799 |
| Income TX, sex | −0.091 / −0.013 / −0.104 | −0.103 / 0.000 / −0.103 | 1.00 | −0.013 (< 0.001) | 0.126 / 0.126 / 0.024 | 0.812 / 0.812 / 0.802 |
| Employment CA, sex | +0.006 / 0.000 / +0.006 | +0.006 / 0.000 / +0.006 | 1.01 | 0.000 (0.952) | 0.007 / 0.008 / 0.005 | 0.812 / 0.812 / 0.812 |

**Table S60** Where the decisions change on the Folktables settings: rule-local (λ = 30, 100) minus unconstrained FairTSK of the same split, in accuracy, AUC and mean score of each group, and the share of decisions in each group that differ from the unconstrained model, for the rule-local model and for a reseeded unconstrained model (U2). Test data, means over 10 splits.

| **Task, group** | **λ** | **Δ acc.** | **Δ AUC** | **Δ mean score** $G$ / $\neg G$ | **changed decisions** $G$ / $\neg G$ | **reseeded U2: changed decisions** $G$ / $\neg G$ |
|---|---|---|---|---|---|---|
| Income CA, sex | 30 | −0.0006 | −0.0007 | +0.0049 / −0.0075 | 3.3% / 3.5% | 2.2% / 2.5% |
| Income CA, sex | 100 | −0.0012 | −0.0011 | −0.0005 / −0.0026 | 3.8% / 4.1% | 2.2% / 2.5% |
| Income CA, *young* | 30 | −0.0012 | −0.0010 | +0.0004 / −0.0057 | 2.8% / 4.3% | 1.2% / 2.3% |
| Income CA, *young* | 100 | −0.0025 | −0.0015 | −0.0022 / −0.0083 | 3.0% / 4.8% | 1.2% / 2.3% |
| Income NY, sex | 30 | −0.0017 | −0.0015 | +0.0056 / −0.0087 | 3.6% / 4.2% | 2.6% / 3.0% |
| Income NY, sex | 100 | −0.0015 | −0.0018 | +0.0025 / −0.0007 | 4.4% / 5.4% | 2.6% / 3.0% |
| Income TX, sex | 30 | −0.0013 | −0.0009 | +0.0042 / −0.0073 | 4.1% / 4.8% | 2.6% / 3.2% |
| Income TX, sex | 100 | −0.0021 | −0.0016 | −0.0006 / −0.0041 | 4.6% / 5.5% | 2.6% / 3.2% |
| Employment CA, sex | 30 | +0.0005 | +0.0001 | +0.0017 / +0.0002 | 2.2% / 2.2% | 2.1% / 2.0% |
| Employment CA, sex | 100 | +0.0001 | −0.0001 | −0.0023 / −0.0029 | 2.4% / 2.4% | 2.1% / 2.0% |



# References

Ding F, Hardt M, Miller J, Schmidt L (2021) Retiring Adult: new datasets for fair machine learning. In: Advances in Neural Information Processing Systems 34, pp 6478–6490

Imamguluyev R (2026) Code and results for: Disparity displacement and compensation: when within-component fairness constraints fail in Takagi–Sugeno–Kang and mixture-of-experts classifiers, v1.7 [software]. Zenodo. https://doi.org/10.5281/zenodo.25442975

Kearns M, Neel S, Roth A, Wu ZS (2018) Preventing fairness gerrymandering: auditing and learning for subgroup fairness. In: Proceedings of the 35th International Conference on Machine Learning, PMLR 80, pp 2564–2572
