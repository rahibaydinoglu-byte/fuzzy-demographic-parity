---
title: "Online Resource 1 — Supplementary Material for: Disparity displacement and compensation: when within-component fairness constraints fail in Takagi–Sugeno–Kang and mixture-of-experts classifiers"
---

Online Resource 1 to the article submitted to the *International Journal of Machine Learning and Cybernetics*.

Rahib Imamguluyev (Department of Information Technologies), Nail Abbasov and Maleyka Abbasova (Department of Humanities), Baku Business University, 88A H. Zardabi Str., Baku AZ1122, Azerbaijan; corresponding author: rahib.aydinoglu@gmail.com

Section, equation, proposition and table numbers without the prefix S refer to the main article. All numbers below were computed by the released code [@software].

# S1. Hyperparameters and protocol details

**Table {#tbl:hyper}.** Hyperparameters and their origin. "A priori": fixed before any experiment. "Pilot": chosen in pilot runs on split 0 of Adult and German for rule sparsity and training stability. "Validation": selected per split on validation data. Grids: Exponentiated Gradient $\epsilon \in \{0.01,0.02,0.05,0.1\}$; adversarial debiasing $\alpha \in \{0.3,1,3\}$; DNN+FDP, FairTSK and FairTSK-0 $\lambda_f \in \{0,1,3,10,30,100\}$; FairTSK-rule $\lambda \in \{3,30,100\}$; covariance and HGR penalties $\lambda \in \{1,3,10,30,100,300\}$ ($\{0.3,\dots,100\}$ for HGR); fair tree $\theta \in \{0,0.1,0.2,0.3,0.5,0.7,0.9\}$, depth 4 or 6; FairCORELS maximum training unfairness $\{0.01,0.02,0.05,0.1\}$ and unconstrained, rules of one condition, minimum support 0.01, $c = 10^{-3}$, search budget $2 \times 10^5$ nodes, numeric inputs binarised at training quintiles. Recent penalties on the DNN (pilot: set on the validation data of split 0 to span unconstrained to constant predictions; seven values in half-decade steps, 1, 3, 10, …): fairret ℓ1 $\lambda \in \{0.003,0.01,0.03,0.1,0.3,1,3\}$, fairret KL $\{0.03,\dots,30\}$, GDP and DiffDP $\{0.01,\dots,10\}$, HSIC $\{0.3,\dots,300\}$ (Gaussian kernels $\exp(-d^2)$ on the score and on $\mu$, i.e. bandwidth $1/\sqrt 2$, as in the FFB implementation); GDP kernel bandwidth 0.5 s.d. of the standardised age (or group label).

{{TABLE:hyper}}

**Pilot choices.** On Adult, gate penalties $\lambda_{\gamma} \in \{10^{-3},10^{-2},3\cdot10^{-2},10^{-1}\}$ gave accuracies of 0.8458–0.8464; $10^{-2}$ was chosen because larger values made the zero-order model on the small datasets nearly constant. $\lambda_{a} = 10^{-2}$ was chosen among $\{10^{-3},10^{-2},3\cdot10^{-2}\}$, which did not affect accuracy. The mini-batch size was made dependent on the training-set size after the zero-order model failed to leave its initial constant prediction on German with batches of 256. Split 0 is also an evaluation split; repeating all dataset-level tests without it leaves the conclusions unchanged (FairTSK minus DNN+FDP HV difference +0.0034, 90% CI [−0.0016, +0.0085]; Friedman $p = 0.018$).

# S2. Specification of the protected group

**Proposition S1 (Stability with respect to the membership function).** Let $\mu,\mu'$ satisfy $\|\mu - \mu'\|_{\infty} \leq \nu$, with means in $[\pi_{0},1 - \pi_{0}]$, and let $v_{0} := \pi_{0}(1 - \pi_{0})$. Then for any $h$ with values in $[0,1]$, $|\Delta_{G}(h) - \Delta_{G'}(h)| \leq \frac{\nu}{2v_{0}}(1 + v_{0}^{-1/2})$.

*Proof.* Let $v = \pi(1 - \pi)$ and $\Gamma = \mathrm{Cov}(\mu,h)$, and $v',\Gamma'$ analogously. (1) $|\Gamma - \Gamma'| = |\mathbb{E}[(\mu - \mu')(h - \mathbb{E}h)]| \leq \nu\sqrt{\mathrm{Var}\,h} \leq \nu/2$. (2) $\mathrm{Var}\,\mu \leq v$, so $|\Gamma| \leq \sqrt{v}/2$. (3) $|v - v'| \leq \nu$. Hence $|\Gamma/v - \Gamma'/v'| \leq |\Gamma - \Gamma'|/v' + |\Gamma|\,|v - v'|/(v v') \leq \nu/(2v_0) + \nu/(2v_0^{3/2})$. $\square$

For memberships $\mu_t(z) = S((t - z)/s)$ with a 1-Lipschitz $S$, $t \mapsto \Delta_{G_t}(h)$ is therefore Lipschitz with constant $(1 + v_{0}^{-1/2})/(2v_{0}s)$. On German ($v_0 \approx 0.0475$, $s = 10$ years) the constant is about 5.9 per year, larger than any gap, so the bound is qualitative. For crisp groups and integer ages, $t \mapsto \Delta_{\{z \leq t\}}$ is a step function with a jump at every atom.

**Measurement experiment.** On German, Bank and Adult (for Adult with age as the sensitive variable for this experiment only), DNN and FairTSK were trained without a penalty, with the penalty on the crisp group age ≤ 25 and with the penalty on *young* ($\lambda_f = 10$, 5 splits). For the test decisions of each of the 90 models, the crisp gap for $\{\text{age} \leq t\}$ and the fuzzy gap for a ramp of width 10 centred at $t$ were computed for $t$ from 20 to 40 in steps of 0.5 (both groups ≥ 5% of the data). A linear ramp is the average of crisp indicators over its window, so the fuzzy curve is a smoothed crisp curve by construction; the experiment measures the size of the effect. For all 90 models the crisp curve had the larger total variation (on average 0.158 versus 0.063) and the larger largest step (0.029 versus 0.004; @fig:threshold). On German, moving the crisp threshold past a single integer age changes the measured gap of the same decisions by up to 0.16. Training against the fuzzy group did not make models more robust to the crisp threshold (@tbl:threshold): across the 30 paired runs, it gave a slightly larger maximum crisp gap (+0.014, Wilcoxon $p = 0.028$) and higher accuracy (+0.008, $p < 0.001$) than training against the crisp group.

![Gap of the same test decisions (unconstrained FairTSK, 5 splits) measured against crisp groups {age ≤ t} and against fuzzy groups with a ramp of width 10 centred at t.](figures/fig_threshold.png){#fig:threshold}

**Table {#tbl:threshold}.** Models trained without penalty, with the crisp-group penalty and with the fuzzy-group penalty ($\lambda_{f} = 10$, 5 splits). Gaps are measured on test decisions; "max" and "mean" over the valid thresholds given in parentheses, i.e. those with 5–95% of instances at or below $t$. On Bank, $t = 25$ lies outside this range; its gap is reported for comparison but does not enter the max and mean.

{{TABLE:B1}}

**Location of the group.** @tbl:ramp trains models against one specification of *young* (crisp ≤ 25, or ramps ending at 30, 35 or 45) and evaluates them against all four. The measured gap of the same unconstrained Bank DNN is 0.071 for the crisp group and 0.046, 0.025 and 0.008 for ramps ending at 30, 35 and 45. A model trained against the 25–35 ramp transfers well (Bank DNN: 0.006–0.011 under all four); one trained against the wide 25–45 ramp leaves a crisp gap of 0.042.

**Table {#tbl:ramp}.** Cross-evaluation of group specifications ($\lambda = 10$; decision-level test gaps, means over splits).

{{TABLE:ramp}}

**Shape of the transition.** @tbl:shape varies the shape at a fixed crossover ($\mu = 0.5$ at 30 years): linear 25–35, a C¹ Z-spline on the same support, a sigmoid with scale 2 years, and a plateau-free ramp 18–35 (crossover at 26.5 years). On Bank, models trained against any fuzzy specification have gaps of 0.003–0.006 under every fuzzy specification, and the three shapes with the same crossover measure the gap of the unconstrained DNN as 0.023–0.029. The normative content lies in the location of the group, not in the form of the transition.

**Table {#tbl:shape}.** Shape of the membership function ($\lambda = 10$; decision-level test gaps, means over splits).

{{TABLE:B3}}

# S3. Additional results of the main comparison

![Test accuracy versus FDP. Large markers joined by lines: non-dominated configurations of each family (means over splits); faint markers: all configurations; single markers: methods without a trade-off parameter. Lower FDP is fairer.](figures/fig_pareto.png){#fig:pareto}

**Table {#tbl:hv}.** Normalised hypervolume (9) of the test accuracy–FDP front (mean ± s.d. over splits; higher is better). Best per dataset in bold.

{{TABLE:hv}}

**Table {#tbl:stats}.** Dataset-level comparison of FairTSK with each fairness-aware method ($N = 8$; one value per dataset). Δ = FairTSK minus competitor; wins = datasets with larger test-front HV; $p_{Holm}$: Wilcoxon signed-rank test, Holm-adjusted within each block of rows. Confidence intervals are not adjusted for multiplicity.

{{TABLE:stats_t}}

**Table {#tbl:recent}.** Recent in-processing penalties on the DNN backbone: normalised hypervolume (9) of the test accuracy–FDP front (mean over splits; best per dataset in bold). Mean rank and Δ HV (FairTSK minus method), wins and $p_{Holm}$ over the eight datasets: one value per dataset, Wilcoxon signed-rank test, Holm-adjusted over the six comparisons. Adult, *young*: fuzzy group *young* on Adult, 10 splits, Nadeau–Bengio test, Holm-adjusted over the six comparisons.

{{TABLE:recent_t}}

**Table {#tbl:oppoint}.** Test accuracy / FDP at the operating point selected on validation data for $\epsilon = 0.05$ (mean over 10 splits; 5 for Diabetes and Census-KDD).

{{TABLE:oppoint}}

**Table {#tbl:full}.** Full results at the operating point for $\epsilon = 0.05$ (mean ± s.d. over splits). EO diff.: equalised-odds difference (crisp group). HV of the test front for families with a trade-off. For Exponentiated Gradient and Threshold Optimizer, accuracy, F1, FDP and EO diff. use expected decisions, and AUC ranks by the probability of a positive decision; that AUC is not comparable with the score-based AUC of the other methods.

{{TABLE:A1}}

**Operating points.** On COMPAS the operating points of the penalty methods at $\epsilon = 0.05$ are close to trivial: accuracy 0.557–0.565 against a majority rate of 0.545, balanced accuracy 0.51–0.52 and F1 0.71 (0.705 for predicting the positive class for everybody). On Adult, accuracy at the operating point is 0.8 points below LR and 2.8 below LightGBM.

**Table {#tbl:eo}.** Equalised-odds difference at the operating point ($\epsilon = 0.05$; mean over splits).

{{TABLE:eo}}

**Table {#tbl:hvref}.** Sensitivity of the dataset-level comparison to the HV reference point and to excluding the Diabetes control. Cells: mean HV difference FairTSK minus competitor (Holm-adjusted Wilcoxon $p$).

{{TABLE:hvref}}

**Table {#tbl:split0}.** Dataset-level comparison with split 0, which was also used in the pilot runs, removed (Wilcoxon over datasets, Holm-adjusted; confidence intervals unadjusted).

{{TABLE:split0}}

**Evaluation against the crisp core group.** On German and Bank the fuzzy-group methods are trained against *young*, whereas the crisp baselines are trained against its core (age ≤ 25). To check that this does not favour the fuzzy-group methods, @tbl:crispeval evaluates every family against the crisp core: the HV of the front of accuracy against the crisp gap, and the operating point selected on the validation crisp gap ($\epsilon = 0.05$). Against the classical crisp baselines, the fuzzy-penalty families keep the larger HV on both datasets (German: FairTSK-0 0.174, FairTSK 0.161, DNN+FDP 0.158 against at most 0.110; Bank: DNN+FDP and FairTSK 0.093 against at most 0.087). The gap penalty DiffDP, trained on the crisp group itself, does as well on German (0.160) and almost as well on Bank (0.090), as does GDP on age on Bank (0.090; German 0.131): evaluated against the crisp core, the fuzzy specification is not a disadvantage, and not an advantage over a penalty on the crisp group.

**Table {#tbl:crispeval}.** German and Bank evaluated against the crisp group age ≤ 25 (means over 10 splits).

{{TABLE:crispeval}}

**Table {#tbl:egb}.** Exponentiated Gradient with a LightGBM base learner (100 trees, learning rate 0.1, 31 leaves; same grid $\epsilon \in \{0.01,0.02,0.05,0.1\}$) compared with the LR base learner of the main comparison and with FairTSK: test-front HV and operating point at $\epsilon = 0.05$ (means over splits). On COMPAS no configuration met $\epsilon = 0.05$ on validation data in any split (on German in 2 of 10), and the least unfair one is reported. Both base learners are evaluated as randomised classifiers (Section 5). Dataset-level difference FairTSK minus Exponentiated Gradient (LightGBM): +0.007, Wilcoxon $p = 0.46$.

{{TABLE:egb}}

With a LightGBM base learner on the same grid, Exponentiated Gradient has a larger HV than with LR on six datasets; FairTSK is better on four datasets (by 0.012–0.055), within 0.001 on Bank and Diabetes and worse on Adult and Census-KDD (by 0.032 and 0.016; mean difference +0.007, Wilcoxon $p = 0.46$). Excluding the uninformative Diabetes control, the comparison with the LR base learner gives $p_{Holm} = 0.09$–$0.31$ across reference points (@tbl:hvref), whereas no difference from DNN+FDP is detected at any reference point.

**Table {#tbl:recentop}.** Recent in-processing penalties: test accuracy / FDP at the operating point selected on validation data for $\epsilon = 0.05$ (mean over splits). Where only some splits had a configuration that met $\epsilon$ on validation data, their number is given in parentheses; in the other splits the least unfair configuration is used.

{{TABLE:recent_op}}

**Table {#tbl:recentval}.** Recent in-processing penalties: normalised hypervolume (9) of the *validation-selected* front (configurations non-dominated on validation data, evaluated on test data; mean over splits; best per dataset in bold). Mean rank, Δ HV (FairTSK minus method), wins and $p_{Holm}$ as in @tbl:recent.

{{TABLE:recent_val_t}}

**The ℓ1 loss of fairret.** By Remark 1(d) of the main article, it penalises the same parity gap as DNN+FDP, scaled by $1/E[h]$, but in absolute rather than squared form. On COMPAS its front is much smaller (HV 0.033 against 0.106), because its grid jumps from FDP 0.203 ($\lambda = 0.3$) to 0.012 ($\lambda = 1$) and accuracy from 0.671 to 0.557 (test means over splits): the absolute-value loss produces an abrupt trade-off where the squared penalty traces a gradual one. Equal targets therefore do not imply equal fronts on a finite grid. On Adult with *young*, the HSIC penalty reaches accuracy 0.807 at FDP 0.030 at $\epsilon = 0.05$, and its front is larger than that of every method of @tbl:adultage, Threshold Optimizer included (0.232).

**Table {#tbl:adultage}.** Adult with the fuzzy group *young* as protected group (age and sex are not inputs; 10 splits; means, HV with s.d.). Operating point: Exponentiated Gradient met validation FDP $\leq 0.05$ in all 10 splits and Threshold Optimizer in 5; no other family met it with the grid of the main comparison, and for these the least unfair configuration is reported. Crisp gap: decision-rate difference for the core age $\leq 25$. Δ HV: FairTSK minus competitor, Nadeau–Bengio test, Holm-adjusted over six comparisons.

{{TABLE:adultage}}

**Adult with *young*.** Exponentiated Gradient has the largest test-front HV among the methods of this table that do not use the group at prediction time (0.220 against 0.188 for FairTSK, $p_{Holm} = 0.28$) and is the only in-processing method of this table that reaches validation FDP ≤ 0.05 on all ten splits (accuracy 0.799, FDP 0.040); among the recent penalties, fairret-ℓ1, DiffDP and HSIC also reach it on all ten (@tbl:recentop). FairTSK has a larger front than DNN+FDP (0.150) and FairTSK-0 (0.146) ($p_{Holm} = 0.28$ for both) and than Reweighing and adversarial debiasing ($p_{Holm} \leq 0.003$). The FDP-penalty families do not reach the target with the grid of the main comparison (FairTSK: accuracy 0.820, FDP 0.087): the squared penalty is too weak at $\lambda \leq 100$ and changes abruptly above it. With the extended grid ($\lambda \in \{300, 1000, 3000\}$, @tbl:gridext), DNN+FDP reaches test FDP 0.065 at accuracy 0.805 ($\lambda = 300$) and 0.002 at 0.754 ($\lambda = 1000$), against a majority rate of 0.752; FairTSK reaches 0.049 at 0.795 and 0.015 at 0.765.

**Table {#tbl:gridext}.** Sensitivity to a symmetric extension of the trade-off grids. Rule, fixed before the extension runs and applied with validation data only: if for some split no configuration of a family reaches validation FDP $\leq 0.05$ on a dataset, that family's grid is extended on all splits of the dataset by three stronger values ($\lambda_{\max} \times \{3, 10, 30\}$; Exponentiated Gradient: bound $\epsilon_{\min}/\{3,10,30\}$; adversarial debiasing: $\alpha_{\max} \times \{3,10,30\}$). Reweighing and Threshold Optimizer have no trade-off parameter. HV of the test front; mean rank among the ten families of this table over the eight datasets; Δ HV = FairTSK minus method, Wilcoxon over the eight datasets and Nadeau–Bengio over the 10 splits of Adult with *young*, each Holm-adjusted over the nine comparisons.

{{TABLE:gridext}}

![Mean ranks of the fairness-aware methods by dataset-level hypervolume (test fronts, lower is better), with the Nemenyi critical difference at α = 0.05.](figures/fig_cd.png){#fig:cd}

**Table {#tbl:interp}.** FairTSK versus interpretable fairness-aware models: test accuracy / FDP at the operating point ($\epsilon = 0.05$), HV of the test front and of the validation-selected front, and model size at the operating point (leaves; rules of the list including the default rule). Means over splits. Dataset-level differences FairTSK minus fair tree / FairCORELS: test-front HV +0.047 (90% CI [+0.006, +0.088]) / +0.063 ([+0.006, +0.119]), Holm-adjusted $p = 0.11$ for both; validation-selected fronts $p = 0.30$.

{{TABLE:interp}}

The fair decision tree reaches about the same front as FairTSK or a better one on Student, Default, Bank and Diabetes, and FairCORELS on Student, COMPAS (0.106 against 0.104), Default and Diabetes (on Bank it is lower, 0.084 against 0.095). On the datasets with many informative features they are clearly worse (test-front HV on Adult 0.354 for FairTSK against 0.225 and 0.180; Census-KDD 0.219 against 0.081 and 0.033; German 0.172 against 0.089 and 0.045), but across all eight datasets neither difference is significant after Holm adjustment ($p = 0.11$).

**Table {#tbl:continuous}.** FDP for the fuzzy group *young* versus continuous-attribute penalties (10 splits; means, standard deviations of HV 0.008–0.039). HV on the front of accuracy against FDP for *young*; operating point at $\epsilon = 0.05$; abs. corr(age): absolute correlation between test decisions and age. Δ HV = method minus DNN+FDP; $p_{Holm}$: Nadeau–Bengio test, Holm-adjusted over eight comparisons.

{{TABLE:continuous}}

The covariance and HGR penalties on age lower the overall age correlation of decisions to 0.022–0.032 but leave the gap for the young at 0.017–0.028; FDP lowers that gap to 0.014. None of the HV differences is significant (all $p_{Holm} \geq 0.23$). On Bank, FDP *increases* the age correlation of decisions from 0.055 to 0.086; @tbl:ageaxis shows that this is because it raises the advantage of the over-60s (DNN: from 0.268 to 0.323 above the overall rate, Nadeau–Bengio $p = 0.010$; FairTSK: 0.217 to 0.259, $p = 0.19$).

# S4. Where FDP moves disparity along the age axis

**Table {#tbl:ageaxis}.** Decision rate in each age band minus the overall decision rate (test data, means over 10 splits), without penalty ($\lambda = 0$) and with the FDP penalty for *young* ($\lambda = 10$). The last rows give the mean number of test instances per band; the German bands above 45 are small.

{{TABLE:ageaxis}}

# S5. Decomposition: further results

**Corollary S1 (Bound).** With $D := \max_{l}\bar{r}_{l} - \min_{l}\bar{r}_{l}$ and $TV(m^{G},m^{\neg G}) = \frac{1}{2}\sum_{l}|m_{l}^{G} - m_{l}^{\neg G}|$, $\mathrm{FDP}_{G}(\hat{y}) \leq TV\cdot D + \sum_{l}\bar{m}_{l}\,|r_{l}^{G} - r_{l}^{\neg G}|$. *Proof.* Choose $c$ as the midpoint of the $\bar r_l$ in $\mathcal R = \sum_l (m_l^G - m_l^{\neg G})(\bar r_l - c)$; the second term is the triangle inequality. $\square$ Hence $\mathrm{FDP}_G(\hat y) = 0$ if $r_l^G = r_l^{\neg G}$ for all $l$ and either $m^G = m^{\neg G}$ or all $\bar r_l$ are equal.

![Theorem 1 decomposition of the score-level gap (mean over splits) for the unconstrained model (Unc.), the rule-local penalty (Rule, λ = 30 and 100) and the total penalty (Total, λ = 10).](figures/fig_displacement.png){#fig:decomp}

**Table {#tbl:scoredec}.** Pearson correlation between the absolute score-level gap and the decision-level FDP over the trained TSK models of the main comparison (FairTSK, FairTSK-0, FairTSK-rule; all splits and penalty weights). On Diabetes both gaps are essentially zero.

{{TABLE:scoredec}}

**Table {#tbl:shift}.** Displacement across splits: change from the unconstrained FairTSK to FairTSK-rule (rule-local penalty (5)) on the same split, mean over splits (10; 5 for Diabetes and Census-KDD), with the paired Nadeau–Bengio corrected resampled $t$-test. Retained score gap: mean score-level gap of FairTSK-rule divided by that of the unconstrained model, computed from unrounded means over splits (not given where the unconstrained gap is below 0.005). Δ abs. score-level gap: change of the absolute score-level gap (negative = smaller gap). No adjustment for multiplicity.

{{TABLE:shift}}

**Table {#tbl:tost}.** Smallest change of the gap excluded by the corrected 90% interval, with and without the rule-local penalty (FairTSK-rule minus unconstrained FairTSK on the same split). Unconstr. gap: score-level gap of the unconstrained model. Δ gap: mean change of the signed score-level gap with its Nadeau–Bengio corrected 95% confidence interval; $d_z$: mean change divided by its standard deviation over splits. Margin $b$: the smallest equivalence margin for which the two one-sided corrected $t$-tests at level 0.05 (equivalently, the corrected 90% interval inside $[-b, b]$) would declare the change equivalent to zero at that margin; rel.: $b$ divided by the absolute unconstrained gap (not given where it is below 0.005). The last two columns give the same for decision-level FDP. Margins are reported rather than tested against a pre-specified bound, so the table states how small a change the data can exclude.

{{TABLE:tost}}

**Table {#tbl:completesens}.** Sensitivity of the classification of displacement as complete ($|\mathcal W| \leq w$ and at least a share $r$ of the score-level gap retained under the rule-local penalty) or partial, for the thresholds $r / w$ in the column heads; Section 6.3 uses 0.9 / 0.002. FairTSK, test data, means over splits; retained: score-level gap divided by that of the unconstrained model (not given where it is below 0.005 in absolute value).

{{TABLE:completesens}}

**Table {#tbl:r10agree}.** Agreement with the unconstrained FairTSK (U) of the same split on test data (Adult with sex and with *young*, COMPAS; 10 splits each, $L = 16$). U, other seed: unconstrained FairTSK with another initialisation and mini-batch order; rule-local, total and split-share penalties with $\lambda$ in parentheses. Corr.: Pearson correlation of the test scores; mean abs. score change: mean $|\hat y - \hat y_U|$; changed decisions: share of test instances whose decision at 0.5 differs from U. RL − U2: paired difference, rule-local minus other seed, with the Nadeau–Bengio corrected test.

{{TABLE:r10_agree}}

**Table {#tbl:r10lb}.** FairTSK with and without the load-balancing term of (3) ($\lambda_b = 0.1$ and 0), unconstrained and with the rule-local penalty ($\lambda = 100$); test data, means over 10 splits; $\mathcal R$, $\mathcal W$ and the gap at score level.

{{TABLE:r10_lb}}

**Table {#tbl:r12thresh}.** Decision-level gap of the unconstrained (U) and rule-local (RL, $\lambda = 100$) FairTSK at thresholds $t$ from 0.3 to 0.7, and the share of decisions that differ from U for RL and for U trained with another seed (U2); paired differences with Nadeau–Bengio 95% intervals. Test data, means over 10 splits.

{{TABLE:r12_thresh}}

**Table {#tbl:r12tau}.** Softmax temperature $\tau$ of (2): Theorem 1 decomposition (score level) of the unconstrained (U) and rule-local (RL, $\lambda = 100$) FairTSK, retained score-level gap, decision-level FDP and accuracy. Test data, means over 10 splits.

{{TABLE:r12_tau}}

**Table {#tbl:r12cov}.** Smallest rule coverage per group on test data, $\min_l m_l^G$ and $\min_l m_l^{\neg G}$ (mean and minimum over 10 splits), and the implied expected number of members of the smaller of the two groups in that rule per mini-batch (batch size × group mass × coverage; batch sizes 1024 on Adult and 64 on COMPAS).

{{TABLE:r12_cov}}

**Table {#tbl:nofnlwgt}.** Adult without the census sampling weight fnlwgt (FairTSK, test data, means over 10 splits; $\mathcal R$, $\mathcal W$ and the gap at score level).

{{TABLE:nofnlwgt}}

**Calibration.** Without a penalty, FairTSK and the DNN are equally well calibrated (ECE 0.010–0.012 on Adult, 0.035–0.038 on COMPAS). The parity penalty worsens calibration within groups for both, as expected when parity is enforced against unequal base rates: on Adult the within-group ECE rises from 0.016–0.019 to 0.066–0.106 at $\lambda_f = 10$, while the overall ECE stays below 0.02 (@tbl:calboot).

**Table {#tbl:calboot}.** Calibration and bootstrap variability of the decomposition (test data, means over 10 splits). ECE: expected calibration error (15 bins), overall and within the crisp group and its complement; bootstrap s.d.: over 1,000 test-set resamples for the fixed trained model.

{{TABLE:B4}}

**Table {#tbl:adultagedec}.** Theorem 1 decomposition for the fuzzy group *young* on Adult (FairTSK, test data, means over 10 splits; $\mathcal R$, $\mathcal W$ and the gap at score level).

{{TABLE:adultage_dec}}

**Table {#tbl:plainreal}.** Plain protocol on real data: FairTSK trained with the log-loss and the rule-local penalty only, 100 epochs, last iterate, no early stopping (test data, means over 10 splits).

{{TABLE:plainreal}}

**Table {#tbl:moe}.** Mixtures of experts instead of fuzzy antecedents (16 experts; linear softmax gate with sigmoid-linear experts, or MLP experts with one hidden layer of 16 ReLU units and top-2 gating; load balancing, sparsity and training protocol of FairTSK; test data, means over splits). Each cell: $\mathcal R$ / $\mathcal W$ (score level) / decision-level FDP / total compensation $C_{RW}$ (Section 6.6 of the main article). Under the rule-local penalty the shift of $\mathcal R$ is significant for both models on Adult, Adult with *young*, COMPAS and Census-KDD (paired Nadeau–Bengio $p \leq 0.013$; results/tables/moe_shift.csv in the code archive). With top-2 gating an expert can receive no members of a group; its group rate is then undefined and set to zero, which changes the split between $\mathcal R$ and $\mathcal W$ for that expert, its shares and the penalty values, but not the sum $\mathcal R + \mathcal W$ (Theorem 1 holds for any value of an undefined rate).

{{TABLE:moe3}}

**Table {#tbl:r6dec}.** Fit and decomposition of first-order (FairTSK, $\lambda_f = 0$), rule-local (FairTSK-rule, $\lambda = 100$) and zero-order (FairTSK-0, $\lambda_f = 0$) rule bases (test data, means over 10 splits; s.d. of the log-loss at most 0.007). Cons. norm (mean ± s.d.): usage-weighted Euclidean norm of the consequent slopes per standard deviation of each input. $\mathcal R$ / $\mathcal W$ at score level with the midpoint weights of (4); reference ¬G: rates of ¬G in $\mathcal R$ and coverage of G in $\mathcal W$; reference G: the converse. All three sum to the gap.

{{TABLE:r6dec}}

**Sanity checks.** In the three audited models of @mtbl:audit, the rule shares sum to the directly computed score-level gap to four decimals, and the bound of Proposition 3 held in all 980 synthetic runs (largest ratio of deviation to bound 0.67). Lemma 1, Proposition 3 and Corollary 2 were also checked numerically on 2,000 random instances without violation. These checks verify the code, not the results.

# S6. Synthetic study: design and alignment of Theorem 2 with training

**Table {#tbl:synthcount}.** Runs of the synthetic study of Section 6.4 (seeds 0–6, seven runs per configuration and training mode). Zero-order rule bases have constant consequents, so $\mathcal W = 0$ without a penalty; their excess risk $\hat\varepsilon_0$ bounds $\varepsilon_\Omega$ of Theorem 2. Not included: the 80 alignment runs and the intermediate configurations reported below.

{{TABLE:synthcount}}

**Table {#tbl:synthgap}.** Synthetic configurations with zero-order excess risk between the design points of Section 6.4 ($\rho = 0.6$, mean ± s.d. over 5 seeds, rule-local penalty $\lambda = 100$). Centres frozen: Gaussian centres fixed at their k-means++ initialisation, widths, feature gates and consequents trained; frozen: centres, widths and gates fixed. $\hat\varepsilon_0$: excess risk of a zero-order rule base with the same $L$ and antecedent mode; retained gap = $\Delta_\lambda/\Delta_0$ at score level.

{{TABLE:synthgap}}

**Table {#tbl:synthrho}.** Synthetic study, linear scenario: dependence on $\rho$, the share of group information in the inputs (mean ± s.d. over 7 seeds; $\rho = 0$ is omitted because the unconstrained gap is then near zero and the ratio is undefined).

{{TABLE:synthrho}}

**Table {#tbl:align}.** Synthetic data ($\rho = 0.6$, trainable antecedents, rule-local penalty $\lambda = 100$, mean over 5 seeds). "Plain": log-loss and rule-local penalty only, 100 epochs, last iterate; "regularised": objective (3) with early stopping. $\Psi(f')$ and $\delta$: regulariser value of the zero-order reference and optimisation gap of Corollary 3 (both in nats), with $\Omega(f') = 0$ as Lemma 1(b) requires; certificate: the bound of Corollary 3 on $|\Delta_G(\hat f) - \Delta_G(\eta)|$. The certificate is computed with $\delta$ measured after training, so it cannot fail; the table is an accounting of how much of it the regulariser and the optimisation gap use. The largest ratio of deviation to certificate was 0.21.

{{TABLE:align}}

**Table {#tbl:alignguar}.** What Corollary 3 guarantees for the runs of @tbl:align. Certificate as in @tbl:align (mean over seeds); guaranteed gap and guaranteed routing: minimum–maximum over the seeds of the per-run lower bounds $[|\Delta_G(\eta)| - \text{certificate}]_+$ on $|\Delta_G(\hat f)|$ and $[|\Delta_G(\eta)| - \text{certificate} - \sqrt{\tilde\varepsilon/\lambda}]_+$ on $|\mathcal R(\hat f)|$ (Corollary 3 with Theorem 2(ii) and (iv)); 0 means that the bound is vacuous. Observed $\mathcal R$: routing term after training, mean over seeds ($|\Delta_G(\eta)| = 0.22$ in the linear and 0.20 in the nonlinear scenario).

{{TABLE:alignguar}}

**Table {#tbl:decbound}.** Decision-level bound of Proposition 6 for the rule-local runs of @tbl:align (threshold 0.5; test data regenerated with the seeds of the runs). Deviation: $|\Delta_G(d_{0.5}(\hat f)) - \Delta_G(d_{0.5}(\eta))|$, mean and maximum over seeds; bound: the right-hand side of Proposition 6 with the measured excess risk, minimised over $a$ (mean over seeds); margin term: $P_G(|\eta - 0.5| < a) + P_{\neg G}(|\eta - 0.5| < a)$ at that $a$; share within $a$: fraction of the population with $|\eta - 0.5| < a$. The bound holds in every run but is not informative.

{{TABLE:decbound}}

# S7. Compensation under the total, share and split-share penalties

**Table {#tbl:cmin}.** Compensation with the centring of Section 4.4 ($c = \mathbb E[f]$) and the convention-free $C_{\min} = \min_c \sum_l |s_l(c)| - |\Delta_G|$, FairTSK on Adult (sex) and Adult with *young*, $\lambda \in \{3, 10, 30\}$ (test data, means over 10 splits; the models are those of @tbl:pen3bylam, retrained with the same seeds, which reproduces their $C$ to $10^{-7}$).

{{TABLE:cmin}}

**Table {#tbl:pen3bylam}.** FairTSK with the total penalty $\lambda\Delta_G^2$ (T), the share penalty $\lambda\Omega_S$ (S) and the split-share penalty $\lambda\Omega_{RW}$ (RW) at each grid value (test data, means over splits). $C_{RW}$: total compensation (7); $C$ S: compensation between rules (7) under the share penalty; $E$ S: $|\mathcal R| + |\mathcal W| - |\Delta_G|$, the compensation between the routing and the within-rule term, under the share penalty; gap: absolute score-level gap. $p$: paired Nadeau–Bengio test over splits, total minus split-share; not adjusted for multiplicity.

{{TABLE:pen3_bylam}}

**Table {#tbl:hvdiff}.** Split-share minus total penalty on FairTSK, per dataset (test data; the operating point at $\epsilon = 0.05$ as in @mtbl:pen3): mean paired difference over splits with its Nadeau–Bengio corrected 95% confidence interval for the HV of the test front, the HV of the validation-selected front, accuracy and decision-level FDP at the operating point; rel.: difference in test-front HV divided by the HV of the total penalty. No margin was fixed in advance, so the intervals state which differences the data do and do not exclude; they are not tests of equivalence or non-inferiority.

**Table {#tbl:r10sub}.** Subgroup disparity on a partition that the model did not learn: 16 k-means cells fitted on the training inputs of each split. Subgroup mean: mean over cells of the absolute decision-level gap in the cell, weighted by the cell's share of the test data; subgroup max: largest product of a cell's share and its absolute gap, a cell-wise analogue of the subgroup unfairness of Kearns et al. [@kearns], which compares a subgroup's rate with the overall rate. $C_{RW}$ as in Section 6.6. T − RW: paired difference, total minus split-share penalty, with the Nadeau–Bengio corrected $p$ (not adjusted for multiplicity). Test data, means over 10 splits.

{{TABLE:r10_sub}}

**Table {#tbl:r12cells}.** Within-cell decision-level gap (cell-weighted mean of the absolute gap between $G$ and $\neg G$) on k-means partitions with 8–64 cells fitted on training inputs and on predefined intersectional subgroups (Adult with sex: race, White or not, × age band ≤ 30, 31–50, > 50; Adult with *young*: sex × race; COMPAS: sex × age band < 25, 25–45, > 45), for the unconstrained model (U) and the total (T) and split-share (RW) penalties. T − RW: paired difference with Nadeau–Bengio 95% interval and $p$, not adjusted for multiplicity. Test data, 10 splits.

{{TABLE:r12_cells}}

**Max-share penalty.** $\Omega_{RW}$ squares an $\ell_1$ norm of the shares. Where it is differentiable and non-zero, a stationary point of $\mathcal L_{\log} + \lambda\Omega_{RW}$ is a stationary point of $\mathcal L_{\log} + \lambda'\sqrt{\Omega_{RW}}$ with $\lambda' = 2\lambda\sqrt{\Omega_{RW}}$, and conversely, so as $\lambda$ and $\lambda'$ range over $(0, \infty)$ the two families of objectives have the same stationary points where $\Omega_{RW} > 0$; the square changes how $\lambda$ maps to solutions, and it makes the penalty comparable in scale with $\lambda\Delta_G^2$. A max-share penalty $(\max_l \max(|\rho_l|,|\omega_l|))^2$ bounds every routing and within share but bounds $C_{RW}$ only by $2L$ times its square root. On the same three datasets ($\lambda$ from $10^2$ to $3 \times 10^4$) it also kept $C_{RW} \leq 0.002$ and traced about the same trade-off (Adult: accuracy 0.829 at FDP 0.013, against 0.832 at 0.012 for the split-share penalty at $\lambda = 10$; Adult with *young*: 0.831 at 0.112 against 0.836 at 0.119; @tbl:r10max), with $\lambda$ two to three orders of magnitude larger.

**Table {#tbl:r10max}.** The max-share penalty $\lambda(\max_l\max(|\rho_l|,|\omega_l|))^2$ against the split-share penalty (test and validation data, means over 10 splits). Abs. score gap: absolute score-level gap.

{{TABLE:r10_max}}

# S8. Rule-level audit: proxy removal, compaction and stability

**Table {#tbl:proxy}.** Adult with and without marital status and relationship (first-order FairTSK, test data, means over 10 splits, all s.d. below 0.01). Last columns: AUC for sex of the normalised firing of the four rules with the largest absolute share (selected on validation data; AUC on test data) versus the other twelve, and single-feature AUC for sex of the three most relevant features of those four rules versus all features.

{{TABLE:proxy}}

**Table {#tbl:compact}.** Compact rule bases with $k = 3$ antecedents per rule, ranked by $\varrho_{lj}$ (unconstrained and $\lambda_f = 10$ models, 3 splits). Fidelity: agreement of test decisions with the full model; abs. Δgap: absolute change of the score-level gap; contribution corr.: correlation of the 16 centred rule shares before and after compaction; top-4 overlap: share of the four largest-share rules that remain among the four largest. Active rules and consequent weights: selected first-order models.

{{TABLE:compact}}

Compact rule bases keep the decisions of first-order models (mean fidelity 0.983) and the total gap (mean absolute change 0.004), but not the rule-level attribution: the shares correlate at 0.86 (first-order) and 0.53 (zero-order), the four largest-share rules are preserved in 82% and 52% of cases, and for zero-order models on Bank and Adult the correlation is −0.01 and 0.12. Ranking antecedents by $\varrho_{lj}$ instead of the non-identifiable gate leaves first-order fidelity unchanged (0.983 versus 0.984) and raises zero-order fidelity from 0.859 to 0.880. Compacting the consequents instead (the five terms with the largest $|a_{lj}|\,\mathrm{sd}(x_j)$ per rule) is less faithful (fidelity 0.84, share correlation 0.69, top-4 overlap 0.61) than compacting the antecedents (0.98, 0.87, 0.78 on this comparison, which uses splits 0–4 and $\lambda_f \in \{0, 10\}$, whereas @tbl:compact averages over its own runs: 0.983, 0.86, 0.82), and compacting both is worse still (0.83, 0.58, 0.53). Audits should therefore be computed on the full model.

**Table {#tbl:stability}.** Stability of the feature-level attribution. Each rule's centred share is distributed over its features in proportion to the normalised $\varrho_{lj}$, giving a profile $\phi_j$ that sums to the gap and does not depend on the numbering of the rules; for the fair tree, each leaf's share is distributed equally over the features on its path. Spearman: mean pairwise rank correlation of $|\phi_j|$; top-5: mean pairwise overlap of the five features with the largest $|\phi_j|$, across 5 splits ($L = 16$) and across $L \in \{8,16,32\}$; chance top-5 $= 5/d$. $\lambda = 10$ for FairTSK corresponds to $\theta = 0.3$ for the tree (depth 4).

{{TABLE:stability}}

The five features that carry most of the gap agree across splits in 50–100% of cases without a penalty (32–82% with $\lambda_f = 10$), against 1–56% by chance, and across rule-base sizes in 68–97% (59–89%). Without a penalty the fair tree's attributions are less stable on six of eight datasets, equally stable on Adult and more stable on Diabetes; with the penalty the comparison is mixed.

# S9. Ablation and computational cost

Each epoch of FairTSK costs $O(nLd)$ time and $O(BL + Ld)$ memory per mini-batch of size $B$, with $L(4d + 1)$ parameters: (2) evaluates $L \times d$ standardised distances per sample, the consequents are $L$ inner products of length $d$, and the softmax and the regularisers of (3) add $O(L)$ and $O(Ld)$.

**Table {#tbl:ablation}.** Ablation (mean over 3 splits): accuracy at $\lambda_{f} = 0$, FDP at $\lambda_{f} = 10$, and normalised entropy of mean rule usage (1 = uniform) at $\lambda_{f} = 0$.

{{TABLE:B2}}

Accuracy without a penalty changes by at most 0.4 points when the number of rules varies from 4 to 64 or the temperature or the gates change; FDP under $\lambda_f = 10$ varies by up to 0.009 on Adult. Without load balancing the normalised entropy of rule usage falls from 1.00 to 0.56 on Adult and 0.75 on Bank, i.e. a few rules absorb most samples, which makes an audit less informative.

**Table {#tbl:scaling}.** Seconds per epoch (mean of 3 epochs, one CPU thread, batch size 1024) on Census-KDD.

{{TABLE:scaling}}

On Census-KDD ($d = 469$), the epoch time with 16 rules grows from 0.043 s at $n = 10{,}000$ to 0.726 s at $n = 179{,}571$, a factor of 16.9 for a 17.96-fold increase in $n$; at full size it is close to that of the DNN (0.696 s). Quadrupling the rules to 64 multiplies the epoch time by 1.66. On synthetic data with $n = 20{,}000$, increasing $d$ 32-fold from 25 to 800 multiplies it by 2.9 (@fig:scaling). A grid-partitioned ANFIS with three terms per input would need $3^{86} \approx 10^{41}$ rules on Adult.

![Training time per epoch versus the number of instances (Census-KDD, d = 469) and versus input dimension (synthetic, n = 20,000), log–log axes.](figures/fig_scaling.png){#fig:scaling}

# S10. Replication on Folktables ACSIncome and ACSEmployment

The ACSIncome task of Folktables [@ding] was built with folktables 0.0.12 from the 2018 American Community Survey 1-year person file for California (195,665 persons; the Folktables filter keeps persons over 16 with income above 100 USD and positive working hours; favourable outcome: income above 50,000 USD, base rate 0.41). Inputs: age, class of worker, education, marital status, occupation, place of birth, relationship, hours worked per week, race and (for the group *young*) sex; categorical codes are one-hot encoded (about 780 encoded features). The protected group is sex (women; sex is then not an input) or the fuzzy group *young* of Section 3 (age is then not an input). The subsampling is that of Census-KDD, with 10 random splits instead of 5, each with stratified subsamples of 60,000 training, 20,000 validation and 20,000 test instances, FairTSK with $L = 16$ and the regularisers and early stopping of Section 5.

**Table {#tbl:acsdisp}.** Displacement on ACSIncome (FairTSK, test data, means over 10 splits). U: unconstrained; RL: rule-local penalty; T: total penalty. $\mathcal R$, $\mathcal W$ and the gap at score level; retained: score-level gap divided by that of U. Corr. with U and changed decisions: agreement with U of the same split, as in @tbl:r10agree. Paired tests, including agreement relative to the reseeded model, are in @tbl:acstest.

{{TABLE:acs_disp}}

**Table {#tbl:acstest}.** Paired changes from U of the same split on ACSIncome (models as in @tbl:acsdisp), with the Nadeau–Bengio corrected $p$. 90% CI of Δ score gap: corrected 90% confidence interval of the change of the signed score-level gap; rel.: its largest absolute end divided by the absolute score-level gap of U. Δ corr. and Δ changed decisions vs U2: paired difference from the reseeded unconstrained model in the correlation with U and in the share of decisions that differ from U.

{{TABLE:acs_test}}

**Table {#tbl:acscomp}.** Total (T), share (S, $\lambda = 10$ only) and split-share (RW) penalties on ACSIncome (FairTSK, test data, means over 10 splits). $C_{RW}$ as in Section 6.6 of the main article; within-cell gap: mean over 16 k-means cells of the absolute decision-level gap, weighted by the cell's share, as in @tbl:r10sub. $p$: paired Nadeau–Bengio test, total minus split-share; not adjusted for multiplicity.

{{TABLE:acs_comp}}

**Further Folktables settings.** ACSIncome for New York and Texas and ACSEmployment for California were built in the same way (data/README.md of the code archive) and run with the same protocol, with sex as protected group; the mixture of experts with a linear softmax gate of @tbl:moe (unconstrained, rule-local penalty $\lambda = 100$, total penalty $\lambda = 10$) was run on all Folktables settings. On ACSEmployment the favourable rates of women and men differ (0.42 and 0.49), but the score-level gap of the unconstrained model is only 0.005, so displacement is not defined there; the task is informative only about compensation.

**Table {#tbl:acsxdisp}.** Displacement on all Folktables settings (FairTSK, test data, means over 10 splits). U: unconstrained; RL: rule-local penalty at $\lambda$; retained: score-level gap divided by that of U; 90% CI of Δ gap: Nadeau–Bengio corrected interval of the change of the signed score-level gap and, in parentheses, its largest absolute end relative to the absolute gap of U; changed decisions: share of decisions that differ from U for RL and for U trained with another seed (U2), with the paired corrected $p$.

{{TABLE:acsx_disp}}

**Table {#tbl:acsxcomp}.** Total (T) and split-share (RW) penalties on all Folktables settings (FairTSK, test data, means over splits): accuracy, decision-level FDP, absolute score-level gap, total compensation $C_{RW}$ (paired corrected $p$, T minus RW) and within-cell gap on 16 k-means cells.

{{TABLE:acsx_comp}}

**Table {#tbl:acsxmoe}.** Mixture of experts with a linear softmax gate on the Folktables settings (test data, means over 10 splits): decomposition of the unconstrained model (U) and of the rule-local penalty (RL, $\lambda = 100$), retained score-level gap, shift of $\mathcal R$ with the paired corrected $p$, and FDP and accuracy of U, RL and the total penalty at $\lambda = 10$.

{{TABLE:acsx_moe}}

**Table {#tbl:acsxshift}.** Where the decisions change on the Folktables settings: rule-local (λ = 30, 100) minus unconstrained FairTSK of the same split, in accuracy, AUC and mean score of each group, and the share of decisions in each group that differ from the unconstrained model, for the rule-local model and for a reseeded unconstrained model (U2). Test data, means over 10 splits.

{{TABLE:acsx_shift}}

