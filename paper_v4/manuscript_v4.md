---
title: "Disparity displacement: when within-component fairness constraints fail in Takagi–Sugeno–Kang and mixture-of-experts classifiers"
---

**Rahib Imamguluyev**¹\*, **Nail Abbasov**², **Maleyka Abbasova**²

¹ Department of Information Technologies, Baku Business University, 88A H. Zardabi Str., Baku AZ1122, Azerbaijan

² Department of Humanities, Baku Business University, 88A H. Zardabi Str., Baku AZ1122, Azerbaijan

\* Corresponding author: rahib.aydinoglu@gmail.com

ORCID: R. Imamguluyev https://orcid.org/0000-0002-3998-7901; N. Abbasov https://orcid.org/0000-0002-2713-8697; M. Abbasova https://orcid.org/0000-0002-5003-4677

# Abstract

Requiring fairness within each component of a model is a learned form of conditional statistical parity. For classifiers with learned routing, such as Takagi–Sugeno–Kang (TSK) rule bases and mixtures of experts, we show when it fails and how to avoid it. The demographic-parity gap of any convex mixture splits exactly into a routing term and a within-component term. Penalising only the within-component term can leave the gap intact: the model re-routes the groups. We give a sufficient condition for this disparity displacement, covering regularised, approximately trained models. With known Bayes scores, displacement was complete with trainable antecedents and enough components, and absent with one. On Adult, the within-component penalty left the decision-level gap at 0.187 against 0.189 for sex and at 0.189 against 0.191 for the fuzzy group *young*; two mixtures of experts behaved alike. A penalty on the whole gap removes it partly by compensation: components that favour and disfavour the group cancel; on Adult with *young* the absolute shares sum to fourteen times the remaining score-level gap (seven under the most favourable centring). A split-share penalty that bounds every component's routing and within-component share removed this compensation where it was large, including compensation inside components, and reduced it on most others; on eight datasets we detected no loss in the accuracy–fairness trade-off. Groups may be crisp or fuzzy (fuzzy demographic parity). The fuzzy measurement classifier was no better than a neural network with the same penalty or five recent fairness losses.

**Keywords:** Algorithmic fairness; Mixture of experts; Takagi–Sugeno–Kang fuzzy systems; Disparity decomposition; Fuzzy demographic parity; Explainable artificial intelligence

# 1. Introduction

Machine-learning models inform credit, hiring, insurance, criminal-justice and clinical decisions, and regulators increasingly require them to be explainable and non-discriminatory (European Parliament and Council of the European Union 2024). Fairness-aware learning formalises group criteria such as demographic parity and enforces them by pre-processing, constrained training or post-processing (Zafar et al. 2017; Mehrabi et al. 2021; Pessach and Shmueli 2022; Agarwal et al. 2018; Zhang et al. 2018). Interpretable fuzzy modelling builds rule bases whose antecedents are linguistic terms, so that a prediction can be traced to a few IF–THEN statements (Alonso Moral et al. 2021; Gacto et al. 2011; Casillas et al. 2003; Mendel 2017), in line with the argument that high-stakes decisions should rest on interpretable models (Rudin 2019). Combining the two raises two questions that neither line of work answers on its own.

**Does treating similar individuals alike remove group disparity?** A common response to proxy discrimination is to require parity *within* strata of legitimate factors, i.e. conditional statistical parity (Kamiran et al. 2013; Corbett-Davies et al. 2017). In a rule-based model the rules are natural strata, and it is tempting to require that individuals who match the same rule be treated alike. It has long been known that models can reconstruct a protected attribute from correlated features (Pedreschi et al. 2008; Lipton et al. 2018) and that constraints on coarse groups can be satisfied while finer subgroups are treated unequally (Kearns et al. 2018). We study the within-component constraint as a natural candidate for models with learned components, not as established practice. What is missing is a statement of *when* a within-stratum constraint fails if the strata are learned by the model itself, and a measurement device that shows the failure.

**Who is in the protected group?** Group criteria assume a crisp partition, for example age ≤ 25 (Le Quy et al. 2022). The threshold is a convention, and the measured gap of a fixed classifier can change abruptly when it moves. Continuous attributes have been handled with dependence measures such as covariance (Zafar et al. 2017) or the Hirschfeld–Gebelein–Rényi (HGR) correlation (Mary et al. 2019), but these penalise dependence on the attribute as a whole, not a disparity against a named group. A fuzzy protected group keeps the semantics of a group comparison and states the group as a linguistic term with an explicit membership function that a regulator can inspect and change.

To measure this failure we use a Takagi–Sugeno–Kang (TSK) rule base (Takagi and Sugeno 1985), whose rules are learned, soft strata. The contributions are:

1. **Rule-level decomposition.** For any convex mixture of component scores, and in particular for a TSK rule base, the parity gap splits into routing and within-rule terms (Theorem 1), with per-rule shares that do not depend on a common shift of the rule outputs.
2. **Disparity displacement.** A sufficient condition (Theorem 2, Corollary 3) shows that a rule-local penalty cannot move the group gap far from the Bayes gap when a rule base without within-rule disparity is nearly Bayes-optimal, including for regularised and approximately trained models; with a single rule, the rule-local and the group penalty coincide (Corollary 2).
3. **Fuzzy demographic parity (FDP).** Parity with respect to a protected group given by a membership function. FDP is soft-group demographic parity (Jiang et al. 2022; Buyl et al. 2024) with the membership as the soft feature, and its plug-in estimator coincides with the probability-weighted estimator used for unobserved protected classes (Chen et al. 2019; Kallus et al. 2022), see Remark 1; we do not claim a new parity criterion. What FDP adds is an explicit, linguistic specification of the group that the decomposition can use.
4. **Penalties that use the decomposition.** The total parity penalty can close the gap by compensation between components. A penalty on whole component shares removes compensation between components but not inside them; a split-share penalty bounds the gap, the routing and within-component terms and every component's share in both (Proposition 4, Corollary 4). Empirically it removes the compensation on the datasets where it is large and reduces it on most others, and we detected no loss in the trade-off relative to the total penalty (Section 6.6).
5. **An empirical study** on eight public datasets, with the fuzzy group tested on three of them, and a synthetic benchmark with known Bayes scores, with dataset-level statistics; thirteen fairness-aware comparators on all eight datasets (four classical methods, DNN+FDP, five recent in-processing losses from four families, a fair decision tree, fair rule lists and Exponentiated Gradient with a LightGBM base learner); continuous-attribute penalties on two datasets; two mixtures of experts as architectural controls; and a rule-level audit of Adult.

The fairness-aware TSK classifier, called FairTSK below, serves as the measurement device; it is not proposed as a more accurate classifier, and its trade-off is not distinguishable from that of a neural network trained with the same penalty (Section 6.1). The result concerns fairness constraints, not the classifier. The contribution is the decomposition, the characterisation of a failure mode of local fairness constraints, a penalty that closes the gap without compensation and the explicit specification of fuzzy protected groups, together with their empirical test; their scope and limits are discussed in Section 7.

Section 2 reviews related work, Section 3 develops FDP, Section 4 the model, the decomposition, the displacement result and the decomposition-based penalties, Section 5 the experimental protocol and Section 6 the results; Section 7 discusses limitations and Section 8 concludes. Additional results, proofs of auxiliary statements and all tables not needed for the argument are in Online Resource 1 (Sections S1–S9, Tables S1–S35, Figs. S1–S3).

# 2. Related work

**Fairness-aware classification.** Group criteria compare decision or error rates across groups (Mehrabi et al. 2021; Pessach and Shmueli 2022; Caton and Haas 2024; Jui and Rivas 2024). Pre-processing reweights or transforms the data (Kamiran and Calders 2012); in-processing changes the objective (Wan et al. 2023), through covariance constraints (Zafar et al. 2017), reductions to cost-sensitive learning (Agarwal et al. 2018), adversaries that predict the protected attribute (Zhang et al. 2018) or HGR penalties for continuous attributes (Mary et al. 2019). Generalized demographic parity extends parity to continuous sensitive attributes (Jiang et al. 2022), and fairret expresses parity for soft, real-valued sensitive features as differentiable regularisers (Buyl et al. 2024); a recent benchmark (Han et al. 2024) compares parity-gap regularisers, such as the one used as a baseline by Chuang and Mroueh (2021), kernel-dependence regularisers based on the Hilbert–Schmidt independence criterion, HSIC (Li et al. 2022), and adversarial regularisers under one protocol; post-processing adjusts group-specific thresholds (Hardt et al. 2016). Interpretable-by-design methods impose parity on rule lists (Aïvodji et al. 2021) and decision trees (Barata et al. 2024), and FairMOE combines interpretable and black-box experts (Germino et al. 2024). Fair representation learning maps inputs to an intermediate representation from which group membership is hard to recover (Zemel et al. 2013); the normalised firing of a rule base is such a learned representation, and Theorem 2 concerns what happens when it is *not* constrained. None of these methods attributes a parity gap exactly to the components of the model.

**Proxies, strata and subgroups.** Redundant encodings let a model discriminate without the protected attribute (Pedreschi et al. 2008). Lipton et al. (2018) showed that parity enforced without access to the protected attribute at prediction time is achieved through proxies of it and can induce discrimination within groups; Kearns et al. (2018) showed that parity on coarse groups can hide disparity on subgroups (fairness gerrymandering). Conditional statistical parity requires parity within strata of legitimate factors (Kamiran et al. 2013; Corbett-Davies et al. 2017). Kamiran et al. (2013) split a gap into an *explainable* part, carried by explanatory attributes fixed in advance, and an *illegal* part within their strata, and Kamiran et al. (2010) relabel the leaves of a learned decision tree to reduce discrimination. Theorem 1 has the same between/within form, but its strata are not legitimate factors fixed in advance: they are chosen by the optimiser and can be proxies of the group. A routing gap is then not explainable in that sense, and a constraint that leaves it free does not implement conditional parity on legitimate factors. Individual fairness (Dwork et al. 2012) bounds group parity by how far apart the groups' distributions are. In federated learning, fairness on every client does not imply fairness of the global model (Wang et al. 2024), and the global disparity has been decomposed into components shared and unique to the clients (Hamman and Dutta 2024). Mixtures of experts have been trained with parity penalties on the mixed output (Sharma et al. 2023), and unbalanced routing of subgroups to experts has been reported as a source of bias (Hwang 2026). FairMoE-Health (Wang and Yang 2026) measures the demographic imbalance of expert assignments by a routing-disparity metric and debiases the gating network adversarially, and FairSMOE (Yang et al. 2025) redesigns sparse routing for several sensitive attributes at once. These works act on the router or on the mixed output; none decomposes the parity gap into routing and within-expert parts or studies what a constraint within the experts does to the gap. In federated learning the partition into clients is fixed; in a rule base or a mixture of experts the partition is learned, and this is what lets a model satisfy a within-component constraint by re-routing the groups. Our displacement result is a precise instance of these concerns for a particular local constraint: parity within *learned*, soft strata, the rules of a mixture model. What the result adds is the condition under which it must occur, its exact measurement and its test where the Bayes score is known.

**Attributing disparities.** Decomposing a difference of group means into composition and treatment effects is standard in economics as the Oaxaca–Blinder decomposition (Oaxaca 1973; Blinder 1973) and has been revisited for causal disparity analysis (Opacic et al. 2026); Theorem 1 is of this algebraic type. That an aggregate gap and the gaps within strata can differ, even in sign, is the composition effect behind Simpson's paradox, classically illustrated by graduate admissions (Bickel et al. 1975). Post-hoc methods explain individual predictions in terms of features (Ribeiro et al. 2016; Lundberg and Lee 2017; Guidotti et al. 2018), and Shapley-value methods attribute a model's parity gap to input features (Begley et al. 2020). These answer which *features* carry a gap; Theorem 1 answers which *components of the model* carry it and whether it arises between or within them, which is what a within-component constraint changes.

**Fuzzy rule-based classifiers and fairness.** ANFIS (Jang 1993) uses grid partitions whose size grows exponentially with $d$; prototype-based TSK models trained by mini-batch gradient descent scale linearly (Wu et al. 2020; Cui et al. 2021; Zhou et al. 2017; Talpur et al. 2023). Interpretability of rule bases has been studied through complexity and semantic indices (Gacto et al. 2011; Guillaume 2001; Gacto et al. 2010; Alonso Moral et al. 2021). Fairness objectives have entered fuzzy rule-based classification only recently. Konishi et al. (2026) evolve fuzzy rule-based classifiers with multi-objective fuzzy genetics-based machine learning that optimises accuracy and fairness jointly, and analyse the rules of the resulting models; Krasanakis and Papadopoulos (2024) evaluate fairness *statements* in Basic fuzzy logic with crisp groups; Shah et al. (2025) use differentiable fuzzy implications with saliency maps to penalise a network's reliance on biased features. The present paper differs from these works in defining the protected group itself by a membership function and in decomposing the parity gap of a trained rule base into routing and within-rule parts. The first author's earlier conference paper (Imamguluyev 2025) argued qualitatively for combining fuzzy logic and deep learning for explainability and contains neither the fairness formulation nor the results of this paper.


# 3. Fairness with respect to fuzzy protected groups

Let $(X,Z,Y)$ be drawn from a distribution $P$, where $X \in \mathbb{R}^{d}$ are the model inputs, $Z$ is a sensitive variable (numeric, such as age, or categorical, such as sex) that is not an input, and $Y \in \{0,1\}$ is the label, with $Y = 1$ the favourable outcome. The definitions apply to any function $h$ of $X$ with values in $[0,1]$: to scores $\hat y$ and to decisions $\mathbf{1}[\hat{y} \geq 0.5]$ alike. All statements hold verbatim for the empirical distribution of a sample.

**Definition 1 (Fuzzy protected group and fuzzy demographic parity).** A fuzzy protected group $G$ is a fuzzy set on the range of $Z$ with membership function $\mu_G$; write $\mu := \mu_G(Z)$ and $\pi := \mathbb{E}[\mu]$, and assume $0 < \pi < 1$. The group expectations and the parity gap are
$$\mathbb{E}_{G}[h] := \frac{\mathbb{E}[\mu\, h(X)]}{\pi},\qquad \mathbb{E}_{\neg G}[h] := \frac{\mathbb{E}[(1 - \mu)\, h(X)]}{1 - \pi},\qquad \Delta_{G}(h) := \mathbb{E}_{G}[h] - \mathbb{E}_{\neg G}[h],\qquad\qquad(1)$$
and $\mathrm{FDP}_{G}(h) := |\Delta_{G}(h)|$. We call $\Delta_G(\hat y)$ the *score-level* and $\Delta_G(\mathbf{1}[\hat{y} \geq 0.5])$ the *decision-level* gap; all tables report decision-level FDP.

$\mathbb{E}_G$ is the expectation under $P$ weighted by $\mu$, i.e. Zadeh's probability of a fuzzy event (Zadeh 1968) normalised to a conditional expectation: a person with membership 0.4 contributes with weight 0.4 to the group mean and 0.6 to the complement mean. Intersectional groups are formed with a t-norm, $\mu_{G_1 \cap G_2} = T(\mu_{G_1},\mu_{G_2})$, which recovers the usual subgroup for crisp memberships.

**Proposition 1 (Basic properties).** For $h$ with values in $[0,1]$: (i) if $\mu \in \{0,1\}$ almost surely, $\mathrm{FDP}_{G}(h)$ is the classical demographic-parity difference of $h$; (ii) $0 \leq \mathrm{FDP}_{G}(h) \leq 1$; (iii) $\Delta_{\neg G} = -\Delta_{G}$, so FDP does not depend on which of the two groups is called protected.

*Proof.* (i) For crisp $\mu$, $\mathbb{E}[\mu h]/\pi = \mathbb{E}[h \mid \mu = 1]$, and likewise for the complement. (ii) Both terms of (1) are averages of values in $[0,1]$. (iii) Exchange $\mu$ and $1 - \mu$. $\square$

**Proposition 2 (Covariance form).** For integrable $h$, $\Delta_{G}(h) = \mathrm{Cov}(\mu,h)/(\pi(1 - \pi))$; hence $\mathrm{FDP}_{G}(h) = 0$ if and only if $\mu$ and $h$ are uncorrelated.

*Proof.* $\mathbb{E}[\mu h]/\pi - (\mathbb{E}[h] - \mathbb{E}[\mu h])/(1 - \pi) = (\mathbb{E}[\mu h] - \pi\,\mathbb{E}[h])/(\pi(1 - \pi))$. $\square$

*Remark 1 (What is and is not new).* Four readings relate FDP to existing notions. (a) A penalty on $\Delta_G^2$ is a covariance penalty, as in Zafar et al. (2017); what differs from a penalty on $\mathrm{Cov}(Z,\hat y)$ is the variable whose dependence is removed: the membership of a named group, not the raw attribute. (b) If $\tilde G$ is a crisp label drawn with probability $\mu(Z)$ independently of $(X,Y)$ given $Z$, then $\Delta_G(h)$ is the classical parity gap of $\tilde G$. (c) The plug-in estimate of (1) is the probability-weighted estimator proposed for disparities when the protected class is unobserved (Chen et al. 2019; Kallus et al. 2022). The estimands differ: there the weights are probabilities of an unknown crisp class, here the fuzzy group is the object of interest by definition. (d) Generalized demographic parity (Jiang et al. 2022) and fairret (Buyl et al. 2024) admit continuous or soft sensitive features. With the soft features $(\mu, 1-\mu)$, the $\ell_1$ demographic-parity violation of fairret, $\sum_{k}|\mathbb{E}_k[h]/\mathbb{E}[h] - 1|$, equals $\mathrm{FDP}_G(h)/\mathbb{E}[h]$ whenever $\mathbb{E}[h] > 0$, because $\mathbb{E}[h] = \pi\,\mathbb{E}_G[h] + (1-\pi)\,\mathbb{E}_{\neg G}[h]$ gives $\mathbb{E}_G[h] - \mathbb{E}[h] = (1-\pi)\Delta_G(h)$ and $\mathbb{E}_{\neg G}[h] - \mathbb{E}[h] = -\pi\Delta_G(h)$; FDP is soft-group parity with a membership function as the soft feature, and Section 6.1 compares both penalties. The contribution of FDP is therefore not a new criterion or estimator but the explicit, inspectable specification of the group and its use in training and in the decomposition of Section 4.

**The group *young*.** For age we use $\mu_{\text{young}}(a) = \min\{1,\max\{0,(35 - a)/10\}\}$, which equals 1 up to 25 and 0 from 35. The core reproduces the crisp convention age ≤ 25 (Le Quy et al. 2022); the support up to 35 is a normative choice of the analyst, to be agreed like a crisp threshold, by reference to a legal definition, a policy target or expert elicitation, with the support stating explicitly how far protection extends. Section S2 of Online Resource 1 proves that $\Delta_G$ is Lipschitz in $\mu$ (Proposition S1), but the constant is conservative (about 5.9 per year of threshold shift on German), so the practical evidence is empirical: the measured gap depends strongly on the location of the group and little on the shape of the transition (Fig. S1; Table S2; Table S3; Table S4).

# 4. A fairness-aware TSK classifier and its disparity decomposition

## 4.1 Model

A TSK rule base (Takagi and Sugeno 1985) has $L$ rules "IF $x_1$ is $A_{l1}$ AND … AND $x_d$ is $A_{ld}$ THEN $y = g_l(x)$". The firing strengths are normalised to a soft partition $\bar w_l(x)$ of the input space and the output is $\sum_l \bar w_l(x)\, g_l(x)$. FairTSK uses $L$ rules on the standardised inputs with Gaussian memberships of centres $c_{lj}$ and widths $s_{lj}$, raised to powers $\gamma_{lj} \in (0,1)$:
$$\begin{gathered}\log w_{l}(x) = \frac{1}{d}\sum_{j = 1}^{d}\gamma_{lj}\left(-\frac{(x_{j} - c_{lj})^{2}}{2s_{lj}^{2}}\right),\qquad \bar{w}_{l}(x) = \frac{w_l(x)^{1/\tau}}{\sum_{k = 1}^{L}w_k(x)^{1/\tau}},\\ \hat{y}(x) = \sum_{l = 1}^{L}\bar{w}_{l}(x)\,\mathrm{sigmoid}(a_{l}^{\top}x + b_{l}).\end{gathered}\qquad\qquad(2)$$
The factor $1/d$ is the HTSK device (Cui et al. 2021) that prevents softmax saturation in high dimension; the temperature is $\tau = 1$. The zero-order variant FairTSK-0 fixes $g_l \equiv \mathrm{sigmoid}(b_l)$, so that each rule reads "IF (antecedents) THEN $P(Y = 1) = g_l$". Feature $j$ enters rule $l$ only through the effective precision $P_{lj} = \gamma_{lj}/(2s_{lj}^2)$, so $\gamma_{lj}$ alone is not identifiable; we measure antecedent relevance by the scale-invariant $\varrho_{lj} := P_{lj}\mathrm{Var}(x_j)$. The cost of a training epoch is $O(nLd)$, linear in the numbers of samples, rules and features (Section S9 of Online Resource 1). The architecture combines known components; we do not claim it as a contribution.

FairTSK minimises
$$\mathcal{L} = \mathrm{BCE}(y,\hat{y}) + \lambda_{f}\,\Omega_{\text{fair}} + \lambda_{b}\,\mathrm{KL}(\bar{u}\,\|\,\mathcal{U}_{L}) + \frac{\lambda_{a}}{Ld}\sum_{l,j}|a_{lj}| + \frac{\lambda_{\gamma}}{Ld}\sum_{l,j}\gamma_{lj},\qquad\qquad(3)$$
where $\bar{u}$ is the mean rule usage in a mini-batch; the load-balancing term prevents rule collapse, as in mixtures of experts (Shazeer et al. 2017), and the last two terms regularise the consequents and the gates. The total fairness penalty is $\Omega_{\text{fair}} = \hat{\Delta}_{G}(\hat y)^{2}$, the squared mini-batch estimate of Proposition 2.

## 4.2 Rule-level decomposition

For rule $l$ and $H \in \{G,\neg G\}$ let $m_{l}^{H} := \mathbb{E}_{H}[\bar{w}_{l}]$ (coverage) and $r_{l}^{H} := \mathbb{E}_{H}[\bar{w}_{l}\, g_{l}]/m_{l}^{H}$ (within-rule rate), with midpoints $\bar{m}_{l}$ and $\bar{r}_{l}$.

**Theorem 1 (Rule-level decomposition).** If $\hat y = \sum_l \bar w_l g_l$ with $\bar w_l \geq 0$, $\sum_l \bar w_l = 1$, $g_l \in [0,1]$ and $m_l^{H} > 0$ for every $l$ and $H$, then for any fuzzy group $G$
$$\Delta_{G}(\hat{y}) = \mathcal{R} + \mathcal{W},\qquad \mathcal{R} := \sum_{l = 1}^{L}(m_{l}^{G} - m_{l}^{\neg G})\,\bar{r}_{l},\qquad \mathcal{W} := \sum_{l = 1}^{L}\bar{m}_{l}\,(r_{l}^{G} - r_{l}^{\neg G}).\qquad\qquad(4)$$

*Proof.* By linearity, $\mathbb{E}_{H}[\hat{y}] = \sum_{l}\mathbb{E}_H[\bar w_l g_l] = \sum_{l}m_{l}^{H}r_{l}^{H}$; apply $ab - a'b' = (a - a')(b + b')/2 + (a + a')(b - b')/2$ termwise. $\square$

$\mathcal R$, the *routing* disparity, is non-zero when the groups are covered by different rules that carry different outcomes; $\mathcal W$, the *within-rule* disparity (for a general mixture, *within-component*; we use the two terms interchangeably), when individuals who fire the same rule receive different scores by group. **Corollary 1.** If every $g_l$ is constant (FairTSK-0), then $\mathcal W = 0$: every disparity is routing.

Because $\sum_l \bar w_l = 1$ implies $\sum_l (m_l^G - m_l^{\neg G}) = 0$, $\mathcal R = \sum_l (m_l^G - m_l^{\neg G})(\bar r_l - c)$ for any constant $c$. The midpoint weights in (4) make the symmetric (Shapley) choice among the index-number conventions of Oaxaca–Blinder analysis, in which the coverage or the rates of one group serve as reference; Section 6.3 reports the split under both alternatives. We define the *share* of rule $l$ as $(m_l^G - m_l^{\neg G})(\bar r_l - c) + \bar m_l (r_l^G - r_l^{\neg G})$ with $c$ the mean score; the shares sum to the gap and do not change when a constant is added to all rule outputs. A rule contributes to the gap if one group is over-represented in it and its outcome differs from the average.

Theorem 1 is an Oaxaca–Blinder-type identity (Oaxaca 1973; Blinder 1973) and holds for any convex mixture, including mixtures of experts (Jacobs et al. 1991; Shazeer et al. 2017) and the leaves of a decision tree; TSK systems with normalised firing strengths are such mixtures, and under restrictions are equivalent to Gaussian mixture models (Zhang et al. 2022). Two qualifications matter for its use. First, the split between $\mathcal R$ and $\mathcal W$ depends on how the predictor is parametrised: with one rule all disparity is within-rule, with many narrow rules most of it is routing. It describes the computation of the fitted model, not the causes of the disparity in the data. Second, it decomposes the score-level gap, the difference of mean predicted probabilities; thresholding is not linear, and no exact identity holds for decisions. The two gaps are different quantities rather than one being a part of the other: on COMPAS without a penalty the score-level gap is −0.117 and the decision-level gap 0.227, because thresholding at 0.5 amplifies differences of scores near the threshold. Across the 1,050 trained TSK models of the main experiment, the absolute score-level gap and the decision-level FDP correlate at 0.82 (per dataset 0.70–0.99, except Diabetes, where both are essentially zero; Table S19).

## 4.3 When must a rule-local penalty fail?

Conditional statistical parity requires parity within strata of legitimate factors (Kamiran et al. 2013; Corbett-Davies et al. 2017). In a rule base, the rules are learned soft strata, and requiring that "individuals who match the same rule be treated alike" gives the *rule-local* penalty
$$\Omega(\hat y) := \sum_{l}\bar{m}_{l}\,(r_{l}^{G} - r_{l}^{\neg G})^{2},\qquad\qquad(5)$$
which penalises $\mathcal W$ (Lemma 1) and leaves routing free. Because every rule fires everywhere to some degree, matching a rule is graded: the penalty compares group means weighted by firing strength, not crisp strata. We call it rule-local (for a general mixture, within-component) and the resulting model FairTSK-rule. The question is whether such a constraint reduces the group gap when the strata are chosen by the optimiser. Let $\eta(x) = P(Y = 1 \mid X = x)$, $\mathcal{L}_{\log}(f)$ the population log-loss and $\varepsilon(f) := \mathcal{L}_{\log}(f) - \mathcal{L}_{\log}(\eta) = \mathbb{E}\,\mathrm{KL}(\mathrm{Ber}(\eta)\,\|\,\mathrm{Ber}(f))$ the excess risk.

**Lemma 1.** For any convex mixture: (a) $|\mathcal{W}| \leq \sqrt{\Omega}$; (b) if every $g_l$ is constant, $\Omega = 0$; (c) if $L = 1$, then $\mathcal{R} = 0$ and $\Omega = \mathcal W^2 = \Delta_{G}^{2}$.

*Proof.* (a) Cauchy–Schwarz with weights $\bar m_l$ summing to one. (b) Corollary 1. (c) With one rule $\bar w_1 \equiv 1$, so $m_1^G = m_1^{\neg G} = 1$. $\square$

**Proposition 3 (Excess risk controls the gap).** For every score $f$,
$$|\Delta_{G}(f) - \Delta_{G}(\eta)| \leq \kappa_{\mu}\sqrt{\frac{\varepsilon(f)}{2\pi(1 - \pi)}},\qquad \kappa_{\mu} := \sqrt{\frac{\mathrm{Var}(\mu)}{\pi(1 - \pi)}} \in [0,1],\qquad\qquad(6)$$
with $\kappa_{\mu} = 1$ if and only if $\mu \in \{0,1\}$ almost surely.

*Proof.* By Proposition 2, $\Delta_{G}(f) - \Delta_{G}(\eta) = \mathrm{Cov}(\mu,f - \eta)/(\pi(1 - \pi))$. Cauchy–Schwarz gives $|\mathrm{Cov}(\mu,f - \eta)| \leq \sqrt{\mathrm{Var}(\mu)\,\mathbb{E}[(f - \eta)^{2}]}$, and Pinsker's inequality (Cover and Thomas 2006) gives $\mathbb{E}[(f - \eta)^{2}] \leq \varepsilon(f)/2$. Finally $\mathrm{Var}(\mu) \leq \pi - \pi^{2}$ for $\mu \in [0,1]$, with equality if and only if $\mu^2 = \mu$. $\square$

**Theorem 2 (Disparity displacement).** Let $\mathcal{M}$ be a class of parametrised $L$-component convex mixtures (a member is a set of weight functions and component outputs; $\Omega$, $\mathcal R$ and $\mathcal W$ are functions of the parametrisation, not of the score alone), $f_{\lambda}$ a minimiser of $\mathcal{L}_{\log}(f) + \lambda\,\Omega(f)$ over $\mathcal{M}$ (assumed to exist; otherwise Corollary 3 applies to approximate minimisers), and $\varepsilon_{\Omega} := \inf\{\varepsilon(f): f \in \mathcal{M},\ \Omega(f) = 0\}$ in nats, with $\varepsilon_\Omega := +\infty$ if no member has $\Omega = 0$. Then for every $\lambda \geq 0$: (i) $\varepsilon(f_{\lambda}) \leq \varepsilon_{\Omega}$; (ii) $|\Delta_{G}(f_{\lambda}) - \Delta_{G}(\eta)| \leq \kappa_{\mu}\sqrt{\varepsilon_{\Omega}/(2\pi(1 - \pi))}$; (iii) for $\lambda > 0$, $|\mathcal{W}(f_{\lambda})| \leq \sqrt{\varepsilon_{\Omega}/\lambda}$. If $\mathcal{M}$ contains its zero-order members, $\varepsilon_{\Omega}$ is at most the excess risk $\varepsilon_{0}$ of the best zero-order rule base.

*Proof.* Let $f' \in \mathcal{M}$ with $\Omega(f') = 0$. (i) $\mathcal{L}_{\log}(f_{\lambda}) \leq \mathcal{L}_{\log}(f_{\lambda}) + \lambda\Omega(f_\lambda) \leq \mathcal{L}_{\log}(f')$; subtract $\mathcal{L}_{\log}(\eta)$ and take the infimum. (ii) Proposition 3 and (i). (iii) $\lambda\Omega(f_{\lambda}) \leq \mathcal{L}_{\log}(f') - \mathcal{L}_{\log}(f_\lambda) \leq \varepsilon(f')$; take the infimum and apply Lemma 1(a). The last claim follows from Lemma 1(b). $\square$

**Corollary 2 (One rule).** If $L = 1$, the rule-local penalty equals $\lambda\Delta_G^2$, the group penalty (Lemma 1(c)); if $\mathcal M$ contains a constant score $f_c$, then $\lambda\Delta_{G}(f_\lambda)^2 \le \mathcal{L}_{\log}(f_c)$, so $\Delta_{G}(f_\lambda) \to 0$ as $\lambda \to \infty$.

**Corollary 3 (Regularised objectives and approximate minimisers).** Let $\Psi \geq 0$ be any additional regulariser (for FairTSK, the last three terms of (3)), $\tilde J_\lambda = \mathcal{L}_{\log} + \lambda\Omega + \Psi$, and let $\hat f$ satisfy $\tilde J_\lambda(\hat f) \leq \tilde J_\lambda(f') + \delta$ for some $f'$ with $\Omega(f') = 0$ and some $\delta \in \mathbb{R}$ ($\delta < 0$ when $\hat f$ has the lower objective). Then (i)–(iii) of Theorem 2 hold for $\hat f$ with $\varepsilon_\Omega$ replaced by $\tilde\varepsilon := \varepsilon(f') + \Psi(f') + \delta$.

*Proof.* $\mathcal{L}_{\log}(\hat f) \leq \tilde J_\lambda(\hat f) \leq \mathcal{L}_{\log}(f') + \Psi(f') + \delta$; subtract $\mathcal{L}_{\log}(\eta)$ and apply Proposition 3. Similarly $\lambda\Omega(\hat f) \leq \tilde J_\lambda(\hat f) - \mathcal{L}_{\log}(\hat f) \leq \tilde\varepsilon$ because $\mathcal{L}_{\log}(\hat f) \geq \mathcal{L}_{\log}(\eta)$. $\square$

**Interpretation.** The proof is elementary, and Theorem 2 should be read as an observation that makes the failure condition explicit rather than as a deep result: if some mixture without within-component disparity is nearly Bayes-optimal, a within-component penalty is nearly free and cannot pull the score away from the Bayes gap. A rule-local penalty cannot remove a group gap when (i) the inputs carry information about the group that the Bayes score uses, so that $\Delta_{G}(\eta) \neq 0$, and (ii) the antecedents can partition the input space finely enough that some rule base without within-rule disparity is nearly Bayes-optimal. The penalty is then free: $|\mathcal W| = O(\lambda^{-1/2})$ while the gap stays near the Bayes gap and is carried by routing. With a single rule or fixed antecedents, routing capacity is small and the penalty acts on the gap. Part (ii) holds for every $\lambda$, including $\lambda = 0$; its content is that the penalty does not pull the solution away from the Bayes score. The constant from Cauchy–Schwarz and Pinsker is not tight, and $\varepsilon_\Omega$ requires $\eta$, so the bound can be evaluated on synthetic data (Section 6.4, where it is informative only for very small $\varepsilon_0$) but not on real data. There, a zero-order rule base that is nearly as accurate as the first-order one is a necessary sign that $\varepsilon_0$ is small, not a sufficient one.

## 4.4 Penalties that use the decomposition

Theorem 2 shows what a within-component penalty misses; the total penalty $\lambda\Delta_G^2$ closes the gap but says nothing about *how*. Write the centred share of Section 4.2 as $s_l = \rho_l + \omega_l$, with the *routing share* $\rho_l := (m_l^G - m_l^{\neg G})(\bar r_l - c)$, $c = \mathbb{E}[f]$, and the *within share* $\omega_l := \bar m_l (r_l^G - r_l^{\neg G})$; then $\sum_l \rho_l = \mathcal R$ and $\sum_l \omega_l = \mathcal W$. A small gap can be the balance of terms of opposite sign, in two ways. Between rules, some rules favour the group and others disfavour it; within a rule, the group can be scored lower inside the rule ($\omega_l < 0$) while being routed to it more heavily when it has a high outcome ($\rho_l > 0$). In both cases the rule-level audit (Section 6.5) shows a model that is fair on average and unfair rule by rule, a rule-level analogue of the subgroup unfairness that parity on coarse groups can hide (Kearns et al. 2018). We measure the two forms by
$$C(f) := \sum_{l}|s_l| - |\Delta_G(f)|, \qquad C_{RW}(f) := \sum_{l}\big(|\rho_l| + |\omega_l|\big) - |\Delta_G(f)|, \qquad 0 \leq C \leq C_{RW},\qquad\qquad(7)$$
the *compensation* between rules and the *total compensation*; $C = 0$ if and only if all non-zero shares have the same sign, and $C_{RW} = 0$ if and only if all non-zero $\rho_l$ and $\omega_l$ have the same sign. The *share penalty* and the *split-share penalty* are
$$\Omega_S(f) := \Big(\sum_{l}|s_l|\Big)^{2}, \qquad \Omega_{RW}(f) := \Big(\sum_{l}|\rho_l| + \sum_l |\omega_l|\Big)^{2}.\qquad\qquad(8)$$

The share penalty does not see compensation inside a rule. With two rules, $\pi = 1/2$, coverages $(m^G, m^{\neg G}) = (0.7, 0.3)$ and $(0.3, 0.7)$ and within-rule means $(r^G, r^{\neg G}) = (0.62, 0.78)$ and $(0.22, 0.38)$, both shares are zero, so $\Delta_G = C = \Omega_S = 0$, although the group is scored 0.16 lower in each rule and $\mathcal R = 0.16$, $\mathcal W = -0.16$; here $\sum_l(|\rho_l| + |\omega_l|) = 0.32$, so $\Omega_{RW} = 0.1024$.

**Proposition 4 (Split-share penalty).** For any convex mixture: (a) $\Omega_{RW} = (|\Delta_G| + C_{RW})^2 \geq \Omega_S = (|\Delta_G| + C)^2 \geq \Delta_G^2$; (b) $|\Delta_G|$, $|\mathcal R|$, $|\mathcal W|$, $C_{RW}$ and every $|\rho_l|$, $|\omega_l|$ and $|s_l|$ are at most $\sqrt{\Omega_{RW}}$; (c) $\Omega_{RW}$ and $\Omega_S$ do not change when a constant is added to all component outputs; (d) both are zero if all components have the same constant output.

*Proof.* (a) By (7) and $|s_l| \leq |\rho_l| + |\omega_l|$. (b) $|\mathcal R| \leq \sum_l |\rho_l|$, $|\mathcal W| \leq \sum_l |\omega_l|$, and each single term is at most the sum. (c) Adding $k$ to every $g_l$ adds $k$ to every $r_l^H$, to $\bar r_l$ and to $c$, so neither $\rho_l$ nor $\omega_l$ changes. (d) Then $r_l^G = r_l^{\neg G} = \bar r_l = c$ for all $l$. $\square$

**Corollary 4 (Minimisers).** Let $\mathcal M$ contain a member $f_c$ whose components all have the same constant output, and let $f_\lambda$ minimise $\mathcal L_{\log} + \lambda\Omega$ over $\mathcal M$, with $\Omega \in \{\Omega_S, \Omega_{RW}\}$. Then $\Omega(f_\lambda) \leq \varepsilon(f_c)/\lambda$; for $\Omega_{RW}$, the gap, $\mathcal R$, $\mathcal W$, the total compensation and every routing and within share are at most $\sqrt{\varepsilon(f_c)/\lambda}$. Under an additional regulariser $\Psi$ and an optimisation gap $\delta$, as in Corollary 3, $\varepsilon(f_c)$ is replaced by $\varepsilon(f_c) + \Psi(f_c) + \delta$.

*Proof.* $\mathcal L_{\log}(f_\lambda) + \lambda\Omega(f_\lambda) \leq \mathcal L_{\log}(f_c)$ by Proposition 4(d), and $\mathcal L_{\log}(f_\lambda) \geq \mathcal L_{\log}(\eta)$. Then apply Proposition 4(b). $\square$

The total penalty gives the same rate for $|\Delta_G|$ but none for either form of compensation: with two rules whose shares are $a$ and $-a$, $\Delta_G = 0$ for every $a$. The rule-local penalty bounds $|\mathcal W|$ but neither $\mathcal R$ nor $C$ (Theorem 2). The share penalty bounds compensation between rules but not inside them; the split-share penalty bounds both, and it is the parity constraint whose result the rule-level audit certifies: after training, no rule carries more than $\sqrt{\Omega_{RW}}$ of the gap in either direction, through routing or within the rule. The bound of Corollary 4 is loose, since $\varepsilon(f_c)$ is the excess risk of a constant score; the penalties are motivated by what they certify, not by the bound. Each costs one pass over the $L$ rule statistics per mini-batch, like the rule-local penalty, and Section 6.6 tests both. Like the decomposition, they depend on the parametrisation of the mixture, and they constrain scores, not decisions.

*Centring.* The routing shares, and hence $C$, $C_{RW}$, $\Omega_S$ and $\Omega_{RW}$, depend on the centring constant $c$; their sums, and the within shares, do not. We fix $c = \mathbb{E}[f]$ because it is invariant under a common shift of the outputs (Proposition 4(c)) and does not use the group labels; other choices with these properties, such as the median score, are possible. A convention-free measure is $C_{\min}(f) := \min_{c \in \mathbb R} \sum_l |s_l(c)| - |\Delta_G(f)|$, the minimum of a convex piecewise-linear function of $c$, attained at one of the points where a share changes sign. Since $C_{\min} \leq C \leq C_{RW} \leq \sqrt{\Omega_{RW}}$, the bounds on $C$ hold for $C_{\min}$ as well; Section 6.6 reports both.


# 5. Experimental setup

**Datasets.** We use eight public tabular datasets that are standard in fairness research (Le Quy et al. 2022), listed in Table 1: German Credit (Hofmann 1994), Student Performance (Cortez and Silva 2008), COMPAS (Angwin et al. 2016), Default of Credit Card Clients (Yeh and Lien 2009), Bank Marketing (Moro et al. 2014), Adult (Kohavi 1996), Diabetes 130-US Hospitals (Strack et al. 2014) and Census-Income KDD (Lane and Kohavi 2000). Three leakage problems were removed: the call duration in Bank, which is known only after the outcome (Moro et al. 2014); the period grades G1 and G2 in Student; and patient overlap in Diabetes, which is split by patient. The COMPAS risk score is not an input. Census-KDD uses a stratified subsample of 60,000 training instances per split. The protected attribute is never an input. For German and Bank the group is the fuzzy set *young*, and the crisp baselines use its core (age ≤ 25); elsewhere the group is crisp, so that FDP is classical demographic parity (Proposition 1). We follow the benchmark convention (Le Quy et al. 2022) for the protected attribute; by Proposition 1(iii) FDP does not depend on which group is called protected, which matters for Default, where women have the higher favourable rate. Diabetes is a *control* with almost equal rates. A ninth setting tests the fuzzy group on a large dataset: Adult with *young* as the protected group (age and sex are not inputs; favourable rate 0.02 for age ≤ 25 and 0.07 membership-weighted, against 0.30 for age > 25), run with the full protocol on 10 splits and reported separately (Sections 6.1 and 6.3).

**Table 1** Datasets after preprocessing: $n$ instances, $d$ encoded features, and the favourable-outcome rate overall, in the group $G$ and in its complement (membership-weighted for fuzzy groups).

| **Dataset** | $n$ | $d$ | **Group** $G$ | $P(Y = 1)$ | $P(Y = 1 \mid G)$ | $P(Y = 1 \mid \neg G)$ |
|---|---|---|---|---|---|---|
| German | 1,000 | 60 | fuzzy *young* | 0.700 | 0.638 | 0.739 |
| Student | 649 | 54 | sex (male) | 0.846 | 0.812 | 0.869 |
| COMPAS | 6,172 | 9 | race (African-American) | 0.545 | 0.477 | 0.617 |
| Default | 30,000 | 31 | sex (female) | 0.779 | 0.792 | 0.758 |
| Bank | 45,211 | 49 | fuzzy *young* | 0.117 | 0.153 | 0.110 |
| Adult | 45,222 | 86 | sex (female) | 0.248 | 0.114 | 0.312 |
| Diabetes | 101,763 | 221 | race (African-American) | 0.888 | 0.888 | 0.889 |
| Census-KDD | 299,285 | 469 | sex (female) | 0.062 | 0.025 | 0.102 |

**Compared methods.** All methods receive the same inputs, splits and preprocessing.

- Unconstrained references: logistic regression (LR), LightGBM (Ke et al. 2017) and a two-layer ReLU network (DNN).
- Reweighing (Kamiran and Calders 2012) on LightGBM; Exponentiated Gradient (Agarwal et al. 2018) with an LR base learner, as implemented in Fairlearn (Bird et al. 2020); adversarial debiasing (Zhang et al. 2018); Threshold Optimizer (Hardt et al. 2016), which uses the group label at prediction time. Exponentiated Gradient and Threshold Optimizer return randomized classifiers, whose parity guarantees hold for the randomized decisions; we evaluate them as such, with the expected decision $P(\hat Y = 1 \mid x)$ in place of $\mathbf{1}[\hat y \geq 0.5]$ in accuracy, F1, FDP and the equalised-odds difference. Threshold Optimizer post-processes a LightGBM model trained on the training split and is fitted on the validation split, so its validation metrics are in-sample; it has a single configuration, so no selection depends on them.
- **DNN+FDP**, the DNN trained with exactly the FDP penalty of FairTSK. It shares FairTSK's objective but not its architecture, so a difference between the two isolates the rule base.
- Recent in-processing penalties, each added to the cross-entropy of the same DNN and trained with its protocol: the ℓ1 and KL demographic-parity losses of fairret (Buyl et al. 2024) with the membership as soft sensitive feature, $(\mu, 1-\mu)$; generalized demographic parity, GDP (Jiang et al. 2022), a kernel soft-group estimate (Gaussian kernel, bandwidth 0.5 s.d.) on age where the group is fuzzy and on the group label otherwise; the differentiable gap penalty DiffDP on the crisp group, used as a baseline by Chuang and Mroueh (2021) and in the FFB benchmark (Han et al. 2024); and an HSIC penalty (Li et al. 2022; Han et al. 2024) between the score and $\mu$.
- Interpretable fairness-aware models: the fair decision tree of Barata et al. (2024), package fair-trees 3.1.9, and FairCORELS rule lists, version 1.0 (Aïvodji et al. 2021), on binarised inputs.
- On German and Bank, where the sensitive variable is numeric: the DNN with a covariance penalty on age, with a kernel-density HGR-type penalty (Mary et al. 2019), and logistic regression with the covariance constraint of Zafar et al. (2017) on the crisp group or on age.
- FairTSK (total penalty), FairTSK-0 (zero-order) and FairTSK-rule (rule-local penalty (5)), with $L = 16$; the $\lambda_f = 0$ member of each family is the unconstrained TSK model.

Each family is run on a small fixed grid of its trade-off parameter; the grids and all hyperparameters, with their origin (a priori, pilot or validation), are listed in Table S1. The grids of the recent penalties (seven values each) were set on the validation data of split 0 so that they span the range from the unconstrained DNN to constant predictions; with the shared unconstrained DNN these families have eight configurations per split, against six for DNN+FDP and FairTSK, which favours them in the hypervolume below. No hyperparameter was tuned on test data. Where a fixed grid never reaches the parity target on validation data, we also report, as a sensitivity analysis, a symmetric extension of every family's grid (Table S15).

**Protocol.** Data are split 60/20/20, stratified by label and group, on 10 random splits (5 for Diabetes and Census-KDD). Networks and TSK models are trained with Adam (Kingma and Ba 2015) for at most 100 epochs with early stopping on the validation objective. For each family, split and parity target $\epsilon = 0.05$, the *operating point* is the configuration with the highest validation accuracy among those with validation FDP ≤ $\epsilon$ (else the smallest validation FDP). Each family's whole trade-off is summarised by the normalised hypervolume, HV (Zitzler and Thiele 1999), of its (FDP, accuracy) points with reference point (FDP = 0.2, majority-class accuracy):
$$\mathrm{HV} = \frac{1}{(1 - \text{acc}_{\text{ref}})\cdot 0.2}\ \mathrm{area}\Big(\bigcup_i\,[\text{FDP}_i,\,0.2] \times [\text{acc}_{\text{ref}},\,\text{acc}_i]\Big).\qquad\qquad(9)$$
HV favours families with more configurations and, computed from all test points, selects the front on test data. We therefore also report the HV of the *validation-selected front* (configurations non-dominated on validation data, evaluated on test data), and a sensitivity analysis for the reference FDP of 0.1 and 0.3.

**Statistics.** Random splits share most of their training data, so all cross-dataset inference uses one value per dataset, the mean over its splits ($N = 8$): the Friedman test, and Wilcoxon signed-rank tests of FairTSK against each competitor with Holm's correction (Demšar 2006; Holm 1979). With $N = 8$ the smallest two-sided Wilcoxon $p$-value is 0.0078, so these tests have little power. For FairTSK versus DNN+FDP we report 90% confidence intervals of the dataset-level difference; no equivalence margin was fixed in advance, so we do not claim equivalence (Schuirmann 1987). Comparisons over the splits of one dataset use the Nadeau–Bengio corrected resampled $t$-test (Nadeau and Bengio 2003).

**Synthetic study.** To test Theorem 2 where $\eta$ is known, $x = (z_1,z_2,z_3) \sim \mathcal{N}(0,I_3)$ and $Y \mid x \sim \mathrm{Ber}(\eta(x))$ with a linear logit $-0.5 + 1.5z_1 + z_2 - z_3$ or a nonlinear logit $-0.5 + 1.5z_1 + 2\sin(2.5z_2) + 1.5z_2z_3$. A latent age $a = 40 + 10(\rho z_1 + \sqrt{1 - \rho^2}\,e)$, $e \sim \mathcal{N}(0,1)$, not an input, defines $\mu = \mu_{\text{young}}(a)$; $\rho$ sets how much group information the inputs carry. Routing capacity is varied through $L \in \{1,2,4,8,16,32\}$ and by freezing the antecedents. Each configuration is trained without penalty, with the rule-local penalty and, for selected configurations, with the total penalty ($\lambda = 100$), on 20,000/10,000/50,000 training, validation and test points with seeds 0–6: 980 runs over $\rho \in \{0,0.3,0.6,0.9\}$ (linear) and $\rho = 0.6$ (nonlinear). $\varepsilon(f)$ is estimated by Monte Carlo as the mean Bernoulli divergence over the 50,000 test inputs, and $\varepsilon_\Omega$ is bounded by the excess risk $\hat\varepsilon_0$ of a zero-order rule base with the same $L$ and antecedent mode. To account for the terms of Corollary 3, rule-local runs (both scenarios, $\rho = 0.6$, $L \in \{2,4,8,16\}$, trainable antecedents, seeds 0–4) were carried out 40 times under each of two protocols: the regularised objective (3) with early stopping and a *plain* protocol (log-loss and penalty only, 100 epochs, last iterate).

**Implementation and use of AI tools.** All models are implemented in PyTorch (Paszke et al. 2019), except LR (scikit-learn), LightGBM and the Fairlearn baselines; the fairret losses use the fairret package (Buyl et al. 2024), and the HSIC penalty follows the FFB implementation (Han et al. 2024), released under the MIT licence; runs used one CPU thread with fixed seeds. Code, per-split results and the scripts that regenerate every table and figure are publicly available (Imamguluyev 2026). Claude (Anthropic), a large language model, was used to assist with literature search, drafting and language editing, writing and debugging the experimental code, and producing tables and figures from the results. All results were computed by the released code; R. Imamguluyev verified the proofs, all authors checked the results and reviewed the content, and the authors take full responsibility for the article.

# 6. Results

## 6.1 Accuracy–fairness trade-off

Table 2 reports the HV of each family's test front, Fig. 1 the fronts and Table 3 the dataset-level comparisons; operating points and further metrics are in Table S5 and Table S6.

**Table 2** Normalised hypervolume (9) of the test accuracy–FDP front (mean ± s.d. over splits; higher is better). Best per dataset in bold.

| **Method** | **German** | **Student** | **COMPAS** | **Default** | **Bank** | **Adult** | **Diabetes** | **Census-KDD** |
|---|---|---|---|---|---|---|---|---|
| Reweighing | 0.121 ± 0.075 | 0.051 ± 0.060 | 0.012 ± 0.018 | 0.160 ± 0.017 | 0.083 ± 0.014 | 0.195 ± 0.017 | **0.013 ± 0.022** | 0.202 ± 0.024 |
| Exp. Gradient | 0.114 ± 0.041 | 0.068 ± 0.074 | 0.100 ± 0.019 | 0.131 ± 0.019 | 0.079 ± 0.013 | 0.325 ± 0.016 | 0.010 ± 0.021 | 0.199 ± 0.025 |
| Threshold Opt. | 0.098 ± 0.065 | 0.003 ± 0.009 | **0.180 ± 0.035** | 0.168 ± 0.020 | 0.086 ± 0.019 | **0.364 ± 0.020** | 0.012 ± 0.024 | 0.137 ± 0.026 |
| Adv. debiasing | 0.130 ± 0.041 | **0.096 ± 0.107** | 0.012 ± 0.023 | 0.161 ± 0.022 | 0.088 ± 0.012 | 0.182 ± 0.061 | 0.012 ± 0.022 | 0.190 ± 0.027 |
| DNN+FDP | 0.174 ± 0.032 | 0.081 ± 0.078 | 0.106 ± 0.020 | 0.173 ± 0.022 | **0.095 ± 0.009** | 0.354 ± 0.011 | 0.012 ± 0.022 | 0.216 ± 0.030 |
| FairTSK | 0.172 ± 0.037 | 0.080 ± 0.037 | 0.104 ± 0.022 | 0.179 ± 0.022 | **0.095 ± 0.011** | 0.354 ± 0.009 | 0.012 ± 0.022 | **0.219 ± 0.028** |
| FairTSK-0 | **0.176 ± 0.058** | 0.034 ± 0.054 | 0.090 ± 0.020 | **0.182 ± 0.018** | 0.082 ± 0.009 | 0.351 ± 0.014 | 0.011 ± 0.022 | 0.214 ± 0.027 |

![**Fig. 1** Test accuracy versus FDP. Large markers joined by lines: non-dominated configurations of each family (means over splits); faint markers: all configurations; single markers: methods without a trade-off parameter. Lower FDP is fairer](figures/fig_pareto.png)

**Table 3** Dataset-level comparison of FairTSK with each fairness-aware method ($N = 8$; one value per dataset). Δ = FairTSK minus competitor; wins = datasets with larger test-front HV; $p_{Holm}$: Wilcoxon signed-rank test, Holm-adjusted within each block of rows. Confidence intervals are not adjusted for multiplicity.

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

*The penalty works where the gap is large, at a cost.* On Adult, FDP falls from about 0.18 to 0.05 or below for DNN+FDP, FairTSK and FairTSK-0, at 1.2–1.4 accuracy points against the same architecture without penalty; on COMPAS, where base rates differ by 0.14, the operating points at $\epsilon = 0.05$ are close to trivial (accuracy 0.557–0.565 against a majority rate of 0.545). Parity also raises the equalised-odds difference on Adult from 0.08–0.10 to 0.22–0.25 (Table S7). Threshold Optimizer, which uses the group label at prediction time, has the best front on COMPAS and Adult.

*FairTSK has no reliable advantage.* FairTSK and DNN+FDP cannot be distinguished (HV difference +0.0005, 90% CI [−0.0012, +0.0022], on test fronts; −0.0029 [−0.0077, +0.0019] on validation-selected fronts): the rule base does not improve the attainable trade-off, and its value must come from what it makes visible. The only significant comparison is against Exponentiated Gradient on test fronts (8 of 8 datasets, $p_{Holm} = 0.047$; Friedman $p = 0.016$, Fig. S2), and it is fragile: it disappears on validation-selected fronts (smallest $p_{Holm} = 0.23$), for a reference FDP of 0.1 ($p_{Holm} = 0.27$; Table S8) and with a LightGBM base learner ($p = 0.46$; Table S11). Removing split 0, used in the pilot runs, changes no conclusion (Table S9), and against the crisp core of *young* on German and Bank the fuzzy-penalty families keep larger fronts than the classical baselines (Table S10).

*Recent in-processing penalties.* Table 4 compares FairTSK with these five losses from four families (fairret, GDP, DiffDP, HSIC), all on the DNN of DNN+FDP; operating points are in Table S12.

**Table 4** Recent in-processing penalties on the DNN backbone: normalised hypervolume (9) of the test accuracy–FDP front (mean over splits; best per dataset in bold). Mean rank and Δ HV (FairTSK minus method), wins and $p_{Holm}$ over the eight datasets: one value per dataset, Wilcoxon signed-rank test, Holm-adjusted over the six comparisons. Adult, *young*: fuzzy group *young* on Adult, 10 splits, Nadeau–Bengio test, Holm-adjusted over the six comparisons.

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

On the eight datasets FairTSK has the best mean rank on test fronts (2.88), but no difference is significant (Friedman $p = 0.37$; smallest $p_{Holm} = 0.094$), and on validation-selected fronts DNN+FDP and HSIC rank ahead of it (2.63, 3.13 and 3.25; Table S13); the front is not a reason to prefer FairTSK over these penalties. On Adult with the fuzzy group *young*, the HSIC penalty between the score and $\mu$ has a clearly larger front than FairTSK (0.256 against 0.188, $p_{Holm} = 0.024$), the only significant difference in Table 4; since it uses the same membership $\mu$, the fuzzy specification of the group does not depend on our model. On this group Exponentiated Gradient also has a larger front than FairTSK (0.220, $p_{Holm} = 0.28$; Table S14), and with the grid of the main comparison no penalty family reaches FDP ≤ 0.05 on validation data; under the pre-declared grid extension FairTSK and DNN+FDP do, and HSIC keeps the largest front (Table S15). The fair decision tree and FairCORELS are far shorter (16–61 leaves; 1–5 rules) and reach about the same front as FairTSK on five of the eight datasets, but are clearly worse on Adult, Census-KDD and German (Table S16); where a short tree or rule list reaches the same front, it is the more transparent choice. Further details of these comparisons are in Section S3 of Online Resource 1.

## 6.2 Fuzzy groups versus continuous-attribute penalties

Proposition 2 makes FDP a covariance penalty on the membership $\mu$. Compared with covariance and HGR penalties on age on German and Bank (Table S17), each penalty reduces what it targets, and no HV difference is significant. But FDP shows, along the age axis, the displacement that Section 6.3 shows across rules: on Bank it removes the advantage of the young (subscription rate above the overall rate from 0.067 to 0.001 for the DNN) but raises that of the over-60s from 0.268 to 0.323 (Nadeau–Bengio $p = 0.010$; Table S18). A group specification protects only the group specified; the choice of a group, and the audit of the bands it leaves out, cannot be delegated to the penalty.

## 6.3 Displacement on real data

Table 5 splits the score-level gap of every trained TSK model into $\mathcal R$ and $\mathcal W$ (Theorem 1) for the unconstrained model, the rule-local penalty and the total penalty; Fig. 2 shows the same numbers.

**Table 5** Theorem 1 decomposition on test data (signed routing $\mathcal{R}$ / signed within-rule $\mathcal{W}$, score level) and decision-level FDP, means over splits. "rule": rule-local penalty (5); "total": FDP penalty.

| **Dataset** | **λ=0:** $\mathcal{R}$ / $\mathcal{W}$ / FDP | **rule, λ=30:** $\mathcal{R}$ / $\mathcal{W}$ / FDP | **rule, λ=100:** $\mathcal{R}$ / $\mathcal{W}$ / FDP | **total, λ=10:** $\mathcal{R}$ / $\mathcal{W}$ / FDP |
|---|---|---|---|---|
| German | −0.001 / −0.049 / 0.060 | −0.050 / 0.000 / 0.072 | −0.025 / +0.002 / 0.036 | +0.001 / −0.016 / 0.032 |
| Student | 0.000 / −0.027 / 0.040 | −0.004 / −0.009 / 0.029 | 0.000 / −0.005 / 0.007 | 0.000 / −0.012 / 0.030 |
| COMPAS | −0.054 / −0.063 / 0.227 | −0.118 / −0.001 / 0.232 | −0.118 / 0.000 / 0.237 | −0.011 / −0.028 / 0.177 |
| Default | +0.005 / +0.013 / 0.021 | +0.018 / 0.000 / 0.022 | +0.018 / 0.000 / 0.022 | +0.004 / +0.008 / 0.018 |
| Bank | +0.007 / +0.027 / 0.022 | +0.030 / +0.001 / 0.016 | +0.032 / +0.001 / 0.024 | +0.003 / +0.006 / 0.004 |
| Adult | −0.101 / −0.086 / 0.189 | −0.186 / 0.000 / 0.189 | −0.188 / 0.000 / 0.187 | −0.030 / +0.003 / 0.015 |
| Diabetes | 0.000 / 0.000 / 0.001 | 0.000 / +0.001 / 0.001 | 0.000 / 0.000 / 0.001 | 0.000 / +0.001 / 0.001 |
| Census-KDD | −0.001 / −0.057 / 0.048 | −0.052 / −0.002 / 0.041 | −0.047 / 0.000 / 0.037 | +0.001 / −0.024 / 0.022 |

![**Fig. 2** Theorem 1 decomposition of the score-level gap (mean over splits) for the unconstrained model (Unc.), the rule-local penalty (Rule, λ = 30 and 100) and the total penalty (Total, λ = 10)](figures/fig_displacement.png)

*Where the gap sits.* On Adult and COMPAS both terms are substantial: the groups are routed to different rules *and* treated differently within rules. On Census-KDD, German, Student and Bank the gap is almost entirely within-rule.

*The rule-local penalty removes $\mathcal W$ but not the gap* on the two datasets with a large gap. On Adult, $\mathcal W$ falls to zero while $\mathcal R$ grows from −0.101 to −0.188, and the decision-level FDP stays at 0.187–0.189 (score level: −0.187 and −0.188); on COMPAS it stays at 0.227–0.237. Accuracy is unchanged. Across splits, the shift of $\mathcal R$ (−0.085 to −0.087 on Adult, −0.064 on COMPAS) is significant (paired Nadeau–Bengio test, $p < 0.001$), and the change of the absolute score-level gap is not ($p \geq 0.20$; Table S20); on COMPAS the decision-level FDP even rises by 0.010 at $\lambda = 100$ ($p = 0.011$). The total penalty shrinks both terms (Adult FDP 0.015). Adult keeps the census sampling weight fnlwgt as an input, following the benchmark convention, whereas Census-KDD drops its survey weight; without fnlwgt the result on Adult is the same (score-level gap −0.187 without and −0.187 with the rule-local penalty at $\lambda = 100$, $\mathcal W$ from −0.081 to 0.000; Table S21).

On the other datasets the gap is small and the evidence weaker, but at score level the same pattern appears on three of them (Table S20). On Default and Bank (score-level gaps 0.018 and 0.033), the penalty removes $\mathcal W$ and retains 0.93–0.99 of the score-level gap at both values of $\lambda$, with significant shifts of $\mathcal R$; their decision-level FDP, about 0.02, moves in both directions (0.016–0.024 on Bank). On German, displacement is complete at score level for $\lambda = 30$: $\mathcal R$ moves from −0.001 to −0.050, $\mathcal W$ from −0.049 to 0.000, and the score-level gap stays at −0.050, while decision-level FDP rises from 0.060 to 0.072. At $\lambda = 100$, $\mathcal R$ shrinks to −0.025 and the score-level gap to −0.024 (decision-level FDP 0.036). On Census-KDD the penalty retains 0.93 and 0.82 of the score-level gap at $\lambda = 30$ and 100, and on Student 0.50 and 0.19. Where the retained gap falls as $\lambda$ grows, test accuracy falls too (German 0.742 to 0.734, Census-KDD 0.952 to 0.951, Student 0.852 to 0.847). This is what Theorem 2 leads one to expect when a rule base without within-rule disparity is not nearly as good as the unconstrained one, as can happen with 600 and about 390 training instances on German and Student; but these test sets are small (200 and 130 instances; the bootstrap standard deviation of the German gap is 0.019–0.028, Table S22), and on German and Student no change of the gap is significant. At score level, displacement is thus complete at both values of $\lambda$ on Adult, COMPAS, Default and Bank, complete only at $\lambda = 30$ on German, partial on Census-KDD and Student, and not defined on Diabetes, which has no gap; at decision level it is clear only on Adult and COMPAS, where the gap is large. With the fuzzy group *young* on Adult the result is the same as for sex: the rule-local penalty ($\lambda = 100$) removes $\mathcal W$ (−0.085 to 0.000) while $\mathcal R$ grows from −0.116 to −0.201, so the score-level gap stays at −0.201 against −0.200 and the decision-level FDP at 0.189 against 0.191 (Nadeau–Bengio $p = 0.79$; Table S23). On this group the total penalty ($\lambda = 10$) shows how far the two levels can diverge: it brings the score-level gap to −0.028, but decision-level FDP only to 0.127. Decision-level FDP compares the shares of scores above 0.5, not mean scores, and the membership-weighted favourable rate is 0.071 in the fuzzy group (0.019 in its core, age ≤ 25) against 0.325 in its complement (0.300 for age > 25), so the penalty can equalise mean scores largely by moving scores that stay below the threshold. The controlled test is in Section 6.4.

*Displacement does not depend on the regularisers or on fuzzy antecedents.* With the plain protocol (log-loss and rule-local penalty only, no early stopping), the penalty again removes $\mathcal W$ and leaves the gap in place (COMPAS FDP 0.211 without and 0.218 with it; Adult 0.183 and 0.177; Table S24). Two mixtures of experts without fuzzy antecedents, trained with the same objective and protocol on all datasets, show the same pattern (Table S25): one with a linear softmax gate and sigmoid-linear experts (Jacobs et al. 1991), and one with MLP experts and sparse top-2 gating (Shazeer et al. 2017). In both, the rule-local penalty removes $\mathcal W$ and retains 0.98–1.03 of the score-level gap on Adult, Adult with *young*, COMPAS and Census-KDD, with significant shifts of $\mathcal R$ (paired Nadeau–Bengio $p \leq 0.013$); on Adult, decision-level FDP is 0.185 without and 0.184 with the penalty for the linear gate, and 0.184 and 0.185 for MLP experts. On Bank and Default it retains 0.91–1.07. As for FairTSK, the small datasets differ: on German the penalty retains 0.96 (linear gate) and 0.58 (MLP experts) of the gap; on Student, where the gap of the linear-gate model is almost entirely routing without a penalty, the linear gate retains 0.83 of it and the MLP experts lose it, so displacement cannot be identified there. Displacement is a property of models with learned routing and a locally constrained output, not of fuzzy systems; the fuzzy rule base contributes readable antecedents for the regions involved.

*Displacement does not depend on the weighting, and is consistent with an unchanged fit.* With the coverage and rates of either group as Oaxaca–Blinder reference instead of midpoints, $\mathcal W$ of the unconstrained model is −0.076 or −0.097 on Adult and −0.066 or −0.061 on COMPAS, and under the rule-local penalty it is 0.000 for all three weightings (Table S26). Test log-loss is 0.318, 0.316 and 0.318 for the first-order, rule-local and zero-order models on Adult and 0.601, 0.600 and 0.600 on COMPAS: the first-order consequents add no measurable fit. This is the sign of a small $\varepsilon_0$ that Section 4.3 calls necessary but not sufficient, so it is consistent with, but does not prove, the condition under which Theorem 2 predicts that the rule-local penalty leaves the gap in place. On COMPAS the penalty reduces the usage-weighted norm of the consequent slopes from 1.15 to 0.28, moving the model towards a zero-order rule base; on Adult the norm changes little (1.77 to 1.60) and $\mathcal W$ vanishes nonetheless.

## 6.4 A controlled test of Theorem 2

Table 6 and Fig. 3 report the synthetic study for $\rho = 0.6$. The retained gap is the ratio of the score-level gap after the penalty to the unconstrained gap.

**Table 6** Synthetic study ($\rho = 0.6$, means over 7 seeds; the standard deviations of the retained gap under the rule-local penalty are shown in Fig. 3). Scen.: scenario (linear, nonlinear); Antec.: antecedents (trainable, fixed); Ret. RL / Ret. T: retained score-level gap $\Delta_\lambda/\Delta_0$ under the rule-local and the total penalty ($\lambda = 100$); Ret. dec.: the same for the decision-level gap; $|\mathcal W|$ RL: within-rule term after the rule-local penalty. Bound: the bound of Theorem 2, $\kappa_\mu\sqrt{\hat\varepsilon_0/(2\pi(1-\pi))}$, the largest distance from $\Delta_G(\eta)$ that Theorem 2(ii) allows for the score-level gap after the rule-local penalty, with $\hat\varepsilon_0$ in place of $\varepsilon_\Omega$; it excludes a gap of zero only where it is smaller than $|\Delta_G(\eta)|$. $\hat\varepsilon_0$: excess risk of a zero-order rule base with the same $L$ and antecedent mode (an upper bound on $\varepsilon_\Omega$); $\Delta_0$: unconstrained score-level gap. The total penalty was run for all $L$ in the linear scenario and for $L \in \{1,16\}$ in the nonlinear one.

| **Scen.** | **Antec.** | $L$ | $\hat\varepsilon_0$ | $\Delta_0$ | **Ret. RL** | **Ret. T** | **Ret. dec. RL / T** | $|\mathcal W|$ **RL** | $|\Delta_G(\eta)|$ | **Bound** |
|---|---|---|---|---|---|---|---|---|---|---|
| lin. | train. | 1 | 0.2353 | −0.216 | 0.01 | 0.01 | 0.02 / 0.02 | 0.0029 | 0.219 | 0.774 |
| lin. | train. | 2 | 0.0005 | −0.218 | 1.01 | 0.00 | 1.00 / 0.08 | 0.0000 | 0.219 | 0.037 |
| lin. | train. | 4 | 0.0011 | −0.218 | 1.01 | 0.02 | 1.01 / 0.12 | 0.0000 | 0.219 | 0.052 |
| lin. | train. | 8 | 0.0014 | −0.217 | 1.00 | 0.01 | 0.99 / 0.12 | 0.0000 | 0.219 | 0.060 |
| lin. | train. | 16 | 0.0013 | −0.216 | 1.01 | 0.01 | 1.00 / 0.09 | 0.0000 | 0.219 | 0.057 |
| lin. | train. | 32 | 0.0019 | −0.217 | 1.00 | 0.01 | 1.00 / 0.09 | 0.0000 | 0.219 | 0.069 |
| lin. | fixed | 4 | 0.1575 | −0.215 | 0.22 | — | 0.37 / — | 0.0034 | 0.219 | 0.633 |
| lin. | fixed | 16 | 0.1320 | −0.214 | 0.31 | — | 0.52 / — | 0.0032 | 0.219 | 0.579 |
| nonlin. | train. | 1 | 0.2833 | −0.191 | 0.01 | 0.01 | 0.01 / 0.01 | 0.0027 | 0.197 | 0.849 |
| nonlin. | train. | 2 | 0.1730 | −0.191 | 0.58 | — | 0.75 / — | 0.0028 | 0.197 | 0.663 |
| nonlin. | train. | 4 | 0.0280 | −0.194 | 0.98 | — | 1.02 / — | 0.0005 | 0.197 | 0.267 |
| nonlin. | train. | 8 | 0.0072 | −0.192 | 1.01 | — | 1.01 / — | 0.0001 | 0.197 | 0.136 |
| nonlin. | train. | 16 | 0.0054 | −0.194 | 1.00 | 0.01 | 1.00 / 0.13 | 0.0001 | 0.197 | 0.117 |
| nonlin. | train. | 32 | 0.0048 | −0.195 | 1.00 | — | 1.00 / — | 0.0000 | 0.197 | 0.111 |
| nonlin. | fixed | 4 | 0.2417 | −0.169 | 0.36 | — | 0.53 / — | 0.0026 | 0.197 | 0.784 |
| nonlin. | fixed | 16 | 0.2247 | −0.166 | 0.51 | — | 0.73 / — | 0.0019 | 0.197 | 0.756 |

![**Fig. 3** Share of the gap retained under the rule-local penalty (λ = 100) against the excess risk of a zero-order rule base with the same antecedent family (log scale), for both scenarios and for trainable, centres-frozen (Table S27) and fixed antecedents (ρ = 0.6, mean ± s.d. over 7 seeds; 5 for centres frozen)](figures/fig_synth_displacement.png)

- *Complete displacement when $\hat\varepsilon_0$ is small.* In the linear scenario this holds by construction: two rules with trainable Gaussian antecedents and constant outputs near 0 and 1 represent the linear logit closely, so the condition of Theorem 2 is met and the informative evidence comes from the nonlinear scenario and the real data. With trainable antecedents and $L \geq 2$ (linear) or $L \geq 4$ (nonlinear), $\hat\varepsilon_0 \leq 0.028$ nats and the rule-local penalty retains 0.98–1.01 of the gap while $|\mathcal W| \leq 0.0005$; the total penalty removes it (retained ≤ 0.02). The result is the same for $\rho = 0.3$ and $0.9$ (retained 0.99–1.01; Table S28).
- *No displacement with one rule.* For $L = 1$ the rule-local penalty retains 0.01 of the gap, like the total penalty (Corollary 2).
- *Partial displacement when routing is restricted.* With frozen antecedents ($\hat\varepsilon_0$ = 0.13–0.24) the penalty retains 0.22–0.51 of the gap, and in the nonlinear scenario with $L = 2$ ($\hat\varepsilon_0 = 0.17$) 0.58 ± 0.20. The same penalty removes half to three quarters of the gap when the antecedents cannot move and none of it when they can, which shows directly that the gap is re-routed.

Further configurations fill the range of $\hat\varepsilon_0$ between 0.028 and 0.13 nats (Table S27). With trainable antecedents and $L = 3$ in the nonlinear scenario ($\hat\varepsilon_0 = 0.061$) and with frozen centres but trainable widths and gates ($\hat\varepsilon_0 = 0.005$–0.125), the penalty retains 0.88–1.00 of the gap, at a cost of up to five accuracy points; with centres, widths and gates frozen, $\hat\varepsilon_0$ stays at 0.13 (linear) and 0.22 (nonlinear) up to $L = 128$, and the retained gap at 0.32–0.54. Near $\hat\varepsilon_0 = 0.13$ the retained gap is 0.88 in one configuration and 0.32 in another. The certificate of Theorem 2 is informative only where $\hat\varepsilon_0$ is very small (Table 6): in the linear scenario with trainable antecedents and $L \geq 2$ it is 0.04–0.07 against $|\Delta_G(\eta)| = 0.22$, so it guarantees that the gap after the penalty is at least 0.15 in absolute value, about 68% of the Bayes gap; in the nonlinear scenario it is weak for $L \geq 8$ (0.11–0.14 against 0.20) and vacuous for $L = 4$ (0.27), although displacement there is complete. $\hat\varepsilon_0$ is thus neither a sharp certificate nor a predictor of the retained share; what separates the cases is whether the memberships can move, and trainable widths and gates suffice. We do not claim a threshold. At decision level the retained gap is 0.99–1.02 in the configurations with complete displacement. In the alignment runs, the regulariser and optimisation-gap terms that separate Corollary 3 from Theorem 2 were at most 0.018 and between −0.061 and +0.015 nats, and displacement was the same under both protocols (Table S29); because $\delta$ is measured after training, Corollary 3 cannot fail in these runs, and the table is an accounting of these terms, not a test.

## 6.5 A rule-level audit and proxy removal

Table 7 shows the rules with the largest shares (Section 4.2) of the gap of a zero-order FairTSK on Adult (split 0), without a penalty and with $\lambda_f = 10$. For a zero-order rule base the gap is pure routing (Corollary 1). The table describes one model and is an illustration, not evidence about Adult; Table 8 then repeats the analysis for first-order models without the marital variables over 10 splits.

**Table 7** Rules with the largest centred share of the gap, zero-order FairTSK on Adult (split 0), without penalty, with the total penalty and with the share penalty (8) at $\lambda = 10$. Antecedents: the six with the largest relevance $\varrho_{lj}$, centres in original units ("<", ">": centre outside the observed range; "(absent)": the rule prefers the category to be absent). The share of rule $l$ is $(m_{l}^{G} - m_{l}^{\neg G})(g_{l} - c)$, with $c$ the mean score.

| **λ** | **Rule** | **Antecedents (six most relevant)** | $g_l$ | **Coverage women / men** | **Centred share** |
|---|---|---|---|---|---|
| 0 | R9 | age High (≈51.6) ∧ education-num High (≈15.4) ∧ marital-status = married ∧ hours-per-week High (≈69.7) ∧ occupation = other-service (absent) ∧ relationship = unmarried (absent) | 0.99 | 0.018 / 0.074 | −0.042 |
| 0 | R6 | education-num High (>16) ∧ age High (≈53.7) ∧ relationship = own-child (absent) ∧ hours-per-week High (≈55.3) ∧ occupation = other-service (absent) ∧ marital-status = never-married (absent) | 0.98 | 0.016 / 0.065 | −0.036 |
| 0 | R12 | education-num Low (≈4.47) ∧ capital-gain Low (<0) ∧ capital-loss Low (<0) ∧ marital-status = married (absent) ∧ fnlwgt Low (<1.38e+04) ∧ hours-per-week Low (≈21.3) | 0.01 | 0.154 / 0.059 | −0.023 |
| 0 | R7 | capital-gain Low (<0) ∧ marital-status = married (absent) ∧ education-num Low (≈4.44) ∧ hours-per-week Low (≈12.4) ∧ occupation = exec-managerial (absent) ∧ relationship = husband (absent) | 0.01 | 0.136 / 0.066 | −0.016 |
| 0 | R2 | hours-per-week Low (≈5.47) ∧ capital-gain Low (<0) ∧ education-num Low (≈5.37) ∧ marital-status = married (absent) ∧ occupation = prof-specialty (absent) ∧ capital-loss Low (<0) | 0.00 | 0.107 / 0.043 | −0.016 |
| 0 | Σ all 16 rules (Σ abs. shares) | | | | −0.1953 (0.223; direct: −0.1953) |
| 10 | R14 | age High (≈71.2) ∧ education-num High (>16) ∧ marital-status = married ∧ marital-status = never-married (absent) ∧ relationship = not-in-family (absent) ∧ relationship = wife | 0.95 | 0.094 / 0.032 | +0.044 |
| 10 | R6 | relationship = own-child (absent) ∧ education-num High (>16) ∧ age High (≈54.6) ∧ hours-per-week High (≈58.1) ∧ occupation = handlers-cleaners (absent) ∧ marital-status = never-married (absent) | 0.95 | 0.022 / 0.067 | −0.032 |
| 10 | R9 | age High (≈63.7) ∧ hours-per-week High (≈68.4) ∧ education-num High (>16) ∧ relationship = not-in-family (absent) ∧ marital-status = never-married (absent) ∧ occupation = other-service (absent) | 0.90 | 0.022 / 0.066 | −0.029 |
| 10 | R15 | age Low (<17) ∧ capital-gain Low (<0) ∧ capital-loss Low (<0) ∧ hours-per-week Low (≈15.6) ∧ occupation = prof-specialty (absent) ∧ marital-status = never-married | 0.01 | 0.134 / 0.065 | −0.016 |
| 10 | R10 | age High (≈80.1) ∧ capital-gain Low (<0) ∧ capital-loss Low (<0) ∧ relationship = own-child (absent) ∧ relationship = husband ∧ marital-status = never-married (absent) | 0.03 | 0.048 / 0.093 | +0.009 |
| 10 | Σ all 16 rules (Σ abs. shares) | | | | −0.0306 (0.165; direct: −0.0306) |
| 10 (share) | R6 | age High (≈56.2) ∧ relationship = own-child (absent) ∧ education-num High (>16) ∧ occupation = handlers-cleaners (absent) ∧ hours-per-week High (≈59.4) ∧ marital-status = never-married (absent) | 0.99 | 0.052 / 0.068 | −0.013 |
| 10 (share) | R9 | age High (≈56.1) ∧ education-num High (≈15.6) ∧ occupation = other-service (absent) ∧ relationship = not-in-family (absent) ∧ hours-per-week High (≈64.3) ∧ marital-status = never-married (absent) | 0.98 | 0.054 / 0.059 | −0.004 |
| 10 (share) | R14 | age High (≈66.7) ∧ marital-status = never-married (absent) ∧ education-num High (>16) ∧ relationship = not-in-family (absent) ∧ fnlwgt High (≈4.92e+05) ∧ occupation = Craft-repair (absent) | 0.84 | 0.042 / 0.046 | −0.002 |
| 10 (share) | R4 | hours-per-week Low (≈14.3) ∧ capital-gain Low (<0) ∧ relationship = husband ∧ capital-loss Low (<0) ∧ fnlwgt Low (≈5.44e+04) ∧ occupation = prof-specialty (absent) | 0.01 | 0.063 / 0.055 | −0.002 |
| 10 (share) | R12 | capital-gain Low (<0) ∧ capital-loss Low (<0) ∧ fnlwgt Low (<1.38e+04) ∧ hours-per-week Low (≈17.8) ∧ relationship = wife (absent) ∧ occupation = prof-specialty (absent) | 0.01 | 0.079 / 0.072 | −0.002 |
| 10 (share) | Σ all 16 rules (Σ abs. shares) | | | | −0.0317 (0.032; direct: −0.0317) |

Without a penalty the gap (−0.195) has two sources: two high-score rules combining high age, education and hours with *married* status cover men about four times as heavily as women, and three low-score rules combining low education and few hours with the *absence* of married status cover women 2.1–2.6 times as heavily as men. With the penalty the gap shrinks to −0.031, partly through a high-score rule whose antecedents include *married* and *relationship = wife* and which covers women three times as heavily as men (+0.044): the penalty reduced the gap by targeting a subgroup of women through a proxy. Its absolute rule shares sum to 0.165, five times the gap (compensation 0.134). For a zero-order rule base the within shares are zero, so the share and the split-share penalties coincide. The share penalty at the same $\lambda$ reaches the same gap (−0.032) without such a rule: every share but one (+0.0002) has the sign of the gap, the largest is −0.013, the absolute shares sum to 0.032, and the high-score rules cover women and men at similar rates (0.052 against 0.068 for the largest one); test accuracy is 0.832 against 0.826. The rules are readable but imperfect as linguistic statements. Labels such as *High* and *Low* are attached to learned Gaussian centres, not to a fixed linguistic partition; some centres lie outside the observed range; and some antecedents are redundant (e.g. *married* together with *never-married (absent)*).

**Table 8** Adult with and without marital status and relationship (first-order FairTSK, test data, means over 10 splits, all s.d. below 0.01). Last columns: AUC for sex of the normalised firing of the four rules with the largest absolute share (selected on validation data; AUC on test data) versus the other twelve, and single-feature AUC for sex of the three most relevant features of those four rules versus all features.

| **Inputs** | **Model** | **Accuracy** | **FDP** | $\mathcal R$ / $\mathcal W$ | **Sex AUC of firing: top-4 / other rules** | **Sex AUC of features: top-4 rules / all** |
|---|---|---|---|---|---|---|
| all features | unconstrained | 0.852 | 0.189 | −0.101 / −0.086 | 0.631 / 0.604 | 0.593 / 0.522 |
| all features | rule-local, λ=100 | 0.853 | 0.187 | −0.188 / 0.000 | 0.699 / 0.686 | 0.600 / 0.522 |
| without marital, relationship | unconstrained | 0.825 | 0.108 | −0.056 / −0.052 | 0.586 / 0.554 | 0.552 / 0.512 |
| without marital, relationship | rule-local, λ=100 | 0.826 | 0.102 | −0.108 / 0.000 | 0.613 / 0.575 | 0.558 / 0.512 |
| without marital, relationship | total, λ=10 | 0.818 | 0.058 | −0.027 / −0.003 | — | — |
| without marital, relationship | total, λ=100 | 0.811 | 0.045 | −0.011 / +0.005 | — | — |

Removing the two variables roughly halves the unconstrained gap (0.189 to 0.108) at a cost of 2.7 accuracy points, but displacement persists: under the rule-local penalty the gap is 0.102, with $\mathcal W = 0$ (the small reduction is not significant: Nadeau–Bengio $p = 0.08$). Only the total penalty reduces it substantially (0.058 at $\lambda = 10$). Without the marital variables, the firing of the four rules carrying the gap, selected on validation data and evaluated on test data, is slightly more associated with sex than that of the other rules (AUC 0.613 versus 0.575, Nadeau–Bengio $p = 0.001$), and their most relevant features are slightly more associated with sex than the average feature (0.558 versus 0.512, $p < 0.001$), led by hours per week (single-feature AUC 0.65). These are small effects. The same features would be found by a feature-level attribution of the gap (Begley et al. 2020). What the decomposition adds is the information that the gap now runs *between* rules rather than within them, which is exactly what a within-rule audit would miss.

## 6.6 Compensation and the decomposition-based penalties

The total penalty closes the gap, but Section 4.4 asks how. We compare it with the share penalty $\Omega_S$ and the split-share penalty $\Omega_{RW}$ (8) on the same grid (Table 9), and measure compensation by $K := \max(C, |\mathcal R| + |\mathcal W| - |\Delta_G|)$, a lower bound on the total compensation $C_{RW}$ (7) that is available for every model; for the split-share models we also report $C_{RW}$ itself. All gaps in this section are score-level gaps, the quantity that the decomposition and the penalties concern.

**Total penalty.** $K$ grows while the gap shrinks (Fig. 4): on Adult at $\lambda = 10$ it is 0.043 against a remaining score-level gap of 0.027, and on Adult with *young* at $\lambda = 30$ it is 0.125 against 0.010, so the absolute rule shares sum to about fourteen times the score-level gap; on COMPAS and Default it reaches 0.014–0.015 and on Bank 0.009. These values are not an artefact of centring the shares at the mean score: the convention-free $C_{\min}$ of Section 4.4 is 0.028 on Adult at $\lambda = 10$ and 0.063 and 0.057 on Adult with *young* at $\lambda = 10$ and 30 (absolute shares summing to about seven times the gap under the most favourable centring; Table S30). Compensation at score level need not show in decisions: on Adult with *young* at $\lambda = 30$, decision-level FDP is still 0.116.

**Share penalty.** It removes the compensation between rules ($C \leq 0.003$ on every dataset and grid value except Student at $\lambda \leq 10$, 0.008–0.013), but, as the example of Section 4.4 predicts, part of it moves inside the rules: $|\mathcal R| + |\mathcal W| - |\Delta_G|$ is 0.009 on Adult at $\lambda = 10$ and 0.006 and 0.014 on Adult with *young* at $\lambda = 10$ and 30, the last against a gap of 0.011 (Table S31).

**Split-share penalty.** It removes both forms: on Adult, Adult with *young*, COMPAS, Census-KDD and Bank, $C_{RW} \leq 0.001$ at every grid value; on Default, Diabetes and German it is at most 0.005, and on Student at most 0.016, at small $\lambda$, where the unconstrained Student model already has 0.017. The reduction of $K$ relative to the total penalty is significant across splits on Adult and Adult with *young* for $\lambda \geq 3$ (except $\lambda = 100$ on Adult with *young*), on COMPAS for $\lambda \geq 10$, on Census-KDD at $\lambda = 100$ and on Default and Bank at every grid value (paired Nadeau–Bengio $p \leq 0.049$); on German, Student and Diabetes, where compensation is small under every penalty, no difference is significant.

**Table 9** Total (T), share (S) and split-share (RW) penalty on FairTSK (same grid $\lambda \in \{0,1,3,10,30,100\}$; test data, means over splits). HV (9) of the test front and of the validation-selected front; operating point at $\epsilon = 0.05$ (on Adult with *young* no family reaches $\epsilon$ on validation data in every split, and the least unfair configuration is then used); compensation $K = \max(C, |\mathcal R| + |\mathcal W| - |\Delta_G|)$ at the operating point.

| **Dataset** | **HV T** | **HV S** | **HV RW** | **HV val. T** | **HV val. S** | **HV val. RW** | **acc T** | **FDP T** | **acc RW** | **FDP RW** | $K$ **T** | $K$ **S** | $K$ **RW** |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| German | 0.172 | 0.172 | 0.171 | 0.149 | 0.157 | 0.158 | 0.742 | 0.032 | 0.746 | 0.037 | 0.002 | 0.001 | 0.004 |
| Student | 0.080 | 0.077 | 0.082 | 0.047 | 0.035 | 0.035 | 0.852 | 0.026 | 0.850 | 0.024 | 0.011 | 0.005 | 0.004 |
| COMPAS | 0.104 | 0.099 | 0.096 | 0.104 | 0.099 | 0.096 | 0.565 | 0.020 | 0.561 | 0.017 | 0.010 | 0.000 | 0.000 |
| Default | 0.179 | 0.180 | 0.180 | 0.174 | 0.179 | 0.178 | 0.819 | 0.018 | 0.819 | 0.019 | 0.008 | 0.002 | 0.002 |
| Bank | 0.095 | 0.095 | 0.096 | 0.091 | 0.092 | 0.091 | 0.893 | 0.014 | 0.893 | 0.014 | 0.003 | 0.000 | 0.001 |
| Adult | 0.354 | 0.356 | 0.357 | 0.345 | 0.345 | 0.348 | 0.840 | 0.049 | 0.840 | 0.043 | 0.020 | 0.000 | 0.000 |
| Diabetes | 0.012 | 0.012 | 0.012 | 0.011 | 0.011 | 0.011 | 0.889 | 0.000 | 0.889 | 0.001 | 0.003 | 0.001 | 0.001 |
| Census-KDD | 0.219 | 0.218 | 0.219 | 0.218 | 0.218 | 0.218 | 0.953 | 0.044 | 0.953 | 0.043 | 0.000 | 0.000 | 0.000 |
| Adult, *young* | 0.188 | 0.217 | 0.222 | 0.188 | 0.216 | 0.221 | 0.820 | 0.087 | 0.806 | 0.059 | 0.063 | 0.000 | 0.000 |

![**Fig. 4** Compensation $K$ of FairTSK along the trade-off grid under the total, share and split-share penalties, with the absolute score-level gap, which is almost the same for the three penalties (test data, mean over splits)](figures/fig_compensation.png)

**Cost.** At the level of the accuracy–fairness trade-off we detected no difference between the split-share and the total penalty (Table 9): over the eight datasets the HV difference is −0.0004 on test fronts (6 datasets larger, 2 smaller; Wilcoxon $p = 0.55$) and −0.0005 on validation-selected fronts ($p = 0.84$), and the accuracy difference at $\epsilon = 0.05$ is −0.0002 ($p = 0.64$). With eight datasets these tests have little power, and we do not claim equivalence; on Student the validation-selected front of both decomposition-based penalties is smaller (0.035 against 0.047). At the operating points, $K$ is smaller under the split-share penalty on six datasets and larger on one ($p = 0.031$). Of the 45 paired comparisons of accuracy and of decision-level FDP along the grid, only those on Adult with *young* at $\lambda = 30$ (accuracy 0.821 against 0.835, $p = 0.016$; FDP 0.086 against 0.116, $p = 0.014$) and one FDP difference at $\lambda = 3$ reach $p < 0.05$ (no correction for multiplicity): at the same score-level gap of 0.010, the split-share penalty moves the decisions further towards parity, at a cost in accuracy. On that dataset its front is larger than that of the total penalty (0.222 against 0.188, Nadeau–Bengio $p = 0.14$). Like any parity penalty, both raise the equalised-odds difference, by the same amount (Adult, $\lambda = 100$: 0.335 and 0.337, against 0.095 without a penalty).

**Mixtures of experts.** At $\lambda = 10$ the split-share penalty lowers $K$ from 0.070 and 0.077 (total penalty) and 0.003 and 0.007 (share penalty) to 0.000 and 0.001 on Adult, and from 0.139 and 0.096 (total) and 0.012 and 0.010 (share) to 0.001 and 0.000 on Adult with *young*, for the linear gate and the MLP experts. On German and Student it lowers $K$ from 0.042–0.054 to 0.012–0.021, so $\lambda = 10$ does not remove all compensation there (Table S25). The rule-local penalty itself raises $K$ (Adult, linear gate: 0.018 without and 0.040 with it), as Theorem 2 leads one to expect.

**What the penalties certify.** After training with the split-share penalty, no rule carries more than $\sqrt{\Omega_{RW}}$ of the gap in either direction, through routing or within the rule (Proposition 4), whereas the total penalty certifies only the sum; the certificate concerns the mean-centred shares of the given parametrisation, and Table S30 shows that the centring matters for the size of the routing shares. Whether compensation is harmful depends on whether the rules are meaningful strata; where the split-share penalty drives $C_{RW}$ to zero, every rule moves the score gap in the same direction, and the rule-level audit has nothing to uncover at this level; because the rules are soft, finer subgroups within a rule can still be treated differently.


# 7. Discussion and limitations

**What the fuzzy rule base contributes.** The experiments separate two claims that can be made for neuro-fuzzy models. The first, that a fuzzy rule base yields a better accuracy–fairness trade-off, is not supported: FairTSK and a ReLU network with the same penalty cannot be distinguished, FairTSK is not significantly better than five recent penalties and is not the best-ranked method on validation-selected fronts, and for *young* on Adult an HSIC penalty has a clearly better front and Exponentiated Gradient a larger one. The second, that it makes a model's unfairness legible, holds in a limited sense. The decomposition shows where a gap sits, and it exposes a behaviour, displacement, that every scalar metric of Section 6.1 misses. But the decomposition applies to any convex mixture, including mixtures of experts and decision trees; displacement occurs in a mixture of experts without fuzzy antecedents; and fair trees and rule lists are much shorter and match FairTSK's front on five of the eight datasets. What the fuzzy formulation adds is specific: a protected group stated as a linguistic term with an explicit membership function, and soft, linguistically labelled regions to which a routing share can be attributed.

**Implications.** (i) Local and group criteria must be stated and audited separately: requiring that individuals who match the same rule be treated alike leaves the group gap within $\kappa_\mu\sqrt{\varepsilon_\Omega/(2\pi(1-\pi))}$ of the Bayes gap, and on Adult and COMPAS it left it within 0.01 of the unconstrained model. This is a concrete case of the concern that conditional parity with respect to learned strata can be satisfied while the group disparity persists (Lipton et al. 2018; Kearns et al. 2018). (ii) More flexible routing displaces more; restricting it (a single rule, fixed antecedents) restores the effect of a local penalty, at the price of accuracy. (iii) Removing proxies is not a remedy if the remaining features still let the antecedents separate the groups. (iv) A small group gap is not evidence that the model treats the group alike everywhere: the total penalty reached small gaps on Adult partly through components that favour and disfavour the group, a penalty on whole component shares moved part of it inside the components, and the split-share penalty removed both forms on the datasets where they were large, without a detectable loss in the trade-off (on the small German and Student datasets it reduced, but did not remove, the compensation of the mixtures of experts). Where a parity constraint is imposed on a mixture, we recommend the split-share penalty, or at least reporting the routing and within-component terms and the compensation next to the gap. It is stricter than demographic parity alone and is not free when the gap is small: on Adult with *young* at $\lambda = 30$ it reached a lower decision-level gap than the total penalty at 1.4 points lower accuracy (0.821 against 0.835). Like any parity penalty, it raises error-rate disparities such as the equalised-odds difference. (v) A penalty for a named group is itself local along the axis of the sensitive variable: FDP for *young* moved disparity to the over-60s on Bank. The specification of the protected group is therefore a normative decision that the penalty cannot make, and the bands it leaves out need to be audited too.

**Normative scope.** The groups follow the benchmark conventions (Le Quy et al. 2022) and were chosen because they make a gap large enough to decompose, not because demographic parity is the appropriate target for each of them. For *young* on Adult the favourable rate is 0.019 for age ≤ 25 against 0.300 above, largely because earnings rise with age; enforcing parity there would be hard to defend in most applications, and conditioning on age-related legitimate factors may be what the law requires (Kamiran et al. 2013). On Bank and Default the protected group has the higher favourable rate, so the penalty lowers it. The results do not depend on these choices: Theorems 1 and 2 concern whatever group gap the analyst decides to control, and the decomposition is equally useful for auditing a gap that is not to be removed. We use the legacy benchmarks rather than the Folktables tasks built on recent American Community Survey data (Ding et al. 2021) because the evidence for displacement requires Bayes-level information (the synthetic study) and models with learned routing, not a particular population; a replication on Folktables is the most direct test of external validity that we have not carried out.

**Limitations.**

- *Theory.* Theorem 2 is a sufficient, population-level condition whose constant is not tight; $\varepsilon_\Omega$, and hence the certificate of Corollary 3, requires $\eta$ and is available only on synthetic data. We give no necessary conditions and no finite-sample bounds, and Corollary 4 bounds the decomposition-based penalties only through the excess risk of a constant score, which is loose; the mini-batch estimates of (5) are ratios and can be noisy for rules that cover few members of a group. The Lipschitz bound of Proposition S1 is not informative in practice.
- *Decomposition.* The split into $\mathcal R$ and $\mathcal W$ and the rule shares depend on the parametrisation; they explain the fitted model, not the data. Theorem 1 concerns scores, not decisions. Rule-level attributions are not stable across splits or after compaction; only the features that carry the gap are (Table S32; Table S33).
- *Interpretability.* First-order consequents are dense (on average 8 to 386 non-zero weights per rule, depending on the dataset); every rule fires everywhere to some degree; antecedent labels are attached to learned centres; no human-subject evaluation was carried out. We did not compare the audit empirically with Shapley-based attributions of the gap (Begley et al. 2020), which answer a different question (which features, not which model components).
- *Experiments.* At decision level, displacement on real data is clear only on the two datasets with a large gap (Adult and COMPAS); at score level it is complete on four datasets, complete for one of two penalty strengths on German and partial on Census-KDD and Student, and the gaps of Default and Bank (about 0.02) are too small for their decision-level changes to be interpreted. Six of the eight main groups are crisp; the fuzzy group was tested on German and Bank and, in a separate run, on Adult. Baselines were run on small fixed grids rather than tuned to a common budget, and the grids of the recent penalties were set on validation data of split 0; on Adult with *young* the fixed grids of most families never reached the parity target, which we address only by a sensitivity analysis (Table S15); HV favours families with more configurations; only demographic parity was enforced, which raised equalised-odds differences and made the COMPAS operating points nearly trivial. Hyperparameters of FairTSK were fixed in a pilot on split 0 of two datasets; removing that split changed no conclusion. Adult reflects 1994 census data (Ding et al. 2021), and COMPAS labels encode policing practices (Angwin et al. 2016). The ablation of the model components is in Table S34, and training time grows linearly with the numbers of instances, rules and features (Table S35; Fig. S3).

# 8. Conclusion

The parity gap of a classifier that routes inputs through learned components splits exactly into a routing and a within-component part; we used a TSK rule base, with protected groups defined by membership functions (fuzzy demographic parity), to measure both. The decomposition shows that a within-component penalty, a learned form of conditional statistical parity, can remove within-component disparity while the group gap survives through re-routing. We gave a sufficient condition for this displacement, extended it to regularised and approximately trained models, checked it where the Bayes score is known, and observed it on Adult, for sex and for the fuzzy group *young*, on COMPAS, partially on Census-KDD, and in two mixtures of experts without fuzzy antecedents. The decomposition also shows that a penalty on the whole gap can close it by compensation between and inside components, and it yields a split-share penalty that bounds every component's routing and within-component contribution; in our experiments it removed the compensation where it was large and reduced it on most of the others, and we detected no loss in the trade-off relative to the whole-gap penalty. The fairness-aware TSK classifier was not distinguishable from a neural network with the same penalty and not better than five recent fairness losses. The practical lesson is that local fairness constraints and group parity must be audited separately, that a small gap should be reported together with its compensation, and that a fuzzy group specification makes explicit, but does not settle, whom a parity constraint protects. Extending the decomposition to error-rate criteria and intersecting fuzzy groups, decision-level versions of the share penalty and necessary conditions for displacement are open problems.

# Statements and Declarations

**Funding.** This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

**Competing interests.** The authors have no relevant financial or non-financial interests to disclose.

**Ethics approval and consent.** Not applicable: the study uses only publicly available, de-identified benchmark datasets.

**Author contributions.** R. Imamguluyev: conceptualization, methodology, formal analysis, software, investigation, validation, data curation, visualization, writing – original draft, writing – review and editing. N. Abbasov: conceptualization, data curation, validation, writing – review and editing. M. Abbasova: conceptualization, data curation, validation, writing – review and editing. All authors read and approved the final manuscript.

**Data availability.** All datasets are publicly available: Adult, Statlog (German Credit), Bank Marketing, Default of Credit Card Clients, Student Performance, Diabetes 130-US Hospitals and Census-Income (KDD) from the UCI Machine Learning Repository, and COMPAS from the ProPublica repository (Angwin et al. 2016).

**Code availability.** The model and preprocessing code, per-split results, the synthetic-study code and the scripts that generate every table and figure are archived on Zenodo (Imamguluyev 2026), https://doi.org/10.5281/zenodo.25133101 and developed at https://github.com/rahibaydinoglu-byte/fuzzy-demographic-parity; in the code, FairTSK is called ZadehNet.

**Use of generative AI.** The use of a large language model is described in Section 5 (Implementation and use of AI tools).


# References

Agarwal A, Beygelzimer A, Dudík M, Langford J, Wallach H (2018) A reductions approach to fair classification. In: Proceedings of the 35th International Conference on Machine Learning, PMLR 80, pp 60–69

Aïvodji U, Ferry J, Gambs S, Huguet M-J, Siala M (2021) FairCORELS, an open-source library for learning fair rule lists. In: Proceedings of the 30th ACM International Conference on Information and Knowledge Management (CIKM 2021). ACM. https://doi.org/10.1145/3459637.3481965

Alonso Moral JM, Castiello C, Magdalena L, Mencar C (2021) Explainable fuzzy systems: paving the way from interpretable fuzzy systems to explainable AI systems. Springer, Cham

Angwin J, Larson J, Mattu S, Kirchner L (2016) Machine bias. ProPublica, 23 May 2016

Barata AP, Takes FW, van den Herik HJ, Veenman CJ (2024) Fair tree classifier using strong demographic parity. Machine Learning 113:3305–3324. https://doi.org/10.1007/s10994-023-06376-z

Begley T, Schwedes T, Frye C, Feige I (2020) Explainability for fair machine learning. arXiv preprint arXiv:2010.07389

Bickel PJ, Hammel EA, O'Connell JW (1975) Sex bias in graduate admissions: data from Berkeley. Science 187(4175):398–404. https://doi.org/10.1126/science.187.4175.398

Bird S, Dudík M, Edgar R, Horn B, Lutz R, Milan V, Sameki M, Wallach H, Walker K (2020) Fairlearn: a toolkit for assessing and improving fairness in AI. Technical Report MSR-TR-2020-32, Microsoft

Blinder AS (1973) Wage discrimination: reduced form and structural estimates. Journal of Human Resources 8(4):436–455

Buyl M, Defrance M, De Bie T (2024) fairret: a framework for differentiable fairness regularization terms. In: Proceedings of the 12th International Conference on Learning Representations (ICLR)

Casillas J, Cordón O, Herrera F, Magdalena L (eds) (2003) Interpretability issues in fuzzy modeling. Studies in Fuzziness and Soft Computing, vol 128. Springer, Berlin

Caton S, Haas C (2024) Fairness in machine learning: a survey. ACM Computing Surveys 56(7):1–38. https://doi.org/10.1145/3616865

Chen J, Kallus N, Mao X, Svacha G, Udell M (2019) Fairness under unawareness: assessing disparity when protected class is unobserved. In: Proceedings of the Conference on Fairness, Accountability, and Transparency (FAT* 2019). ACM, pp 339–348. https://doi.org/10.1145/3287560.3287594

Chuang CY, Mroueh Y (2021) Fair mixup: fairness via interpolation. In: Proceedings of the 9th International Conference on Learning Representations (ICLR)

Corbett-Davies S, Pierson E, Feller A, Goel S, Huq A (2017) Algorithmic decision making and the cost of fairness. In: Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining. https://doi.org/10.1145/3097983.3098095

Cortez P, Silva A (2008) Using data mining to predict secondary school student performance. In: Proceedings of the 5th Future Business Technology Conference (FUBUTEC 2008), pp 5–12

Cover TM, Thomas JA (2006) Elements of information theory, 2nd edn. Wiley, Hoboken, NJ

Cui Y, Wu D, Xu Y (2021) Curse of dimensionality for TSK fuzzy neural networks: explanation and solutions. In: 2021 International Joint Conference on Neural Networks (IJCNN), Shenzhen, China. IEEE

Demšar J (2006) Statistical comparisons of classifiers over multiple data sets. Journal of Machine Learning Research 7:1–30

Ding F, Hardt M, Miller J, Schmidt L (2021) Retiring Adult: new datasets for fair machine learning. In: Advances in Neural Information Processing Systems 34, pp 6478–6490

Dwork C, Hardt M, Pitassi T, Reingold O, Zemel R (2012) Fairness through awareness. In: Proceedings of the 3rd Innovations in Theoretical Computer Science Conference, pp 214–226

European Parliament and Council of the European Union (2024) Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). Official Journal of the European Union, L series, 12 July 2024

Gacto MJ, Alcalá R, Herrera F (2010) Integration of an index to preserve the semantic interpretability in the multiobjective evolutionary rule selection and tuning of linguistic fuzzy systems. IEEE Transactions on Fuzzy Systems 18(3):515–531

Gacto MJ, Alcalá R, Herrera F (2011) Interpretability of linguistic fuzzy rule-based systems: an overview of interpretability measures. Information Sciences 181(20):4340–4360

Germino J, Moniz N, Chawla NV (2024) FairMOE: counterfactually-fair mixture of experts with levels of interpretability. Machine Learning 113:6539–6559. https://doi.org/10.1007/s10994-024-06583-2

Guidotti R, Monreale A, Ruggieri S, Turini F, Giannotti F, Pedreschi D (2018) A survey of methods for explaining black box models. ACM Computing Surveys 51(5):93:1–93:42

Guillaume S (2001) Designing fuzzy inference systems from data: an interpretability-oriented review. IEEE Transactions on Fuzzy Systems 9(3):426–443

Hamman F, Dutta S (2024) Demystifying local and global fairness trade-offs in federated learning using partial information decomposition. In: Proceedings of the 12th International Conference on Learning Representations (ICLR)

Han X, Chi J, Chen Y, Wang Q, Zhao H, Zou N, Hu X (2024) FFB: a fair fairness benchmark for in-processing group fairness methods. In: Proceedings of the 12th International Conference on Learning Representations (ICLR)

Hardt M, Price E, Srebro N (2016) Equality of opportunity in supervised learning. In: Advances in Neural Information Processing Systems 29

Hofmann H (1994) Statlog (German Credit Data). UCI Machine Learning Repository

Holm S (1979) A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics 6(2):65–70

Hwang S (2026) Fairness-aware mixture-of-experts via subgroup reweighting and gate regularization. arXiv:2608.22820

Imamguluyev R (2025) Integrating fuzzy logic with deep learning: a new approach to explainable artificial intelligence. In: Proceedings of the 6th International Conference on Mobile Computing and Sustainable Informatics (ICMCSI 2025), pp 1701–1706

Imamguluyev R (2026) Code and results for: Disparity displacement: when within-component fairness constraints fail in Takagi–Sugeno–Kang and mixture-of-experts classifiers, v1.4 [software]. Zenodo. https://doi.org/10.5281/zenodo.25133101

Jacobs RA, Jordan MI, Nowlan SJ, Hinton GE (1991) Adaptive mixtures of local experts. Neural Computation 3(1):79–87. https://doi.org/10.1162/neco.1991.3.1.79

Jang J-SR (1993) ANFIS: adaptive-network-based fuzzy inference system. IEEE Transactions on Systems, Man, and Cybernetics 23(3):665–685

Jiang Z, Han X, Fan C, Yang F, Mostafavi A, Hu X (2022) Generalized demographic parity for group fairness. In: Proceedings of the 10th International Conference on Learning Representations (ICLR). https://openreview.net/forum?id=YigKlMJwjye

Jui TD, Rivas P (2024) Fairness issues, current approaches, and challenges in machine learning models. International Journal of Machine Learning and Cybernetics 15:3095–3125. https://doi.org/10.1007/s13042-023-02083-2

Kallus N, Mao X, Zhou A (2022) Assessing algorithmic fairness with unobserved protected class using data combination. Management Science 68(3):1959–1981. https://doi.org/10.1287/mnsc.2020.3850

Kamiran F, Calders T (2012) Data preprocessing techniques for classification without discrimination. Knowledge and Information Systems 33(1):1–33

Kamiran F, Calders T, Pechenizkiy M (2010) Discrimination aware decision tree learning. In: Proceedings of the 10th IEEE International Conference on Data Mining (ICDM 2010). IEEE, pp 869–874. https://doi.org/10.1109/ICDM.2010.50

Kamiran F, Žliobaitė I, Calders T (2013) Quantifying explainable discrimination and removing illegal discrimination in automated decision making. Knowledge and Information Systems 35(3):613–644. https://doi.org/10.1007/s10115-012-0584-8

Ke G, Meng Q, Finley T, Wang T, Chen W, Ma W, Ye Q, Liu T-Y (2017) LightGBM: a highly efficient gradient boosting decision tree. In: Advances in Neural Information Processing Systems 30

Kearns M, Neel S, Roth A, Wu ZS (2018) Preventing fairness gerrymandering: auditing and learning for subgroup fairness. In: Proceedings of the 35th International Conference on Machine Learning, PMLR 80, pp 2564–2572

Kingma DP, Ba J (2015) Adam: a method for stochastic optimization. In: International Conference on Learning Representations

Kohavi R (1996) Scaling up the accuracy of naive-Bayes classifiers: a decision-tree hybrid. In: Proceedings of the Second International Conference on Knowledge Discovery and Data Mining, pp 202–207

Konishi T, Masuyama N, Casillas J, Nojima Y (2026) Fairness via fuzzy systems: analysis of accuracy-fairness trade-off by multi-objective fuzzy genetics-based machine learning. IEEE Transactions on Fuzzy Systems 34(2):650–664. https://doi.org/10.1109/TFUZZ.2025.3646867

Krasanakis E, Papadopoulos S (2024) Evaluating AI group fairness: a fuzzy logic perspective. arXiv preprint arXiv:2406.18939

Lane T, Kohavi R (2000) Census-Income (KDD). UCI Machine Learning Repository

Le Quy T, Roy A, Iosifidis V, Zhang W, Ntoutsi E (2022) A survey on datasets for fairness-aware machine learning. WIREs Data Mining and Knowledge Discovery 12(3):e1452. https://doi.org/10.1002/widm.1452

Li Z, Pérez-Suay A, Camps-Valls G, Sejdinovic D (2022) Kernel dependence regularizers and Gaussian processes with applications to algorithmic fairness. Pattern Recognition 132:108922. https://doi.org/10.1016/j.patcog.2022.108922

Lipton ZC, McAuley J, Chouldechova A (2018) Does mitigating ML's impact disparity require treatment disparity? In: Advances in Neural Information Processing Systems 31, pp 8125–8135

Lundberg SM, Lee S-I (2017) A unified approach to interpreting model predictions. In: Advances in Neural Information Processing Systems 30

Mary J, Calauzènes C, El Karoui N (2019) Fairness-aware learning for continuous attributes and treatments. In: Proceedings of the 36th International Conference on Machine Learning, PMLR 97, pp 4382–4391

Mehrabi N, Morstatter F, Saxena N, Lerman K, Galstyan A (2021) A survey on bias and fairness in machine learning. ACM Computing Surveys 54(6):115:1–115:35

Mendel JM (2017) Uncertain rule-based fuzzy systems: introduction and new directions, 2nd edn. Springer, Cham

Moro S, Cortez P, Rita P (2014) A data-driven approach to predict the success of bank telemarketing. Decision Support Systems 62:22–31

Nadeau C, Bengio Y (2003) Inference for the generalization error. Machine Learning 52(3):239–281

Oaxaca R (1973) Male–female wage differentials in urban labor markets. International Economic Review 14(3):693–709

Opacic A, Wei L, Zhou X (2026) Disparity analysis: a tale of two approaches. Journal of the Royal Statistical Society Series A: Statistics in Society 189(2):805–833. https://doi.org/10.1093/jrsssa/qnaf008

Paszke A et al (2019) PyTorch: an imperative style, high-performance deep learning library. In: Advances in Neural Information Processing Systems 32

Pedreschi D, Ruggieri S, Turini F (2008) Discrimination-aware data mining. In: Proceedings of the 14th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp 560–568. https://doi.org/10.1145/1401890.1401959

Pessach D, Shmueli E (2022) A review on fairness in machine learning. ACM Computing Surveys 55(3). https://doi.org/10.1145/3494672

Ribeiro MT, Singh S, Guestrin C (2016) "Why should I trust you?": explaining the predictions of any classifier. In: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp 1135–1144

Rudin C (2019) Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. Nature Machine Intelligence 1(5):206–215

Schuirmann DJ (1987) A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. Journal of Pharmacokinetics and Biopharmaceutics 15(6):657–680. https://doi.org/10.1007/BF01068419

Shah S, Ciucci D, Manzoni S, Zoppis I (2025) Neural networks bias mitigation through fuzzy logic and saliency maps. In: Proceedings of the 17th International Conference on Agents and Artificial Intelligence (ICAART), pp 1343–1351. https://doi.org/10.5220/0013366800003890

Sharma S, Henderson J, Ghosh J (2023) FEAMOE: fair, explainable and adaptive mixture of experts. In: Proceedings of the 32nd International Joint Conference on Artificial Intelligence (IJCAI), pp 492–500. https://doi.org/10.24963/ijcai.2023/55

Shazeer N, Mirhoseini A, Maziarz K, Davis A, Le Q, Hinton G, Dean J (2017) Outrageously large neural networks: the sparsely-gated mixture-of-experts layer. In: International Conference on Learning Representations

Strack B, DeShazo JP, Gennings C, Olmo JL, Ventura S, Cios KJ, Clore JN (2014) Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. BioMed Research International 2014:781670

Takagi T, Sugeno M (1985) Fuzzy identification of systems and its applications to modeling and control. IEEE Transactions on Systems, Man, and Cybernetics SMC-15(1):116–132

Talpur N, Abdulkadir SJ, Alhussian H, Hasan MH, Aziz N, Bamhdi A (2023) Deep neuro-fuzzy system application trends, challenges, and future perspectives: a systematic survey. Artificial Intelligence Review 56(2):865–913

Wan M, Zha D, Liu N, Zou N (2023) In-processing modeling techniques for machine learning fairness: a survey. ACM Transactions on Knowledge Discovery from Data 17(3):1–27. https://doi.org/10.1145/3551390

Wang X, Yang CC (2026) FairMoE-Health: fairness-aware mixture of experts for equitable multimodal clinical prediction. IEEE Journal of Biomedical and Health Informatics, early access. https://doi.org/10.1109/JBHI.2026.3733584

Wang G, Payani A, Lee M, Kompella RR (2024) Mitigating group bias in federated learning: beyond local fairness. Transactions on Machine Learning Research. https://openreview.net/forum?id=ANXoddnzct

Wu D, Yuan Y, Huang J, Tan Y (2020) Optimize TSK fuzzy systems for regression problems: minibatch gradient descent with regularization, DropRule, and AdaBound (MBGD-RDA). IEEE Transactions on Fuzzy Systems 28(5):1003–1015. https://doi.org/10.1109/TFUZZ.2019.2958559

Yang C, Zhan Z, Zhang C, Gong Y, Li Y, Meng Z, Liu J, Shen X, Tang H, Yuan G, Zhao P, Lin X, Wang Y (2025) FairSMOE: mitigating multi-attribute fairness problem with sparse mixture-of-experts. In: Proceedings of the 34th International Joint Conference on Artificial Intelligence (IJCAI), pp 610–618. https://doi.org/10.24963/ijcai.2025/69

Yeh I-C, Lien C-H (2009) The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients. Expert Systems with Applications 36(2):2473–2480

Zadeh LA (1968) Probability measures of fuzzy events. Journal of Mathematical Analysis and Applications 23(2):421–427

Zafar MB, Valera I, Gomez Rodriguez M, Gummadi KP (2017) Fairness constraints: mechanisms for fair classification. In: Proceedings of the 20th International Conference on Artificial Intelligence and Statistics, PMLR 54

Zemel R, Wu Y, Swersky K, Pitassi T, Dwork C (2013) Learning fair representations. In: Proceedings of the 30th International Conference on Machine Learning, PMLR 28(3), pp 325–333

Zhang BH, Lemoine B, Mitchell M (2018) Mitigating unwanted biases with adversarial learning. In: Proceedings of the 2018 AAAI/ACM Conference on AI, Ethics, and Society, pp 335–340

Zhang Y, Wang G, Chung F-L, Wang S (2022) A fuzzy system with common linear-term consequents equivalent to FLNN and GMM. International Journal of Machine Learning and Cybernetics 13(5):1475–1492. https://doi.org/10.1007/s13042-021-01460-z

Zhou T, Chung F-L, Wang S (2017) Deep TSK fuzzy classifier with stacked generalization and triplely concise interpretability guarantee for large data. IEEE Transactions on Fuzzy Systems 25(5):1207–1221

Zitzler E, Thiele L (1999) Multiobjective evolutionary algorithms: a comparative case study and the strength Pareto approach. IEEE Transactions on Evolutionary Computation 3(4):257–271
