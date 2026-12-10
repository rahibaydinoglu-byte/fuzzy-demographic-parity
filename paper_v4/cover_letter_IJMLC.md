**To the Editors-in-Chief, International Journal of Machine Learning and Cybernetics**

[DATE OF SUBMISSION]

Dear Editors,

On behalf of all authors, I submit the manuscript "Disparity displacement: when within-component fairness constraints fail in Takagi–Sugeno–Kang and mixture-of-experts classifiers" for consideration as a regular paper in the *International Journal of Machine Learning and Cybernetics*.

**Methodological contribution to machine learning.** Fairness constraints are increasingly imposed on the components of a model rather than on the model as a whole: on the experts of a mixture, the leaves of a tree or the rules of a rule base, in the hope that fair components make a fair model. The paper shows when this fails and how the failure can be avoided, for any classifier that routes inputs through learned components:

1. **An exact decomposition** of the demographic-parity gap of any convex mixture into a routing term (groups are sent to different components) and a within-component term, with per-component shares.
2. **Disparity displacement:** a sufficient condition under which a within-component penalty, a learned form of conditional statistical parity, cannot remove the group gap because the model re-routes the groups. The condition extends to regularised and approximately trained models; it is tested on synthetic data with known Bayes scores, on real data, and in two mixtures of experts (a linear softmax gate, and MLP experts with sparse top-2 gating) on all eight datasets.
3. **A penalty that uses the decomposition.** The standard penalty on the whole gap can close it by *compensation*: components that favour and disfavour the group cancel, and on Adult with the fuzzy group *young* the absolute component shares sum to up to fourteen times the remaining gap. A share penalty bounds every component's share (Proposition 4); across eight datasets its accuracy–fairness trade-off is not distinguishable from that of the whole-gap penalty, and it removes the compensation where the gap is large (Section 6.6).

Protected groups may be crisp or given by membership functions (fuzzy demographic parity), which connects the work to the cybernetics and fuzzy-systems readership of the journal; the fuzzy rule base is the measurement device, not a claimed improvement in accuracy. The paper reports this explicitly: the rule base is not distinguishable from a neural network with the same penalty and is not better than five recent in-processing fairness losses, under dataset-level statistics with validation-selected fronts.

The main text (about 11,500 words excluding tables and references; ten tables, four figures) is accompanied by Online Resource 1 with auxiliary proofs, additional tables and robustness analyses. Code, per-split results and the scripts that regenerate every table and figure are publicly available (GitHub and Zenodo, https://doi.org/10.5281/zenodo.25053854).

The manuscript is original, has not been published previously and is not under consideration elsewhere. All authors have approved the manuscript and agree with its submission. There are no competing interests and no specific funding. The use of a large language model is documented in Section 5, as required by Springer Nature's policy.

Yours sincerely,

Rahib Imamguluyev (corresponding author), on behalf of Nail Abbasov and Maleyka Abbasova
Department of Information Technologies, Baku Business University, 88A H. Zardabi Str., Baku AZ1122, Azerbaijan
rahib.aydinoglu@gmail.com · ORCID 0000-0002-3998-7901
