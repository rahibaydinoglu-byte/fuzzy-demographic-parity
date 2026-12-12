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
