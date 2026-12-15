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
