# V-Learning: theory reproduction, code

RL HS26, University of Zurich, Group 1, Project P08.
Paper: Jin, Liu, Wang, Yu, *V-Learning: A Simple, Efficient, Decentralized Algorithm for Multiagent RL*, [arXiv:2110.14555v1](https://arxiv.org/abs/2110.14555v1).

## Contents

### Numerical checks of the proof

| File | Checks | Paper | Report |
|---|---|---|---|
| `checks/verify_lemma10.py` | the three weight bounds of Lemma 10 and the identity of Lemma 11, exactly, for H ≤ 20, t ≤ 4000; tightness of the constants; the same bounds for the learning rate (λ+1)/(λ+t), λ ∈ {1, 2, 7, 25} | App. A.2, Lemmas 10-11 | Section 4.1.1, Appendix A |
| `checks/lemma10_figure.py` | learning-rate figure (`figures/learning_rate_figure.png`) | | Appendix A |
| `checks/check_lemma12_identity.py` | the identity behind Lemma 12 on 2000 random instances; it fails with shared randomness | App. B, Lemma 12 | Section 4.1.2, Appendix B |
| `cor19_check.ipynb` | six terms of Theorem 20 against the bound claimed in Corollary 19 (`figures/cor19_check.pdf`) | App. F, pp. 30-31 | Section 4.2, Appendix B |

### Simulations (report Section 4.3, Appendix G)

V-learning (Algorithm 1) with FTRL (Algorithm 5) on small Markov games; CCE gap of the output policy
(Algorithm 3), computed exactly.

| File | What it does |
|---|---|
| `vlearning/_core.c` | training loop in C (compiled automatically on first use with `gcc`) |
| `vlearning/train.py` | games (random, ring, combination lock) and the Python wrapper `train(game, K, c, lam)` |
| `vlearning/evaluate.py` | exact value of the output policy; upper bound on the gap (best response that sees the hidden index, the comparator of step (v) of Lemma 13); lower bound (best Markov deviation found); certificate D_1/K; optimism and pessimism events of Lemmas 13-14 |
| `tests/test_train.py` | the C core against a Python transcription of Algorithms 1 and 5 (original FTRL form), same random numbers |
| `tests/test_evaluate.py` | the evaluator against plain recursions and Monte Carlo simulation of Algorithm 3 |
| `experiments/run_all.py` | experiments E1-E5 -> `results/E*.npy` |
| `experiments/make_figures.py` | `results/E*.npy` -> `figures/sim_main.pdf`, `figures/sim_learning_rate.pdf`, `results/summary.txt` |
| `experiments/report_numbers.py` | remaining numbers of the report -> `results/report_numbers.txt`: gap of uniform play, first bonus and share of estimates at the cap, six terms of Theorem 20 against Corollary 19 at the simulated settings |

| Experiment | Content |
|---|---|
| E1 | gap vs. episodes (up to 10^6) |
| E2 | bonus constant c: gap, certificate, event violations |
| E3 | learning rate (lambda+1)/(lambda+t) |
| E4 | number of players vs. number of actions |
| E5 | combination-lock game |

Reproducibility: all seeds fixed. Same machine: identical results. Other compiler or CPU: gaps change by up
to 0.003, violation rates by up to 0.4 percentage points (checked on a second machine). `results/` and
`figures/` hold the run used in the report.

## Run

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# proof checks
python checks/verify_lemma10.py
python checks/lemma10_figure.py
python checks/check_lemma12_identity.py
jupyter nbconvert --to notebook --execute --inplace cor19_check.ipynb

# simulations: tests (~20 s), experiments (3-15 min on 2 cores), figures, remaining numbers
python -m tests.test_train
python -m tests.test_evaluate
python experiments/run_all.py            # or a subset: python experiments/run_all.py E2 E3
python experiments/make_figures.py
python experiments/report_numbers.py
```

## Requirements

- Python 3.11 or newer, a C compiler (`gcc`)
- `numpy`, `matplotlib`, `jupyter`
