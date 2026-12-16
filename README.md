# V-Learning: theory reproduction, code

RL HS26, University of Zurich, Group 1, Project P08.
Paper: Jin, Liu, Wang, Yu, *V-Learning: A Simple, Efficient, Decentralized Algorithm for Multiagent RL*, [arXiv:2110.14555v1](https://arxiv.org/abs/2110.14555v1).

## Contents

| File | Checks | Paper | Report |
|---|---|---|---|
| `cor19_check.ipynb` | six terms of Theorem 20 against the bound claimed in Corollary 19 | App. F, pp. 30-31 | Section 4.2, Appendix B |
| `figures/cor19_check.pdf` | figure written by the notebook | | Appendix B |

## Run

```sh
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace cor19_check.ipynb
```

## Requirements

- Python 3.11 or newer
- `numpy`, `matplotlib`, `jupyter`
