# STK 880 — Statistics Code Repo

This repository collects the statistics code we build together in STK 880,
starting with a small linear regression implementation.

## Before class

Please complete the setup steps in `CONTRIBUTING.md` beforehand — installing
Git, creating a GitHub account, and confirming you have access to this repo.

## Available algorithms

| Algorithm         | Class              | Module                                        |
|-------------------|--------------------|-----------------------------------------------|
| Linear regression | `LinearRegression` | `stats/regression/linear_regression.py`       |
| Poisson Regression | `PoissonRegression` | `stats/regression/poisson_regression.py`    |


More algorithms will be added here as the class progresses.


## Repo structure

```
.
├── stats/
│   └── regression/
│       └── linear_regression.py     # LinearRegression class (OLS)
├── .github/
│   ├── workflows/
│   │   ├── ci.yml                   # lints markdown files on every PR
│   │   └── black.yml                # checks Python formatting with Black
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── ISSUE_TEMPLATE/
├── .gitignore
├── .pre-commit-config.yaml
├── CONTRIBUTING.md
└── LICENSE
```

## Why these files exist

Part of the point of this repo is that it *is* the example. A few things
worth noticing as we go:

- `.github/workflows/ci.yml` runs automatically on every pull request —
  this is GitHub Actions in practice, not just theory
- `.github/workflows/black.yml` enforces consistent Python formatting on
  every pull request using [Black](https://black.readthedocs.io/)
- `.pre-commit-config.yaml` catches simple mistakes (trailing whitespace,
  broken YAML) before they're even committed
- The PR template and issue template standardise how people describe their
  changes — useful even in a two-person project
