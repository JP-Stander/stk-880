# Git & GitHub — Class Workshop Repo

This repository is used in our Git and GitHub session. It contains the
hands-on exercise we'll work through together: **designing a car as a
group, using Git branches, commits, and pull requests.**

## Before class

Please complete the setup steps in `CONTRIBUTING.md` beforehand — installing
Git, creating a GitHub account, and confirming you have access to this repo.

## What we'll do

1. Clone this repository
2. Claim a car component in [`car/spec.md`](car/spec.md)
3. Create a branch, write a spec for your component, and open a pull request
4. Review a classmate's pull request
5. Merge — and resolve a conflict if one comes up

See [`car/README.md`](car/README.md) for the full step-by-step instructions.

## Repo structure

```plaintext
.
├── car/                        # the group exercise lives here
│   ├── README.md                # exercise instructions
│   ├── spec.md                  # shared checklist — claim your part here
│   └── TEMPLATE.md              # copy this to start your component's file
├── .github/
│   ├── workflows/ci.yml         # lints markdown files on every PR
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
- `.pre-commit-config.yaml` catches simple mistakes (trailing whitespace,
  broken YAML) before they're even committed
- The PR template and issue template standardise how people describe their
  changes — useful even in a two-person project
