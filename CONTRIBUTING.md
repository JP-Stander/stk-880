# Contributing / Setup

Please complete this before class.

## 1. Create a GitHub account

If you don't already have one: https://github.com/join

## 2. Install Git

- **Mac**: open Terminal, run `git --version` — it will prompt an install if needed
- **Windows**: https://git-scm.com/download/win
- **Linux**: `sudo apt install git` (or your distro's package manager)

Confirm it worked:

```bash
git --version
```

## 3. Set your identity

```bash
git config --global user.name "Your Name"
git config --global user.email "your_email@example.com"
```

## 4. Send your GitHub username to the instructor

So you can be added as a collaborator on this repo.

## 5. Clone the repo

```bash
git clone https://github.com/[ORG-OR-USER]/[REPO-NAME].git
cd [REPO-NAME]
```

## (Optional) Install pre-commit

If you'd like your commits checked automatically for common issues:

```bash
pip install pre-commit --break-system-packages
pre-commit install
```
