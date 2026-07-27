# Exercise: Build the Class Car

We're designing a car together, one component at a time. Each person (or
pair) owns one file. You'll practice the full Git/GitHub workflow: branch,
edit, commit, push, pull request, review, merge.

## Steps

1. **Pull the latest `main`**

   ```bash
   git checkout main
   git pull
   ```

2. **Claim a part** — open [`spec.md`](spec.md), add your name next to an
   unclaimed component, commit and push that change directly to `main` (or
   via a quick PR, instructor's call on the day).

3. **Create your branch**

   ```bash
   git checkout -b car-<yourpart>-<yourname>
   ```

4. **Copy the template** to start your component's file:

   ```bash
   cp car/TEMPLATE.md car/<yourpart>.md
   ```

   Fill it in — be as serious or as ridiculous as you like.

5. **Commit and push**

   ```bash
   git add car/<yourpart>.md
   git commit -m "Add <yourpart> spec"
   git push origin car-<yourpart>-<yourname>
   ```

6. **Open a pull request** on GitHub, comparing your branch to `main`.

7. **Review a classmate's PR** — leave a comment, then approve it.

8. **Merge.** Notice: since everyone owns a different file, this should
   merge cleanly.

9. **If you also edited `spec.md`** to check off your part, you may hit a
   conflict here with someone else who did the same — resolve it the way
   we practiced.

## Components up for grabs

See [`spec.md`](spec.md) for the current list and to claim yours.
