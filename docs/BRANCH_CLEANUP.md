# Branch cleanup

Checked on 2026-12-22 against `main` at `b704015`.

## Safe to delete

Every commit on these branches is already in `main`.

| Branch | Tip when checked |
|---|---|
| `claude/lucid-brown-mlg6u3` | `6c4ed72` |
| `codex/optimization-review-fixes` | `e46c13b` |
| `docs/optimization-effectiveness-review` | `3df3ff5` |

`claude/brave-dirac-lit2wn` was also fully merged at `b704015`. This note was then committed
on it, so delete it once this note is in `main`.

## Check again before deleting

A branch may have gained commits since this check. List what is merged now:

```sh
git fetch --prune origin
git branch -r --merged origin/main
```

Then delete the ones listed there:

```sh
git push origin --delete <branch> [<branch> ...]
```

Remove this file when the cleanup is done.
