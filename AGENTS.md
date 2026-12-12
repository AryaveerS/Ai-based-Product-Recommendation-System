# Working rules

Stack: Python, HuggingFace transformer embeddings, PyTorch.

## Git workflow
- One logical change per branch, one branch per pull request. Never commit or push straight to `main`.
- Never rewrite history or force-push `main`.
- Merge with `gh pr merge <n> --merge --delete-branch`. Never squash or rebase.
- PR titles use conventional form: `feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`.
- Every PR is real work: a feature, a fix, tests, useful docs, or a refactor that improves the code.

## Commits
Every commit message ends with a blank line, then this line as the last paragraph, with nothing after it:

```
Co-Authored-By: Claude <noreply@anthropic.com>
```

## Tracking
Keep `PAIR_TRACKER.md` up to date after each merged PR.
