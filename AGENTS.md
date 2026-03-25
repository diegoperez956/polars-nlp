# Repository Instructions

This repository is meant to look and behave like a normal software engineering project.

## Do Not Commit Local AI / Assistant Artifacts

Keep local agent tooling, handoff notes, and assistant-generated workspace metadata out of version control.

Examples:

- `.claude/`
- `.codex/`
- `.cursor/`
- `WORKLOG.md`
- `handoff.md`
- other local assistant scratch files

If a future tool or agent creates local metadata, add it to `.gitignore` instead of committing it.

## What Belongs In The Repo

Good repository content:

- product code
- tests
- real contributor docs
- architecture notes
- roadmap / engineering planning documents
- reproducible helper scripts

## Parallel Work

When parallelizing work, prefer git worktrees over mixing unrelated changes in one branch.

Use:

```bash
bash scripts/new-worktree.sh <name>
```

That creates a focused `codex/<name>` branch in a separate worktree.
