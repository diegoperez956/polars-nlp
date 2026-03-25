#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: scripts/new-worktree.sh <name> [base-dir]" >&2
  exit 1
fi

name="$1"
root_dir=$(git rev-parse --show-toplevel)
repo_name=$(basename "$root_dir")
base_dir="${2:-../${repo_name}-worktrees}"
branch="codex/$name"
worktree_path="$base_dir/$name"

if ! git rev-parse --verify HEAD >/dev/null 2>&1; then
  echo "This repo has no commits yet." >&2
  echo "Make an initial commit before creating worktrees for subagents." >&2
  exit 1
fi

mkdir -p "$base_dir"
git worktree add -b "$branch" "$worktree_path"

echo "Created worktree:"
echo "  branch: $branch"
echo "  path:   $worktree_path"
