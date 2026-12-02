#!/usr/bin/env bash
# Bump Cranium's version everywhere it's recorded.
#
#   scripts/bump-version.sh patch|minor|major|<x.y.z> [--no-tag]
#
# Updates Cargo.toml, app/src-tauri/Cargo.toml, app/package.json,
# app/src-tauri/tauri.conf.json and both lockfiles, commits the change and
# creates the `v<x.y.z>` tag (--no-tag: only edit the files). Giving the
# current version just tags it, if it isn't tagged yet. Then run
#   git push --follow-tags
# to start the release workflow.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

usage() { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[[ $# -ge 1 ]] || usage
bump="$1"
tag=true
case "${2:-}" in
  "") ;;
  --no-tag) tag=false ;;
  --tag) ;; # the default; accepted for old habits
  *) usage ;;
esac

current="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
IFS=. read -r major minor patch <<<"${current%%-*}"
case "$bump" in
  patch) next="$major.$minor.$((patch + 1))" ;;
  minor) next="$major.$((minor + 1)).0" ;;
  major) next="$((major + 1)).0.0" ;;
  [0-9]*.[0-9]*.[0-9]*) next="${bump#v}" ;;
  *) usage ;;
esac
[[ "$next" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]] || { echo "not a version: $next" >&2; exit 1; }

if $tag; then
  # Untracked files (e.g. .DS_Store) don't matter; uncommitted edits would end up in the release commit.
  [[ -z "$(git status --porcelain --untracked-files=no)" ]] || {
    echo "commit or stash your changes first (or use --no-tag)" >&2
    exit 1
  }
  git rev-parse -q --verify "refs/tags/v$next" >/dev/null && { echo "tag v$next already exists" >&2; exit 1; }
fi

if [[ "$next" == "$current" ]]; then
  $tag || { echo "already at $current" >&2; exit 1; }
  # Already bumped (e.g. with --no-tag) but never tagged: tag it now.
  git tag -a "v$next" -m "Cranium v$next"
  echo "Tagged v$next. Push with: git push --follow-tags"
  exit 0
fi

echo "Cranium $current → $next"

# The first `version = ` line is the [package] version in both manifests.
for f in Cargo.toml app/src-tauri/Cargo.toml; do
  sed -i.bak "1,/^version = \".*\"/s/^version = \".*\"/version = \"$next\"/" "$f" && rm "$f.bak"
done

# Top-level "version" only (two-space indent), keeping the file's formatting.
f=app/src-tauri/tauri.conf.json
sed -i.bak "s/^  \"version\": \".*\",/  \"version\": \"$next\",/" "$f" && rm "$f.bak"
grep -q "^  \"version\": \"$next\"," "$f" || { echo "couldn't update $f" >&2; exit 1; }

(cd app && npm version "$next" --no-git-tag-version --allow-same-version >/dev/null)

# Refresh Cargo.lock's entries for the workspace crates only.
cargo update --workspace --offline >/dev/null 2>&1 || cargo update --workspace >/dev/null

files=(Cargo.toml Cargo.lock app/src-tauri/Cargo.toml app/src-tauri/tauri.conf.json app/package.json app/package-lock.json)
git --no-pager diff --stat -- "${files[@]}"

if $tag; then
  git add -- "${files[@]}"
  git commit -q -m "Release v$next"
  git tag -a "v$next" -m "Cranium v$next"
  echo "Committed and tagged v$next. Push with: git push --follow-tags"
fi
