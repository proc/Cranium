#!/usr/bin/env bash
# Bump Cranium's version everywhere it's recorded.
#
#   scripts/bump-version.sh patch|minor|major|<x.y.z> [--tag]
#
# Updates Cargo.toml, app/src-tauri/Cargo.toml, app/package.json,
# app/src-tauri/tauri.conf.json and both lockfiles. With --tag it also
# commits the change and creates the `v<x.y.z>` tag; push it with
#   git push --follow-tags
# to start the release workflow.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
[[ $# -ge 1 ]] || usage
bump="$1"
tag=false
[[ "${2:-}" == "--tag" ]] && tag=true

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
[[ "$next" != "$current" ]] || { echo "already at $current" >&2; exit 1; }

if $tag; then
  [[ -z "$(git status --porcelain)" ]] || { echo "commit or stash your changes before using --tag" >&2; exit 1; }
  git rev-parse -q --verify "refs/tags/v$next" >/dev/null && { echo "tag v$next already exists" >&2; exit 1; }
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
