#!/usr/bin/env bash
set -euo pipefail

tag=${1:?supply a version tag}
assets=${2:?supply the package directory}
repo=${GITHUB_REPOSITORY:?set GITHUB_REPOSITORY}
[[ "$tag" =~ ^v[0-9][0-9A-Za-z._+-]*$ ]] || { echo "Invalid version tag" >&2; exit 1; }
assets=$(cd "$assets" && pwd)
name="transaction-evidence-benchmark-$tag"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
(cd "$assets" && sha256sum --check --strict "$name.sha256")

# A failed API call must not be mistaken for an absent release.
draft=$(gh api --paginate "repos/$repo/releases?per_page=100" \
  --jq ".[] | select(.tag_name == \"$tag\") | .draft")
if [[ -z "$draft" ]]; then
  gh release create "$tag" --repo "$repo" --verify-tag --draft --title "$tag" \
    --notes "CPU benchmark source, frozen evidence and the integrated analysis. The companion SHA-256 file verifies the ZIP."
  draft=true
fi
available=$(gh release view "$tag" --repo "$repo" --json assets --jq '.assets[].name')
for file in "$name.zip" "$name.sha256"; do
  if grep -Fxq -- "$file" <<< "$available"; then
    gh release download "$tag" --repo "$repo" --pattern "$file" --dir "$scratch"
    cmp "$assets/$file" "$scratch/$file"
  else
    [[ "$draft" == true ]] || { echo "Published release is missing $file" >&2; exit 1; }
    gh release upload "$tag" "$assets/$file" --repo "$repo"
  fi
done
if [[ "$draft" == true ]]; then
  gh release edit "$tag" --repo "$repo" --draft=false
fi
