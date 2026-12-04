#!/usr/bin/env bash
set -euo pipefail

tag=${1:?supply a version tag}
output_dir=${2:?supply an output directory}
[[ "$tag" =~ ^v[0-9][0-9A-Za-z._+-]*$ ]] || { echo "Invalid version tag" >&2; exit 1; }

mkdir -p "$output_dir"
output_dir=$(cd "$output_dir" && pwd)
name="transaction-evidence-benchmark-$tag"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
commit=$(git rev-parse --verify "refs/tags/$tag^{commit}")
# Git writes local DOS timestamps into ZIP headers.
TZ=UTC git archive --format=zip --prefix="$name/" --output="$scratch/$name.zip" "$commit"
unzip -q "$scratch/$name.zip" -d "$scratch/extracted"
(
  cd "$scratch/extracted/$name"
  sha256sum --check --strict --quiet SHA256SUMS
  test -s docs/Benchmark_Integrated_Analysis_KO.pdf
  test -s docs/Benchmark_Integrated_Analysis_KO.md
)
(cd "$scratch" && sha256sum "$name.zip" > "$name.sha256")
cp "$scratch/$name.zip" "$scratch/$name.sha256" "$output_dir/"
printf 'Packaged commit %s\n' "$commit"
cat "$output_dir/$name.sha256"
