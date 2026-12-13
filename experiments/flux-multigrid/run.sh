#!/usr/bin/env bash
# Exports the flux cleanup's systems with export.diff's study and runs
# amg_study.py on them; see README.md. From the repository root:
#
#   PYTHON=<a python with numpy, scipy and pyamg> bash experiments/flux-multigrid/run.sh <output directory> [only=<setup>]...
#
# Every setup on every system takes about an hour; `only=` arguments pass to
# amg_study.py and keep the setups whose names contain them.
# The patch is applied for the build and taken out again on exit.
set -u
here=experiments/flux-multigrid
out=${1:?an output directory}
shift
python=${PYTHON:-python3}
files="crates/funfern-core/src/canonical_stationary.rs crates/funfern-core/src/multigrid.rs"
git diff --quiet -- $files || { echo "$files have local changes" >&2; exit 1; }
git apply $here/export.diff || exit 1
trap 'git checkout -- $files' EXIT
bin=$(cargo test -p funfern-core --release --lib --no-run 2>&1 |
  grep -oE 'target/release/deps/funfern_core-[0-9a-f]+' | head -1)
[ -n "$bin" ] || { echo "the core's tests did not build" >&2; exit 1; }
mkdir -p "$out"
folders=()
for system in "0.05 0.08 22k iso" "0.05 0.08 22k 2.4" "0.05 0.08 22k 64" "0.05 0.08 22k 1e4" \
  "0.025 0.04 86k 64" "0.025 0.04 86k 1e4"; do
  read -r fine coarse tag ratio <<<"$system"
  ratio_env=()
  [ "$ratio" != iso ] && ratio_env=(STUDY_RATIO=$ratio)
  env ${ratio_env[@]+"${ratio_env[@]}"} STUDY_FINE=$fine STUDY_COARSE=$coarse \
    STUDY_EXPORT="$out/$tag-$ratio" "$bin" study_stationary_solve --ignored --nocapture \
    --test-threads 1 >"$out/$tag-$ratio.log" 2>&1 || { echo "the export of $tag-$ratio failed" >&2; exit 1; }
  grep 'STUDY round 1' "$out/$tag-$ratio.log"
  folders+=("$out/$tag-$ratio")
done
"$python" -W ignore $here/amg_study.py "${folders[@]}" "$@"
