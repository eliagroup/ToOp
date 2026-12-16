#!/usr/bin/env bash
# Copyright 2026 50Hertz Transmission GmbH and Elia Transmission Belgium SA/NV
#
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file,
# you can obtain one at https://mozilla.org/MPL/2.0/.
# Mozilla Public License, version 2.0

# Run the package tests with coverage and check the two coverage gates of CI:
#
#   1. each package, measured by its own tests, and the whole code base are covered at least 90% (fail_under in
#      .coveragerc),
#   2. the lines changed against origin/main (or COMPARE_BRANCH) are covered at least 99% ([tool.diff_cover] in pyproject.toml).
#
# Usage: scripts/check_coverage.sh [package ...]
#   scripts/check_coverage.sh                 all packages, as CI does
#   scripts/check_coverage.sh interfaces_pkg  one package; both gates then only see that package
#
# Run `git fetch origin main` first, so the changed lines are counted against the current main. Set COMPARE_BRANCH to
# compare with another branch, e.g. `COMPARE_BRANCH=upstream/main` in a fork. Notebooks are not measured.

set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

if [ "$#" -gt 0 ]; then
  packages=("$@")
else
  packages=()
  for package_dir in packages/*_pkg; do
    packages+=("$(basename "$package_dir")")
  done
fi

rm -f .coverage .coverage.* coverage.xml

status=0
data_files=()

# Like CI, each package is measured by its own tests only: code that another package's tests run does not count.
for package in "${packages[@]}"; do
  data_file=".coverage.${package}"
  data_files+=("${data_file}")
  COVERAGE_FILE="${data_file}" uv run pytest -n auto --dist loadgroup "packages/${package}/tests" \
    --cov="packages/${package}/src" \
    --cov-config=.coveragerc \
    --cov-report= \
    --cov-fail-under=0
done

echo
echo "== Coverage of each package (gate: fail_under in .coveragerc) =="
for data_file in "${data_files[@]}"; do
  printf '%s: ' "${data_file#.coverage.}"
  COVERAGE_FILE="${data_file}" uv run coverage report --format=total || status=1
done

uv run coverage combine --keep -q "${data_files[@]}"

echo
echo "== Coverage of the code base (gate: fail_under in .coveragerc) =="
uv run coverage report --skip-covered || status=1
uv run coverage xml -o coverage.xml --fail-under=0 -q

echo
echo "== Coverage of the changed lines (gate: [tool.diff_cover] in pyproject.toml) =="
compare_args=()
if [ -n "${COMPARE_BRANCH:-}" ]; then
  compare_args=(--compare-branch "${COMPARE_BRANCH}")
fi
uv run diff-cover coverage.xml --config-file pyproject.toml ${compare_args[@]+"${compare_args[@]}"} || status=1

exit "$status"
