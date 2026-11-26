#!/usr/bin/env bash
# Coverage of run 1 ALONE, for finding 15.3 of review 1 (step 0b of
# FIX_PLAN.md). coverage_serial_055b38c.txt is the sum of run 1 (the
# serial tests, NUMBA_DISABLE_JIT=1) and run 2 (tests/test_kernel_units.py),
# so it cannot say which lines only the units tests reach. This
# repeats run 1 of coverage_serial.sh and prints its table; a line
# missed here and not in the summed report is run by the units tests
# only.
#
# About 12 minutes. Exit code 1 is expected (test_kernels_jitted does
# not pass with numba off, by design).
#
#   conda run --no-capture-output -n pwpx_mpi2 bash \
#       review/001_2026-11-15_full_codebase/coverage_run1.sh
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "${here}/../.." && pwd -P)"
cd "${repo}"

out="${here}/coverage_run1_055b38c.txt"
if [ -e "${out}" ]; then
    echo "${out} exists: move it away first"
    exit 1
fi

data_root="${PWS_TEST_DATA:-${repo}/test_data}"
for domain in drb_2yr ucb_2yr fgr_ag_2yr starfit; do
    if [ ! -d "${data_root}/${domain}" ]; then
        echo "no test data: ${data_root}/${domain} (README, Running tests)"
        exit 1
    fi
done

workdir="$(mktemp -d)"
export COVERAGE_FILE="${workdir}/.coverage"

{
    echo "# Serial coverage of run 1 alone, for finding 15.3 (pws_phoenix" \
        "at 055b38c merged into review_001, env" \
        "${CONDA_DEFAULT_ENV:-?}, $(date '+%Y-%m-%d %H:%M'))"
    echo "# NUMBA_DISABLE_JIT=1, all serial tests except" \
        "tests/test_kernel_units.py"
    echo
    start_s=${SECONDS}
    NUMBA_DISABLE_JIT=1 pytest tests/ --error-for-skips -n 0 -q \
        --cov=pws_phoenix --cov-branch \
        --ignore-glob='tests/*_mpi.py' \
        --ignore=tests/test_kernel_units.py \
        --cov-report=term-missing
    code=$?
    echo "==== exit code ${code} after $((SECONDS - start_s)) s"
} 2>&1 | sed -e "s|${repo}|.|g" -e "s|${HOME}|~|g" \
    -e "s|^-- Docs: http.*|-- Docs: (pytest's link to its page on capturing warnings, removed for the check-security hook)|" \
    > "${out}"

rm -rf "${workdir}"
echo "wrote ${out}"
