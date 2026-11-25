#!/usr/bin/env bash
# Serial coverage of pws_phoenix at 055b38c: step 0b, run 1 of
# FIX_PLAN.md. It repeats the method of coverage_serial.txt (made at
# e33e217) and writes coverage_serial_055b38c.txt beside it.
#
#   run 1: NUMBA_DISABLE_JIT=1, every serial test except
#          tests/test_kernel_units.py
#   run 2: numba on, tests/test_kernel_units.py alone, appended
#
# Both in one process (-n 0). About 9 minutes. Run 1 is expected to
# end with exit code 1: tests/test_up_low_regression.py's
# test_kernels_jitted does not pass with numba off, by design.
#
#   conda run --no-capture-output -n pwpx_mpi2 bash \
#       review/001_2026-11-15_full_codebase/coverage_serial.sh
#
# Writes nothing in the repo but the report: the coverage data file
# is in a temporary directory, removed at the end.
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd -P)"
repo="$(cd "${here}/../.." && pwd -P)"
cd "${repo}"

out="${here}/coverage_serial_055b38c.txt"
if [ -e "${out}" ]; then
    echo "${out} exists: move it away first"
    exit 1
fi

# without the test data most tests error ("Forbidden skipped test")
# and the report describes almost nothing
data_root="${PWS_TEST_DATA:-${repo}/test_data}"
for domain in drb_2yr ucb_2yr fgr_ag_2yr starfit; do
    if [ ! -d "${data_root}/${domain}" ]; then
        echo "no test data: ${data_root}/${domain} (README, Running tests)"
        exit 1
    fi
done

workdir="$(mktemp -d)"
export COVERAGE_FILE="${workdir}/.coverage"
common=(--error-for-skips -n 0 -q --cov=pws_phoenix --cov-branch)

{
    echo "# Serial coverage for review 1, step 0b (pws_phoenix at" \
        "055b38c merged into review_001, env" \
        "${CONDA_DEFAULT_ENV:-?}, $(date '+%Y-%m-%d %H:%M'))"
    echo "# Run 1: NUMBA_DISABLE_JIT=1, all serial tests except" \
        "tests/test_kernel_units.py"
    echo "# Run 2: numba on, tests/test_kernel_units.py alone," \
        "appended to run 1"
    echo
    echo "==== run 1"
    start_s=${SECONDS}
    NUMBA_DISABLE_JIT=1 pytest tests/ "${common[@]}" \
        --ignore-glob='tests/*_mpi.py' \
        --ignore=tests/test_kernel_units.py \
        --durations=25 --cov-report=
    code=$?
    echo "==== run 1 exit code ${code} after $((SECONDS - start_s)) s"
    echo
    echo "==== run 2"
    start_s=${SECONDS}
    pytest tests/test_kernel_units.py "${common[@]}" \
        --cov-append --cov-report=term-missing
    code=$?
    echo "==== run 2 exit code ${code} after $((SECONDS - start_s)) s"
} 2>&1 | sed -e "s|${repo}|.|g" -e "s|${HOME}|~|g" \
    -e "s|^-- Docs: http.*|-- Docs: (pytest's link to its page on capturing warnings, removed for the check-security hook)|" \
    > "${out}"
# the sed: the check-security pre-commit hook refuses a file that
# holds a home-directory path (a traceback prints them) or a host
# name it does not know (pytest's link under its warnings summary)

rm -rf "${workdir}"
echo "wrote ${out}"
