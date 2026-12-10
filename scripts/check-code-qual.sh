#!/usr/bin/env bash

# Get abs path of this script's current location, irrespective of where it is invoked
# (works for symlinks too on Linux but not macOS)
SCRIPT_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")"
APP_ROOT="$(cd -- "$(dirname -- "$SCRIPT_PATH")/.." && pwd -P)"

CHECK_COUNT=0
FAILED_CHECKS=()
FAILED_LOGS=()
FAILED_SUGGESTIONS=()
TMP_LOG_DIR="$(mktemp -d)"
trap 'rm -r -- "$TMP_LOG_DIR"' EXIT

cd "${APP_ROOT}"

run_check() {
    local name="$1"
    local suggestion="$2"
    local log_file
    local status

    shift 2
    log_file="${TMP_LOG_DIR}/check-${CHECK_COUNT}.log"
    CHECK_COUNT=$((CHECK_COUNT + 1))

    printf "\n==> Running %s\n" "$name"
    "$@" 2>&1 | tee "$log_file"
    status=${PIPESTATUS[0]}

    if [ "$status" -ne 0 ]; then
        FAILED_CHECKS+=("${name} (exit code ${status})")
        FAILED_LOGS+=("${log_file}")
        FAILED_SUGGESTIONS+=("${suggestion}")
    fi
}

# PyTest: unit tests
run_check "PyTest" "" uv run pytest

# Ruff: fast lint checks for common errors and style issues
run_check "Ruff" "" uv run ruff check .

# Pylint: broader code quality analysis and additional design checks
run_check "Pylint" "" uv run pylint src tests

# Ruff format: verify formatting without modifying files
run_check "Ruff format" "Run 'uv run ruff format .' to apply formatting fixes." \
    uv run ruff format --check .

# Pyright: static type checking for the source and tests
run_check "Pyright" "" uv run pyright

if [ "${#FAILED_CHECKS[@]}" -ne 0 ]; then
    printf "\n*** Checks failed (%s):\n" "${#FAILED_CHECKS[@]}"
    for index in "${!FAILED_CHECKS[@]}"; do
        printf "\n--- %s ---\n" "${FAILED_CHECKS[$index]}"
        cat "${FAILED_LOGS[$index]}"
        if [ -n "${FAILED_SUGGESTIONS[$index]}" ]; then
            printf "\n%s\n" "${FAILED_SUGGESTIONS[$index]}"
        fi
    done
    exit 1
else
    printf "\nAll checks passed cleanly.\n"
fi
