#!/bin/sh
# Memcheck's constant-time check of the provers: builds lnp/tests/ctgrind.rs with the given cargo
# arguments (default `--features ctgrind,serde`) and runs it under Valgrind. Any report fails
# (exit status 1).
#
#   tools/ctgrind.sh                                                    # with the SIMD kernels
#   tools/ctgrind.sh --no-default-features --features ctgrind,serde,zeroize   # portable code
set -eu
[ $# -gt 0 ] || set -- --features ctgrind,serde
# without colors, which would split the line that names the binary (CI sets CARGO_TERM_COLOR)
out=$(CARGO_TERM_COLOR=never cargo test --locked --release -p jali-lnp "$@" --test ctgrind --no-run 2>&1) ||
    { printf '%s\n' "$out" >&2; echo "tools/ctgrind.sh: the build failed" >&2; exit 2; }
bin=$(printf '%s\n' "$out" | sed -n 's/.*Executable tests\/ctgrind\.rs (\(.*\))/\1/p' | tail -1)
if [ -z "$bin" ]; then
    printf '%s\n' "$out" >&2
    echo "tools/ctgrind.sh: the test binary was not found in cargo's output" >&2
    exit 2
fi
exec valgrind --error-exitcode=1 --error-limit=no --track-origins=yes --num-callers=30 \
    "$bin" --nocapture --test-threads=1
