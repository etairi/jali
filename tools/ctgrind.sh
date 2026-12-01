#!/bin/sh
# Memcheck's constant-time check of the provers: builds tests/ctgrind.rs with the given cargo
# arguments (default `--features ctgrind,serde`) and runs it under Valgrind. Any report fails
# (exit status 1).
#
#   tools/ctgrind.sh                                                    # with the SIMD kernels
#   tools/ctgrind.sh --no-default-features --features ctgrind,serde,zeroize   # portable code
set -eu
[ $# -gt 0 ] || set -- --features ctgrind,serde
bin=$(cargo test --locked --release "$@" --test ctgrind --no-run 2>&1 |
    sed -n 's/.*Executable tests\/ctgrind\.rs (\(.*\))/\1/p' | tail -1)
if [ -z "$bin" ]; then
    echo "tools/ctgrind.sh: the test binary was not built" >&2
    exit 2
fi
exec valgrind --error-exitcode=1 --error-limit=no --track-origins=yes --num-callers=30 \
    "$bin" --nocapture --test-threads=1
