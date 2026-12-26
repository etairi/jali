#!/bin/bash
# tools/asmcheck.sh [--in-place]: side-channel-toolkit's static check of compiled code (ct-asmcheck)
# on probes of jali-core's constant-time primitives and kernels (tools/asmcheck), for this host: an
# Apple build on Apple silicon, or an x86-64 Linux build, whose AVX-512 kernels the checker reads
# whatever the processor. The probes of the AVX-512 kernels sit inside jali-core: the script copies
# tools/asmcheck/simd_probes.rs into core/src/simd/, behind cfg(side_channel_toolkit_asmcheck), in a
# copy of the tree, so that they never enter a commit. With --in-place it works on the checkout
# itself, which only CI's throwaway checkout should do. Every probe of the host's list must have no
# finding, and the planted leak (jali_leaky_*) one. Needs ct-asmcheck on PATH:
#
#     cargo install --locked side-channel-toolkit --version =0.2.7 --features asmcheck --bin ct-asmcheck
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)

# The probes without finding on each host, one name each (the checker takes them as prefixes).
# Not listed on x86-64: the Montgomery transforms and the moments of the rejection tests, which
# reach the AVX-512 kernels through a dispatcher whose cached check of the processor the checker
# follows into std's once machinery, or which spill their loop's index and pointers (moments).
words=(jali_probe_select_u64 jali_probe_select_u128 jali_probe_csub_u64 jali_probe_csub_u128
    jali_probe_sub_mod_u64 jali_probe_sub_mod_u128 jali_probe_neg_u64 jali_probe_neg_u128
    jali_probe_magnitude_u64 jali_probe_magnitude_u128 jali_probe_digits_above jali_probe_max_of
    jali_probe_gt_lt_u256 jali_probe_word_arithmetic jali_probe_lanes_mac)
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64)
        clean=("${words[@]}" jali_probe_moments jali_probe_ntt_forward_mont
            jali_probe_ntt_inverse_mont jali_probe_ntt_mont_mul)
        ;;
    Linux-x86_64)
        clean=("${words[@]}" jali_probe_ntt_mont_mul jali_kernel_ifma_inverse jali_kernel_ifma_mac
            jali_kernel_ifma_centred_large_64 jali_kernel_ifma_centred_large_61
            jali_kernel_ifma_small_crt3 jali_kernel_small_crt3 jali_kernel_lazy_mac
            jali_kernel_centred_word jali_kernel_centred_wide)
        ;;
    *)
        echo "asmcheck.sh: no list of probes for $(uname -s)-$(uname -m)"
        exit 0
        ;;
esac

if [ "${1:-}" = --in-place ]; then
    tree=$repo
else
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    tree=$tmp/jali
    rsync -a --exclude /target --exclude /.git --exclude /handoff --exclude /tools/asmcheck/target \
        "$repo/" "$tree/"
fi
cp "$tree/tools/asmcheck/simd_probes.rs" "$tree/core/src/simd/asmcheck_probes.rs"
printf '\n#[cfg(side_channel_toolkit_asmcheck)]\nmod asmcheck_probes;\n' >>"$tree/core/src/simd/mod.rs"
# The workspace's versions of every dependency.
cp "$tree/Cargo.lock" "$tree/tools/asmcheck/Cargo.lock"
# A target directory of its own: the cfg changes every crate's build.
target=$tree/tools/asmcheck/target
(cd "$tree/tools/asmcheck" &&
    RUSTFLAGS="--cfg side_channel_toolkit_asmcheck --check-cfg cfg(side_channel_toolkit_asmcheck)" \
        CARGO_TARGET_DIR="$target" \
        cargo build --release --quiet)
lib=$target/release/libjali_asmcheck.dylib
[ -f "$lib" ] || lib=$target/release/libjali_asmcheck.so
args=()
for p in "${clean[@]}"; do
    args+=(--clean "$p")
done
ct-asmcheck "$lib" "${args[@]}" --leaky jali_leaky_
