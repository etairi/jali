# jali-core

The shared base of the Jali proof systems: the arithmetic of the rings and their moduli, the
samplers and public streams, the transcript (the duplex sponge of draft-irtf-cfrg-fiat-shamir-04
over SHAKE128), the bit codecs, and the kernels behind the feature `simd`. The proof systems are
the crates `jali-lnp`, `jali-labrador` and `jali-rokoko`, and the crate
[`jali`](https://crates.io/crates/jali) gathers them.

The items hidden from the documentation serve those crates: they are not part of this crate's
API and may change in any release.

Licensed under the [MIT License](LICENSE).
