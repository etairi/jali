# jali-lnp

LNP22 (Lyubashevsky, Nguyen and Plançon, CRYPTO 2022, ePrint 2022/284) in Rust: ABDLOP
commitments with compressed opening proofs, proofs of quadratic relations with automorphisms,
evaluation proofs, and the combined protocol with binary, exact Euclidean-norm and approximate
range proofs. A statement compiler turns relations over other polynomial rings and moduli into
those proofs, and an optional straight-line extractable mode adds Katsumata's transform.
Zero knowledge. With the feature `constant-time` the provers run in constant time on secrets, as
far as checked.

Part of [Jali](https://github.com/etairi/jali), whose crate [`jali`](https://crates.io/crates/jali)
gathers the proof systems. Jali's README is the guide to this crate, and the
[protocol notes](https://github.com/etairi/jali/blob/main/docs/protocol.md) and
[security notes](https://github.com/etairi/jali/blob/main/docs/security.md) describe the protocol
and its guarantees.

Licensed under the [MIT License](LICENSE).
