# jali-labrador

LaBRADOR (Beullens and Seiler, "LaBRADOR: Compact Proofs for R1CS from Module-SIS", CRYPTO 2023,
ePrint 2022/1341) in Rust: a succinct proof system for BS23's principal relation, dot-product
constraints over short witness vectors in a ring, with the norm bound proven by projections.
Not zero knowledge. The feature `constant-time` of Jali does not cover it, and its prover runs in
variable time.

Part of [Jali](https://github.com/etairi/jali), whose crate [`jali`](https://crates.io/crates/jali)
gathers the proof systems. The [LaBRADOR notes](https://github.com/etairi/jali/blob/main/docs/labrador.md)
describe the protocol as implemented, its parameters, its security notes and its measurements.

```sh
cargo run --release --example labrador
```

Licensed under the [MIT License](LICENSE).
