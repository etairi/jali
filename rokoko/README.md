# jali-rokoko

RoKoko (Klooß, Lai, Nguyen, Osadnik and Tucci, ePrint 2026/575) in Rust: lattice-based succinct
proofs of customizable constraint systems (Setty, Thaler and Wahby, ePrint 2023/552), which
capture R1CS, AIR and Plonkish constraints and so any NP relation once arithmetized over
Z<sub>q</sub>, q = 2<sup>50</sup> - 2687. The proofs commit to the witness with RoKoko's
polynomial commitment over Z<sub>q</sub>[X]/(X<sup>128</sup> + 1), which is a part of them and
not an interface of its own. Not zero knowledge. The code runs in variable time.

Part of [Jali](https://github.com/etairi/jali), whose crate [`jali`](https://crates.io/crates/jali)
gathers the proof systems. The [RoKoko notes](https://github.com/etairi/jali/blob/main/docs/rokoko.md)
describe the protocols, their encodings, their soundness and their measurements.

Licensed under the [MIT License](LICENSE).
