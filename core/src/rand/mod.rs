//! Deterministic PRGs and local-state samplers.
mod bernoulli;
mod cdf;
#[doc(hidden)]
pub mod challenge;
mod gauss;
mod key;
mod prg;
pub mod reject;
mod uniform;
pub use challenge::{
    CHALLENGE_BYTES, MAX_CHALLENGE_DRAWS, challenge, challenge_from_bytes, eta_norm_power,
    within_eta,
};
pub use gauss::gaussian;

/// Largest Gaussian exponent $`t`$, for widths $`1.55\cdot2^t`$: the sampler, its variance, the
/// Gaussian code and the parameter check share this limit.
pub const MAX_LOG_SIGMA: u32 = 100;
#[doc(hidden)]
pub use key::{derive_key, take_seed};
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[doc(hidden)]
pub use prg::ReadAhead;
#[cfg(any(test, feature = "test-helpers"))]
#[doc(hidden)]
pub use prg::stream_log;
pub use prg::{AesPrg, ByteStream, ShakePrg, domain};
#[doc(hidden)]
pub use prg::{PublicAes, PublicStream, secret};
pub use uniform::{autostable, binomial, bounded, uniform, uniform_u256};
#[doc(hidden)]
pub use uniform::{bits, public_poly, uniform_poly};
