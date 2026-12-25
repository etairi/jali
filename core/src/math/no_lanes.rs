//! `Lanes` in builds without kernels for 32-bit lanes: a type without values, so that the rings
//! need no condition on the target.
use super::mod128::Mod128;

#[derive(Debug)]
#[doc(hidden)]
pub enum Lanes {}

impl Lanes {
    #[doc(hidden)]
    pub const LIMIT: u32 = 0;
    #[doc(hidden)]
    pub const REDUCED: u32 = 0;

    #[doc(hidden)]
    pub fn primes() -> Vec<u64> {
        Vec::new()
    }
    #[doc(hidden)]
    pub fn new(_: u64, _: usize, _: usize) -> Option<Self> {
        None
    }
    #[doc(hidden)]
    pub fn double(_: &Mod128, _: usize, _: usize) -> Option<Self> {
        None
    }
    #[doc(hidden)]
    pub fn hat_len(&self) -> usize {
        match *self {}
    }
    #[doc(hidden)]
    pub fn forward(&self, _: &[u64], _: &mut [u64]) {
        match *self {}
    }
    #[doc(hidden)]
    pub fn forward_double(&self, _: &[u128], _: &mut [u64]) {
        match *self {}
    }
    #[doc(hidden)]
    pub fn mac(&self, _: &mut [u64], _: &[u64], _: &[u64]) {
        match *self {}
    }
    #[doc(hidden)]
    pub fn reduce(&self, _: &mut [u64]) {
        match *self {}
    }
    #[doc(hidden)]
    pub fn finish(&self, _: &mut [u64], _: &mut [u64]) {
        match *self {}
    }
    #[doc(hidden)]
    pub fn finish_double(&self, _: &mut [u64], _: &mut [u128]) {
        match *self {}
    }
}
