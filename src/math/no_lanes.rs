//! `Lanes` in builds without kernels for 32-bit lanes: a type without values, so that the rings
//! need no condition on the target.
use super::mod128::Mod128;

#[derive(Debug)]
pub(crate) enum Lanes {}

impl Lanes {
    pub(crate) const LIMIT: u32 = 0;
    pub(crate) const REDUCED: u32 = 0;

    pub(crate) fn primes() -> Vec<u64> {
        Vec::new()
    }
    pub(crate) fn new(_: u64, _: usize, _: usize) -> Option<Self> {
        None
    }
    pub(crate) fn double(_: &Mod128, _: usize, _: usize) -> Option<Self> {
        None
    }
    pub(crate) fn hat_len(&self) -> usize {
        match *self {}
    }
    pub(crate) fn forward(&self, _: &[u64], _: &mut [u64]) {
        match *self {}
    }
    pub(crate) fn forward_double(&self, _: &[u128], _: &mut [u64]) {
        match *self {}
    }
    pub(crate) fn mac(&self, _: &mut [u64], _: &[u64], _: &[u64]) {
        match *self {}
    }
    pub(crate) fn reduce(&self, _: &mut [u64]) {
        match *self {}
    }
    pub(crate) fn finish(&self, _: &mut [u64], _: &mut [u64]) {
        match *self {}
    }
    pub(crate) fn finish_double(&self, _: &mut [u64], _: &mut [u128]) {
        match *self {}
    }
}
