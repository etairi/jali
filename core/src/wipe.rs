//! The wiping of secrets that happens by itself (the feature `zeroize`).
//!
//! The drops of the types that hold secrets and the scratch buffers of an operation wipe through
//! these helpers, which do nothing without the feature. Explicit calls of [`Zeroize::zeroize`]
//! and the [`zeroize::Zeroizing`] values that the API returns wipe either way.

use core::ops::{Deref, DerefMut};

use zeroize::Zeroize;

/// Whether secrets are wiped by themselves: on drop and after an operation (the feature
/// `zeroize`).
#[doc(hidden)]
pub const ENABLED: bool = cfg!(feature = "zeroize");

/// Wipes `value` by its own `Zeroize`, with the feature.
#[inline]
#[doc(hidden)]
pub fn zeroize<T: Zeroize + ?Sized>(value: &mut T) {
    if ENABLED {
        value.zeroize();
    }
}

/// A value wiped on drop by its own `Zeroize`, with the feature: [`zeroize::Zeroizing`] for the
/// temporaries of an operation. An explicit [`Zeroize::zeroize`] wipes it either way.
#[derive(Clone, Default)]
#[doc(hidden)]
pub struct Secret<T: Zeroize>(T);

impl<T: Zeroize> Secret<T> {
    /// Wraps `value`.
    #[inline]
    #[doc(hidden)]
    pub fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T: Zeroize> Deref for Secret<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Zeroize> DerefMut for Secret<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Zeroize> Zeroize for Secret<T> {
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

impl<T: Zeroize> Drop for Secret<T> {
    #[inline]
    fn drop(&mut self) {
        if ENABLED {
            self.0.zeroize();
        }
    }
}

impl<T: Zeroize> core::fmt::Debug for Secret<T> {
    /// Nothing of the value.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Secret(..)")
    }
}
