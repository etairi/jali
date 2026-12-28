//! LaBRADOR's public matrices kept transformed across proofs ([`Prepared`]).
//!
//! Every level reads the matrices $`A`$, $`(B\mid C)`$ and $`D`$ of its public seed as streams,
//! entry after entry, row after row: the inner commitments and the outer commitments of the
//! prover, and the aggregation of the next level's relation on both sides. Each entry is
//! transformed before its products. [`Prepared`] keeps the transforms of each stream as far as
//! a proof read it, and continues the stream when a later proof reads further, so that the
//! proofs and verifications that share it read the transforms instead of computing them again.
//! The matrices are public, and so are their transforms.
use super::{Proof, Witness, params::Policy, ring::Rq, sample::Matrix, statement::Statement};
use crate::Error;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The transforms of the entries of LaBRADOR's public matrices for one ring and public seed.
pub(crate) struct MatrixCache {
    ring: Arc<Rq>,
    pp_seed: [u8; 32],
    streams: Mutex<HashMap<(u32, u32), Stream>>,
}

/// One matrix stream: its reader, after the entries whose transforms `hats` holds.
struct Stream {
    reader: Matrix,
    hats: Arc<Vec<u64>>,
}

impl MatrixCache {
    pub(crate) fn new(ring: &Arc<Rq>, pp_seed: &[u8; 32]) -> Self {
        Self {
            ring: ring.clone(),
            pp_seed: *pp_seed,
            streams: Mutex::new(HashMap::new()),
        }
    }

    /// Whether `ring` takes these transforms ([`Rq::same_domain`]).
    pub(crate) fn serves(&self, ring: &Rq, pp_seed: &[u8; 32]) -> bool {
        self.ring.same_domain(ring) && self.pp_seed == *pp_seed
    }

    /// The transforms of at least the first `count` entries of the stream of `purpose` at
    /// `level`, in their order, [`Rq::hat_len`] words each.
    pub(crate) fn entries(
        &self,
        purpose: u32,
        level: u32,
        count: usize,
    ) -> Result<Arc<Vec<u64>>, Error> {
        let (d, k) = (self.ring.degree(), self.ring.hat_len());
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        let stream = streams.entry((purpose, level)).or_insert_with(|| Stream {
            reader: Matrix::new(&self.ring, &self.pp_seed, purpose, level),
            hats: Arc::new(Vec::new()),
        });
        let have = stream.hats.len() / k;
        if have < count {
            let mut hats = Vec::with_capacity(count * k);
            hats.extend_from_slice(&stream.hats);
            hats.resize(count * k, 0);
            let mut entry = vec![0u64; d];
            for hat in hats[have * k..].chunks_exact_mut(k) {
                if let Err(e) = stream.reader.next_poly(&mut entry) {
                    // The reader moved on without the transforms: start this stream again.
                    streams.remove(&(purpose, level));
                    return Err(e);
                }
                self.ring.ntt_into(&entry, hat);
            }
            stream.hats = Arc::new(hats);
        }
        Ok(stream.hats.clone())
    }
}

/// The entries of one public matrix, row after row, as transforms: kept ones, or read from the
/// stream and transformed, the same values.
pub(crate) enum Entries {
    Kept {
        hats: Arc<Vec<u64>>,
        at: usize,
    },
    Stream {
        matrix: Box<Matrix>,
        entry: Vec<u64>,
        hat: Vec<u64>,
    },
}

impl Entries {
    /// The first `count` entries of the stream of `purpose` at `level` of `pp_seed`, from
    /// `cache` if there is one.
    pub(crate) fn new(
        ring: &Rq,
        pp_seed: &[u8; 32],
        cache: Option<&MatrixCache>,
        purpose: u32,
        level: u32,
        count: usize,
    ) -> Result<Self, Error> {
        Ok(match cache {
            Some(cache) => Entries::Kept {
                hats: cache.entries(purpose, level, count)?,
                at: 0,
            },
            None => Entries::Stream {
                matrix: Box::new(Matrix::new(ring, pp_seed, purpose, level)),
                entry: vec![0u64; ring.degree()],
                hat: vec![0u64; ring.hat_len()],
            },
        })
    }

    /// The transform of the next entry.
    pub(crate) fn next(&mut self, ring: &Rq) -> Result<&[u64], Error> {
        let k = ring.hat_len();
        match self {
            Entries::Kept { hats, at } => {
                let start = *at;
                let hat = hats.get(start..start + k).ok_or(Error::Dimension)?;
                *at += k;
                Ok(hat)
            }
            Entries::Stream { matrix, entry, hat } => {
                matrix.next_poly(entry)?;
                ring.ntt_into(entry, hat);
                Ok(hat)
            }
        }
    }
}

/// LaBRADOR's public matrices for one ring and public seed, kept transformed for the proofs and
/// verifications that use them: each level's matrices are read from the seed and transformed
/// once, as far as a proof needs them, and read from memory afterwards. [`Prepared::prove`] and
/// [`Prepared::verify`] give the proofs and decisions of [`crate::prove`] and
/// [`crate::verify`] with the same seed. The memory grows with the matrices read: for each
/// entry read, its transform, a few words per coefficient. It may be shared by threads.
pub struct Prepared {
    pub(crate) cache: Arc<MatrixCache>,
}

impl Prepared {
    /// Nothing kept yet, for statements over `ring` (or another ring of its modulus and degree)
    /// and the public matrices of `pp_seed`.
    pub fn new(ring: &Arc<Rq>, pp_seed: &[u8; 32]) -> Self {
        Self {
            cache: Arc::new(MatrixCache::new(ring, pp_seed)),
        }
    }

    /// [`crate::prove`] with this public seed: the same proof. Fails with
    /// [`Error::Parameter`] for a statement over a ring of another modulus or degree.
    pub fn prove(
        &self,
        statement: &Statement,
        witness: &Witness,
        context_bytes: &[u8],
        policy: &Policy,
    ) -> Result<Proof, Error> {
        crate::prove_with(
            statement,
            witness,
            &self.cache.pp_seed,
            context_bytes,
            policy,
            Some(self.cache.clone()),
        )
    }

    /// [`crate::verify`] with this public seed: the same decision. Fails with
    /// [`Error::Parameter`] for a statement over a ring of another modulus or degree.
    pub fn verify(
        &self,
        statement: &Statement,
        proof: &Proof,
        context_bytes: &[u8],
        policy: &Policy,
    ) -> Result<(), Error> {
        crate::verify_with(
            statement,
            proof,
            &self.cache.pp_seed,
            context_bytes,
            policy,
            Some(self.cache.clone()),
        )
    }
}

impl core::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Prepared").finish_non_exhaustive()
    }
}
