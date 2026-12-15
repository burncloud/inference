//! Immutable catalog entries and checked deployment sizing.

use crate::Error;
use ring::digest::{digest, Context, SHA256};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, io::Read};

pub(crate) const BLOCK: usize = 1024 * 1024;
const LIMIT: usize = 1024 * 1024;

pub(crate) fn label(s: &str) -> bool {
    (1..=128).contains(&s.len())
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-._:/".contains(&c))
}

pub(crate) fn hash(data: &[u8]) -> String {
    hex::encode(digest(&SHA256, data).as_ref())
}

/// A version pinned by a trusted publisher. One SHA-256 per 1 MiB block and one for the whole artifact.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub(crate) model: String,
    pub(crate) version: String,
    pub(crate) source: String,
    pub(crate) bytes: u64,
    pub(crate) sha256: String,
    pub(crate) blocks: Vec<String>,
}

impl Manifest {
    /// Build a manifest at the trusted publisher.
    /// # Errors
    /// Rejects invalid identifiers or empty data.
    pub fn new(model: &str, version: &str, source: &str, data: &[u8]) -> Result<Self, Error> {
        Self::from_reader(model, version, source, data)
    }
    /// Hash large files without buffering the complete artifact.
    /// # Errors
    /// Rejects invalid metadata, empty files, files larger than 1 TiB and read errors.
    pub fn from_reader(
        model: &str,
        version: &str,
        source: &str,
        mut input: impl Read,
    ) -> Result<Self, Error> {
        let mut total = Context::new(&SHA256);
        let mut buf = vec![0; BLOCK];
        let mut blocks = Vec::new();
        let mut bytes = 0;
        loop {
            let mut n = 0;
            while n < BLOCK {
                let k = input.read(&mut buf[n..])?;
                if k == 0 {
                    break;
                }
                n += k;
            }
            if n == 0 {
                break;
            }
            if blocks.len() >= LIMIT {
                return Err(Error::Invalid("artifact size"));
            }
            total.update(&buf[..n]);
            blocks.push(hash(&buf[..n]));
            bytes += n as u64;
            if n < BLOCK {
                break;
            }
        }
        let result = Self {
            model: model.to_owned(),
            version: version.to_owned(),
            source: source.to_owned(),
            bytes,
            sha256: hex::encode(total.finish().as_ref()),
            blocks,
        };
        result.validate()?;
        Ok(result)
    }
    /// Parse a manifest after checking an independently trusted SHA-256 of its exact bytes.
    /// # Errors
    /// Rejects modified bytes, invalid JSON, or inconsistent lengths.
    pub fn pinned(json: &[u8], expected: &str) -> Result<Self, Error> {
        if hash(json) != expected {
            return Err(Error::Integrity);
        }
        let item: Self = serde_json::from_slice(json)?;
        item.validate()?;
        Ok(item)
    }
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if ![&self.model, &self.version, &self.source]
            .into_iter()
            .all(|v| label(v))
            || self.bytes == 0
            || self.blocks.len() > LIMIT
            || self.bytes.div_ceil(BLOCK as u64) != self.blocks.len() as u64
            || !self.blocks.iter().chain([&self.sha256]).all(|s| {
                s.len() == 64
                    && s.bytes()
                        .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
            })
        {
            return Err(Error::Invalid("manifest"));
        }
        Ok(())
    }
    /// The deployed model alias.
    #[must_use]
    pub fn model(&self) -> &str {
        &self.model
    }
    /// Immutable revision.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }
    /// Source identifier, never a destination path.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }
    /// SHA-256 of the model.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
    /// File length in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.bytes
    }
}

/// Tenant-separated selection. A search result never opens a serving endpoint.
#[derive(Default)]
pub struct Catalog(BTreeMap<(String, String, String), Manifest>);
impl Catalog {
    /// Add a publisher-approved revision to the tenant's catalog.
    /// # Errors
    /// Invalid metadata and changes to an existing revision are rejected.
    pub fn register(&mut self, tenant: &str, m: Manifest) -> Result<(), Error> {
        if !label(tenant) {
            return Err(Error::Invalid("tenant"));
        }
        m.validate()?;
        let k = (tenant.to_owned(), m.model.clone(), m.version.clone());
        if self.0.get(&k).is_some_and(|old| old != &m) {
            return Err(Error::Conflict);
        }
        self.0.insert(k, m);
        Ok(())
    }
    /// Search only revisions visible to the tenant.
    #[must_use]
    pub fn search(&self, tenant: &str, query: &str) -> Vec<&Manifest> {
        let query = query.to_ascii_lowercase();
        self.0
            .iter()
            .filter(|((t, name, _), _)| t == tenant && name.to_ascii_lowercase().contains(&query))
            .map(|(_, m)| m)
            .collect()
    }
    /// Resolve an exact model revision and digest.
    /// # Errors
    /// Unknown versions or mismatched hashes fail closed.
    pub fn resolve(
        &self,
        tenant: &str,
        model: &str,
        version: &str,
        sha: &str,
    ) -> Result<&Manifest, Error> {
        self.0
            .get(&(tenant.to_owned(), model.to_owned(), version.to_owned()))
            .filter(|m| m.sha256 == sha)
            .ok_or(Error::Unavailable)
    }
}

/// Supported model data representations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Precision {
    /// Unsigned character indices and transition counters in the local bigram worker.
    Uint32,
    /// 4-bit integer.
    Int4,
    /// 8-bit integer.
    Int8,
    /// Half precision.
    Fp16,
    /// Brain floating point.
    Bf16,
    /// Single precision.
    Fp32,
}

/// Capabilities reported by an admitted worker for this engine.
pub struct Device<'a> {
    /// Processor architecture.
    pub architecture: &'a str,
    /// Installed driver generation.
    pub driver: u32,
    /// Execution engine identifier.
    pub engine: &'a str,
    /// Supported representations.
    pub precisions: &'a [Precision],
    /// Unreserved device capacity.
    pub available_bytes: u64,
}

/// Publisher-supplied memory geometry of one model.
pub struct Requirements<'a> {
    /// Processor architecture.
    pub architecture: &'a str,
    /// Minimum driver generation.
    pub min_driver: u32,
    /// Execution engine identifier.
    pub engine: &'a str,
    /// Model weight representation.
    pub precision: Precision,
    /// Resident weights in bytes.
    pub resident_weights: u64,
    /// Cache bytes per token per sequence.
    pub kv_bytes_per_token: u64,
    /// Runtime scratch and fixed costs.
    pub workspace_bytes: u64,
    /// Safety headroom in basis points, from 1 to 10000.
    pub margin_basis_points: u32,
}

/// Byte totals for reserving a device.
#[derive(Debug, PartialEq, Eq)]
pub struct Estimate {
    /// Resident model size.
    pub weights: u64,
    /// Cache across concurrent sequences.
    pub kv: u64,
    /// Fixed runtime allocation.
    pub workspace: u64,
    /// Rounded-up safety headroom.
    pub margin: u64,
    /// Required capacity.
    pub total: u64,
}

impl Requirements<'_> {
    /// Check hardware and account for weights, key/value cache, runtime and headroom.
    /// # Errors
    /// Rejects incompatible engines, arithmetic overflow, missing capacity and invalid geometry.
    pub fn estimate(
        &self,
        d: &Device<'_>,
        context: u32,
        concurrency: u32,
    ) -> Result<Estimate, Error> {
        if !label(self.architecture)
            || !label(self.engine)
            || d.architecture != self.architecture
            || d.driver < self.min_driver
            || d.engine != self.engine
            || !d.precisions.contains(&self.precision)
            || context == 0
            || concurrency == 0
            || self.resident_weights == 0
            || !(1..=10000).contains(&self.margin_basis_points)
        {
            return Err(Error::Incompatible);
        }
        let kv = self
            .kv_bytes_per_token
            .checked_mul(u64::from(context) * u64::from(concurrency))
            .ok_or(Error::Incompatible)?;
        let base = self
            .resident_weights
            .checked_add(kv)
            .and_then(|x| x.checked_add(self.workspace_bytes))
            .ok_or(Error::Incompatible)?;
        let margin = u64::try_from(
            (u128::from(base) * u128::from(self.margin_basis_points)).div_ceil(10_000),
        )
        .map_err(|_| Error::Incompatible)?;
        let total = base
            .checked_add(margin)
            .filter(|x| *x <= d.available_bytes)
            .ok_or(Error::Incompatible)?;
        Ok(Estimate {
            weights: self.resident_weights,
            kv,
            workspace: self.workspace_bytes,
            margin,
            total,
        })
    }
}

#[cfg(test)]
mod boundary_tests {
    use super::*;

    #[test]
    fn search_is_scoped_but_resolution_is_case_and_revision_exact() {
        let mut c = Catalog::default();
        let m = Manifest::new("Alpha", "v3", "local", b"v3").unwrap();
        for tenant in ["one", "two"] {
            c.register(tenant, m.clone()).unwrap();
        }
        c.register(
            "two",
            Manifest::new("Alpine", "v1", "second", b"v1").unwrap(),
        )
        .unwrap();
        assert_eq!(c.search("one", "ALP"), vec![&m]);
        assert_eq!(c.search("two", "alp").len(), 2);
        assert_eq!(c.search("missing", ""), [] as [&Manifest; 0]);
        for (tenant, model, version) in [
            ("ONE", "Alpha", "v3"),
            ("one", "alpha", "v3"),
            ("one", "Alpha", "v2"),
        ] {
            assert!(c.resolve(tenant, model, version, m.sha256()).is_err());
        }
        assert!(c
            .register(
                "one",
                Manifest::new("Alpha", "v3", "local", b"changed").unwrap()
            )
            .is_err());
        assert_eq!(c.resolve("one", "Alpha", "v3", m.sha256()).unwrap(), &m);
    }

    #[test]
    fn pinned_metadata_does_not_excuse_missing_blocks_or_bad_digests() {
        let data = vec![7; BLOCK + 1];
        let mut m = Manifest::new("model", "v1", "source", &data).unwrap();
        assert_eq!(m.blocks.len(), 2);
        assert_eq!(m.blocks[1], hash(&[7]));
        let bytes = serde_json::to_vec(&m).unwrap();
        assert!(Manifest::pinned(&bytes, &hash(&data)).is_err());
        m.blocks.pop();
        let partial = serde_json::to_vec(&m).unwrap();
        assert!(Manifest::pinned(&partial, &hash(&partial)).is_err());
        m.blocks.push("F".repeat(64));
        assert!(m.validate().is_err());
    }

    #[test]
    fn reserve_ceilings_include_headroom_and_every_sequence() {
        let mut d = Device {
            architecture: "cpu",
            driver: 3,
            engine: "e",
            precisions: &[Precision::Bf16],
            available_bytes: 31,
        };
        let mut req = Requirements {
            architecture: "cpu",
            engine: "e",
            precision: Precision::Bf16,
            min_driver: 3,
            resident_weights: 5,
            workspace_bytes: 1,
            kv_bytes_per_token: 2,
            margin_basis_points: 1,
        };
        let plan = req.estimate(&d, 3, 4).unwrap();
        assert_eq!((plan.kv, plan.margin, plan.total), (24, 1, 31));
        for (size, n) in [(0, 1), (1, 0), (u32::MAX, u32::MAX)] {
            assert!(req.estimate(&d, size, n).is_err());
        }
        d.available_bytes -= 1;
        assert!(req.estimate(&d, 3, 4).is_err());
        d.available_bytes = u64::MAX;
        d.driver = 2;
        assert!(req.estimate(&d, 3, 4).is_err());
        d.driver = 3;
        req.margin_basis_points = 10001;
        assert!(req.estimate(&d, 3, 4).is_err());
    }
}
