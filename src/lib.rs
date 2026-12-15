//! Local model catalog, content-addressed artifact cache and inference lifecycle.

use thiserror::Error;

/// Invalid inputs, incompatible deployments and transport errors are separate failures.
#[derive(Debug, Error)]
pub enum Error {
    /// One of the caller's inputs is invalid.
    #[error("invalid {0}")]
    Invalid(&'static str),
    /// The received data does not match the trusted manifest.
    #[error("model artifact verification failed")]
    Integrity,
    /// Another task owns the requested resource.
    #[error("resource in use")]
    Busy,
    /// A deployment cannot run on this device.
    #[error("unsupported hardware, engine or insufficient memory")]
    Incompatible,
    /// Another revision has already claimed this identifier.
    #[error("version conflict")]
    Conflict,
    /// A deadline expired.
    #[error("deadline exceeded")]
    Timeout,
    /// The expected model is unavailable.
    #[error("inference service not ready")]
    Unavailable,
    /// A storage or transport operation failed.
    #[error("I/O operation failed")]
    Io(#[from] std::io::Error),
    /// A request or response is malformed.
    #[error("JSON validation failed")]
    Json(#[from] serde_json::Error),
}

mod model;
pub use model::{Catalog, Device, Estimate, Manifest, Precision, Requirements};

mod cache;
pub use cache::{Artifact, Cache};
mod engine;
mod transport;
pub use engine::{Engine, SklearnWorker};
mod deployment;
pub use deployment::{Assignment, Control, Deployment};
pub use transport::update_route;
