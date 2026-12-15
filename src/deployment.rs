//! A file-backed, single-writer reconciler. External callbacks are fenced by generation.

use crate::{
    cache::{exclusive, private_dir, regular, writable, Held},
    model::{hash, label},
    Artifact, Engine, Error, Manifest,
};
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, File},
    io::Write,
    net::{SocketAddr, TcpStream},
    num::NonZeroU64,
    path::{Path, PathBuf},
    time::Duration,
};

/// External effects must be idempotent for (tenant, model, generation).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assignment {
    /// Owner of the reserved worker.
    pub tenant: String,
    /// Verified version to load.
    pub manifest: Manifest,
    /// Fencing token, strictly increasing within one tenant/model.
    pub generation: NonZeroU64,
    /// Immutable approved route and tariff revision.
    pub offer: NonZeroU64,
}

/// Adapter to a resource scheduler and a priced supply catalog.
pub trait Control {
    /// Resolve the current active offer for the exact tenant, upstream model, mapping and tariff.
    /// # Errors
    /// Return an error for missing, unauthorised or unpriced mappings.
    fn offer(&mut self, tenant: &str, model: &Manifest) -> Result<NonZeroU64, Error>;
    /// Reserve the required device capacity, once per generation.
    /// # Errors
    /// Reject stale or incompatible requests or insufficient capacity.
    fn reserve(&mut self, assignment: &Assignment) -> Result<(), Error>;
    /// Atomically compare the approved offer, then register an endpoint with a renewable lease.
    /// # Errors
    /// Reject changed mappings, stale owners and missing prices.
    fn publish(&mut self, assignment: &Assignment, addr: SocketAddr) -> Result<(), Error>;
    /// Remove only this generation and wait for outstanding calls to finish.
    /// # Errors
    /// Return an error until the generation has drained. Already absent is successful.
    fn withdraw_and_drain(&mut self, assignment: &Assignment) -> Result<(), Error>;
    /// Confirm that the supervisor has fenced and reaped this generation or never launched it.
    /// This is required whenever the controller has no owned process handle.
    /// # Errors
    /// Unknown launch or stop outcomes must block release, even when no port was recorded.
    fn confirm_stopped(&mut self, assignment: &Assignment) -> Result<(), Error>;
    /// Relinquish only this generation's reservation.
    /// # Errors
    /// Return an error for unknown outcomes. Already absent is successful.
    fn release(&mut self, assignment: &Assignment) -> Result<(), Error>;
}

#[derive(Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    desired: Option<Manifest>,
    generation: u64,
    active: Option<Assignment>,
    endpoint: Option<SocketAddr>,
    retiring: bool,
}
impl Record {
    fn validate(&self, tenant: &str, model: &str) -> Result<(), Error> {
        if let Some(m) = &self.desired {
            m.validate()?;
            if m.model() != model {
                return Err(Error::Integrity);
            }
        }
        if let Some(a) = &self.active {
            a.manifest.validate()?;
            if a.tenant != tenant
                || a.manifest.model() != model
                || self.generation != a.generation.get()
            {
                return Err(Error::Integrity);
            }
        }
        if self.endpoint.is_some_and(|addr| {
            !addr.ip().is_loopback() || addr.port() == 0 || self.active.is_none()
        }) {
            return Err(Error::Integrity);
        }
        Ok(())
    }
}

/// Persistent deployment state for one tenant and alias. Holds an OS writer lock for its lifetime.
pub struct Deployment<C: Control> {
    tenant: String,
    model: String,
    root: PathBuf,
    current: Record,
    engine: Option<Engine>,
    control: C,
    _lock: Held,
}
impl<C: Control> Deployment<C> {
    /// Recover a local deployment. Reconcile any previous generation before accepting a new request.
    /// # Errors
    /// Rejects duplicate controllers, malformed records or unresolved previous reservations.
    pub fn open(
        root: impl AsRef<Path>,
        tenant: &str,
        model: &str,
        control: C,
    ) -> Result<Self, Error> {
        if !label(tenant) || !label(model) {
            return Err(Error::Invalid("deployment"));
        }
        private_dir(root.as_ref())?;
        let root = root
            .as_ref()
            .canonicalize()?
            .join(hash(&serde_json::to_vec(&(tenant, model))?));
        private_dir(&root)?;
        let lock = exclusive(&root.join("controller"))?;
        let state = root.join("state");
        let current: Record = if regular(&state)? {
            serde_json::from_reader(File::open(state)?)?
        } else {
            Record::default()
        };
        current.validate(tenant, model)?;
        let mut controller = Self {
            tenant: tenant.to_owned(),
            model: model.to_owned(),
            root,
            current,
            engine: None,
            control,
            _lock: lock,
        };
        controller.retire()?;
        Ok(controller)
    }

    /// Desired model retained across process and controller restarts.
    #[must_use]
    pub fn desired(&self) -> Option<&Manifest> {
        self.current.desired.as_ref()
    }

    fn commit(&mut self, next: Record) -> Result<(), Error> {
        next.validate(&self.tenant, &self.model)?;
        let staging = self.root.join("staging");
        let mut out = writable(&staging)?;
        out.set_len(0)?;
        out.write_all(&serde_json::to_vec(&next)?)?;
        out.sync_all()?;
        drop(out);
        fs::rename(staging, self.root.join("state"))?;
        self.current = next;
        #[cfg(unix)]
        File::open(&self.root)?.sync_all()?;
        Ok(())
    }

    fn retire(&mut self) -> Result<(), Error> {
        if self.current.active.is_some() && !self.current.retiring {
            self.commit(Record {
                retiring: true,
                ..self.current.clone()
            })?;
        }
        if let Some(a) = self.current.active.as_ref() {
            self.control.withdraw_and_drain(a)?;
            if let Some(engine) = self.engine.as_mut() {
                engine.stop()?;
            } else {
                self.control.confirm_stopped(a)?;
                if let Some(addr) = self.current.endpoint {
                    match TcpStream::connect_timeout(&addr, Duration::from_millis(150)) {
                        Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => (),
                        _ => return Err(Error::Busy),
                    }
                }
            }
            self.control.release(a)?;
            self.engine = None;
            self.commit(Record {
                active: None,
                endpoint: None,
                retiring: false,
                ..self.current.clone()
            })?;
        }
        Ok(())
    }

    /// Persist the target, reserve capacity, start an engine and publish only after successful inference.
    /// The launch callback consumes the leased artifact. Repeating a healthy target renews its lease.
    /// # Errors
    /// Activation fails closed on mismatches, stale offers, failed launches, probes or external effects.
    pub fn deploy(
        &mut self,
        artifact: Artifact,
        launch: impl FnOnce(Artifact) -> Result<Engine, Error>,
    ) -> Result<SocketAddr, Error> {
        if artifact.tenant() != self.tenant || artifact.manifest().model() != self.model {
            return Err(Error::Invalid("assignment"));
        }
        artifact.verify()?;
        let target = artifact.manifest().clone();
        self.deploy_with(&target, |_| Ok(artifact), |_, artifact| launch(artifact))
    }

    /// Reserve storage and compute before fetching a pinned artifact and launching the worker.
    /// A healthy retry reuses both the artifact and process. Callers must already have
    /// authorized this tenant and exact publisher revision before invoking the operation.
    /// # Errors
    /// Fails closed on unavailable offers, mismatched cache contents, launch or publication failure.
    pub fn deploy_with(
        &mut self,
        target: &Manifest,
        prepare: impl FnOnce(&Assignment) -> Result<Artifact, Error>,
        launch: impl FnOnce(&Assignment, Artifact) -> Result<Engine, Error>,
    ) -> Result<SocketAddr, Error> {
        target.validate()?;
        if target.model() != self.model {
            return Err(Error::Invalid("target"));
        }
        if let Some(a) = &self.current.active {
            if self.current.desired.as_ref() == Some(target)
                && &a.manifest == target
                && self.engine.is_some()
                && !self.current.retiring
            {
                return self.refresh();
            }
        }
        let generation = self
            .current
            .generation
            .checked_add(1)
            .and_then(NonZeroU64::new)
            .ok_or(Error::Conflict)?;
        let offer = self.control.offer(&self.tenant, target)?;
        self.retire()?;
        let a = Assignment {
            tenant: self.tenant.clone(),
            manifest: target.clone(),
            generation,
            offer,
        };
        self.commit(Record {
            desired: Some(target.clone()),
            generation: generation.get(),
            active: Some(a.clone()),
            endpoint: None,
            retiring: false,
        })?;
        let outcome = (|| {
            self.control.reserve(&a)?;
            let artifact = prepare(&a)?;
            if artifact.tenant() != self.tenant || artifact.manifest() != target {
                return Err(Error::Integrity);
            }
            artifact.verify()?;
            let engine = launch(&a, artifact)?;
            let addr = engine.addr();
            self.engine = Some(engine);
            self.commit(Record {
                endpoint: Some(addr),
                ..self.current.clone()
            })?;
            self.publish()
        })();
        if outcome.is_err() {
            self.retire()?;
        }
        outcome
    }

    fn publish(&mut self) -> Result<SocketAddr, Error> {
        let a = self.current.active.as_ref().ok_or(Error::Unavailable)?;
        let engine = self.engine.as_mut().ok_or(Error::Unavailable)?;
        if self.current.retiring
            || engine.tenant() != Some(&self.tenant)
            || engine.manifest() != Some(&a.manifest)
            || self.current.desired.as_ref() != Some(&a.manifest)
            || self.control.offer(&self.tenant, &a.manifest)? != a.offer
        {
            return Err(Error::Conflict);
        }
        engine.ready()?;
        self.control.publish(a, engine.addr())?;
        Ok(engine.addr())
    }

    /// Check the live service and offer before renewing its route. Invalid endpoints are retired.
    /// # Errors
    /// Failed readiness, renewal, withdrawal or cleanup is reported to the caller.
    pub fn refresh(&mut self) -> Result<SocketAddr, Error> {
        let outcome = self.publish();
        if outcome.is_err() {
            self.retire()?;
        }
        outcome
    }

    /// Clear desired state, withdraw routing, drain, terminate and release in order.
    /// # Errors
    /// Failures retain the generation for an idempotent retry.
    pub fn stop(&mut self) -> Result<(), Error> {
        if self.current.desired.is_some() {
            self.commit(Record {
                desired: None,
                ..self.current.clone()
            })?;
        }
        self.retire()
    }
}

impl<C: Control> Drop for Deployment<C> {
    fn drop(&mut self) {
        let _ = self.retire();
    }
}

#[cfg(test)]
mod record_tests {
    use super::*;

    fn running() -> Record {
        let m = Manifest::new("model", "revision", "store", b"weights").unwrap();
        Record {
            generation: 3,
            desired: Some(m.clone()),
            active: Some(Assignment {
                tenant: "a".into(),
                manifest: m,
                generation: NonZeroU64::new(3).unwrap(),
                offer: NonZeroU64::new(9).unwrap(),
            }),
            endpoint: Some(([127, 0, 0, 1], 5001).into()),
            retiring: false,
        }
    }

    #[test]
    fn recovered_endpoint_must_have_the_current_generation_tenant_and_model() {
        let mut record = running();
        let encoded = serde_json::to_vec(&record).unwrap();
        let restored: Record = serde_json::from_slice(&encoded).unwrap();
        restored.validate("a", "model").unwrap();
        assert!(restored.validate("b", "model").is_err());
        assert!(restored.validate("a", "different").is_err());
        record.generation += 1;
        assert!(record.validate("a", "model").is_err());
        record.active = None;
        assert!(record.validate("a", "model").is_err());
    }

    #[test]
    fn restart_refuses_unbound_or_nonlocal_publication() {
        for addr in ["127.0.0.1:0", "[::]:5001", "192.0.2.1:5001"] {
            let record = Record {
                endpoint: Some(addr.parse().unwrap()),
                ..running()
            };
            assert!(record.validate("a", "model").is_err());
        }
        let mut r = running();
        r.retiring = true;
        r.endpoint = None;
        r.validate("a", "model").unwrap();
        assert!(r.active.is_some());
        let mut value = serde_json::to_value(r).unwrap();
        value["active"]["offer"] = serde_json::json!(0);
        assert!(serde_json::from_value::<Record>(value).is_err());
    }
}
