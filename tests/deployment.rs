mod common;
use burncloud_inference::{
    Artifact, Assignment, Cache, Control, Deployment, Engine, Error, Manifest,
};
use common::Temp;
use std::{
    cell::RefCell,
    net::{SocketAddr, TcpStream},
    num::NonZeroU64,
    rc::Rc,
    time::Duration,
};

#[derive(Default)]
struct Ledger {
    events: Vec<(&'static str, u64)>,
    price: u64,
    draining: bool,
    detached: Option<u64>,
    lost_ack: bool,
    unavailable: Option<String>,
}
#[derive(Clone, Default)]
struct Plane(Rc<RefCell<Ledger>>);
impl Control for Plane {
    fn offer(&mut self, _: &str, manifest: &Manifest) -> Result<NonZeroU64, Error> {
        if self.0.borrow().unavailable.as_deref() == Some(manifest.version()) {
            return Err(Error::Incompatible);
        }
        NonZeroU64::new(self.0.borrow().price).ok_or(Error::Incompatible)
    }
    fn reserve(&mut self, a: &Assignment) -> Result<(), Error> {
        self.0
            .borrow_mut()
            .events
            .push(("reserve", a.generation.get()));
        Ok(())
    }
    fn publish(&mut self, a: &Assignment, address: SocketAddr) -> Result<(), Error> {
        assert!(address.ip().is_loopback());
        let mut ledger = self.0.borrow_mut();
        ledger.events.push(("publish", a.generation.get()));
        if ledger.lost_ack {
            return Err(Error::Unavailable);
        }
        Ok(())
    }
    fn withdraw_and_drain(&mut self, a: &Assignment) -> Result<(), Error> {
        let mut ledger = self.0.borrow_mut();
        ledger.events.push(("withdraw", a.generation.get()));
        if ledger.draining {
            return Err(Error::Busy);
        }
        Ok(())
    }
    fn confirm_stopped(&mut self, a: &Assignment) -> Result<(), Error> {
        let mut ledger = self.0.borrow_mut();
        ledger.events.push(("confirm", a.generation.get()));
        if ledger.detached == Some(a.generation.get()) {
            return Err(Error::Busy);
        }
        Ok(())
    }
    fn release(&mut self, a: &Assignment) -> Result<(), Error> {
        self.0
            .borrow_mut()
            .events
            .push(("release", a.generation.get()));
        Ok(())
    }
}

fn open(root: &Temp, r: &Plane) -> Result<Deployment<Plane>, Error> {
    Deployment::open(root.0.join("state"), "owner", "model", r.clone())
}
fn lease(root: &Temp, tenant: &str) -> Artifact {
    lease_version(root, tenant, "revision")
}
fn lease_version(root: &Temp, tenant: &str, version: &str) -> Artifact {
    let data = b"abcabc";
    let m = Manifest::new("model", version, "disk", data).unwrap();
    Cache::open(root.0.join("cache"))
        .unwrap()
        .acquire(tenant, &m, |_, buf| {
            buf.copy_from_slice(data);
            Ok(())
        })
        .unwrap()
}
fn start(artifact: Artifact) -> Result<Engine, Error> {
    Engine::start(
        env!("CARGO_BIN_EXE_burncloud-local-engine"),
        artifact,
        Duration::from_secs(3),
    )
}

#[test]
fn no_serve_without_active_price_or_authorized_tenant() {
    let root = Temp::new();
    let registry = Plane::default();
    let mut controller = open(&root, &registry).unwrap();
    assert!(controller.deploy(lease(&root, "owner"), start).is_err());
    registry.0.borrow_mut().price = 1;
    assert!(controller.deploy(lease(&root, "other"), start).is_err());
    assert_eq!(registry.0.borrow().events.len(), 0);
    assert!(controller
        .deploy(lease(&root, "owner"), |_| start(lease(&root, "other")))
        .is_err());
    assert_eq!(
        registry.0.borrow().events,
        [("reserve", 1), ("withdraw", 1), ("release", 1)]
    );
}

#[test]
fn reentrant_launch_restart_fencing_and_drain_order() {
    let root = Temp::new();
    let registry = Plane::default();
    registry.0.borrow_mut().price = 1;
    let mut first = open(&root, &registry).unwrap();
    assert!(matches!(open(&root, &registry), Err(Error::Busy)));
    let addr = first.deploy(lease(&root, "owner"), start).unwrap();
    assert_eq!(
        first
            .deploy(lease(&root, "owner"), |_| panic!("duplicate start"))
            .unwrap(),
        addr
    );
    drop(first);
    assert!(TcpStream::connect(addr).is_err());
    assert_eq!(
        registry.0.borrow().events,
        [
            ("reserve", 1),
            ("publish", 1),
            ("publish", 1),
            ("withdraw", 1),
            ("release", 1)
        ]
    );
    let mut second = open(&root, &registry).unwrap();
    assert_eq!(second.desired().unwrap().version(), "revision");
    let endpoint = second.deploy(lease(&root, "owner"), start).unwrap();
    registry.0.borrow_mut().draining = true;
    assert!(matches!(second.stop(), Err(Error::Busy)));
    assert!(TcpStream::connect(endpoint).is_ok());
    assert!(second.refresh().is_err());
    registry.0.borrow_mut().draining = false;
    second.stop().unwrap();
    second.stop().unwrap();
    assert!(TcpStream::connect(endpoint).is_err());
    drop(second);
    assert!(open(&root, &registry).unwrap().desired().is_none());
    assert_eq!(registry.0.borrow().events.last(), Some(&("release", 2)));
}

#[test]
fn interrupted_publish_and_changed_offer_force_reconciliation() {
    let root = Temp::new();
    let registry = Plane::default();
    registry.0.borrow_mut().price = 3;
    let mut first = open(&root, &registry).unwrap();
    registry.0.borrow_mut().lost_ack = true;
    registry.0.borrow_mut().draining = true;
    assert!(first.deploy(lease(&root, "owner"), start).is_err());
    drop(first);
    assert!(matches!(open(&root, &registry), Err(Error::Busy)));
    registry.0.borrow_mut().lost_ack = false;
    registry.0.borrow_mut().draining = false;
    let mut recovered = open(&root, &registry).unwrap();
    assert_eq!(registry.0.borrow().events.last(), Some(&("release", 1)));
    recovered.deploy(lease(&root, "owner"), start).unwrap();
    registry.0.borrow_mut().price = 4;
    assert!(matches!(recovered.refresh(), Err(Error::Conflict)));
    assert_eq!(registry.0.borrow().events.last(), Some(&("release", 2)));
    assert!(recovered
        .deploy(lease(&root, "owner"), |_| Err(Error::Unavailable))
        .is_err());
    assert_eq!(registry.0.borrow().events.last(), Some(&("release", 3)));
}

#[test]
fn lost_launch_ack_before_address_requires_external_stop_proof() {
    let root = Temp::new();
    let registry = Plane::default();
    registry.0.borrow_mut().price = 1;
    let mut first = open(&root, &registry).unwrap();
    let mut detached = None;
    let result = first.deploy(lease(&root, "owner"), |artifact| {
        detached = Some(start(artifact)?);
        registry.0.borrow_mut().detached = Some(1);
        Err(Error::Timeout)
    });
    assert!(matches!(result, Err(Error::Busy)));
    drop(first);
    let mut worker = detached.unwrap();
    worker.ready().unwrap();
    assert!(matches!(open(&root, &registry), Err(Error::Busy)));
    assert!(!registry.0.borrow().events.contains(&("release", 1)));
    assert!(registry.0.borrow().events.contains(&("confirm", 1)));
    worker.stop().unwrap();
    assert!(matches!(open(&root, &registry), Err(Error::Busy)));
    registry.0.borrow_mut().detached = None;
    let mut recovered = open(&root, &registry).unwrap();
    assert_eq!(registry.0.borrow().events.last(), Some(&("release", 1)));
    recovered.deploy(lease(&root, "owner"), start).unwrap();
    assert_eq!(registry.0.borrow().events.last(), Some(&("publish", 2)));
    recovered.stop().unwrap();
}

#[test]
fn unlisted_upgrade_preserves_active_generation() {
    let root = Temp::new();
    let registry = Plane::default();
    registry.0.borrow_mut().price = 1;
    registry.0.borrow_mut().unavailable = Some("unlisted".into());
    let mut first = open(&root, &registry).unwrap();
    let active = first.deploy(lease(&root, "owner"), start).unwrap();
    assert!(matches!(
        first.deploy(lease_version(&root, "owner", "unlisted"), |_| panic!(
            "unlisted version launched"
        )),
        Err(Error::Incompatible)
    ));
    assert_eq!(first.desired().unwrap().version(), "revision");
    assert_eq!(first.refresh().unwrap(), active);
    assert_eq!(
        registry.0.borrow().events,
        [("reserve", 1), ("publish", 1), ("publish", 1)]
    );
    first.stop().unwrap();
}
