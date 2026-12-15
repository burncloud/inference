use burncloud_inference::{Catalog, Device, Error, Manifest, Precision, Requirements};
use ring::digest::{digest, SHA256};
#[test]
fn catalog_pins_revisions_and_tenants() {
    let m = Manifest::new("Model-A", "v1", "source", b"weights").unwrap();
    let encoded = serde_json::to_vec(&m).unwrap();
    let sha = hex::encode(digest(&SHA256, &encoded).as_ref());
    assert_eq!(Manifest::pinned(&encoded, &sha).unwrap(), m);
    assert!(Manifest::pinned(&encoded[1..], &sha).is_err());
    let mut c = Catalog::default();
    c.register("a", m.clone()).unwrap();
    c.register("a", m.clone()).unwrap();
    c.register(
        "a",
        Manifest::new("Model-A", "v2", "source", b"other").unwrap(),
    )
    .unwrap();
    assert!(matches!(
        c.register(
            "a",
            Manifest::new("Model-A", "v1", "changed", b"weights").unwrap()
        ),
        Err(Error::Conflict)
    ));
    assert_eq!(c.search("a", "model").len(), 2);
    assert_eq!(c.search("b", "").len(), 0);
    assert_eq!(c.resolve("a", "Model-A", "v1", m.sha256()).unwrap(), &m);
    assert!(c.resolve("b", "Model-A", "v1", m.sha256()).is_err());
    assert!(c.resolve("a", "Model-A", "v2", m.sha256()).is_err());
    assert!(Manifest::new("ok", "v1", "a", b"").is_err());
}

#[test]
fn memory_floor_compatibility_and_overflow() {
    let req = Requirements {
        architecture: "sm90",
        engine: "test",
        min_driver: 2,
        precision: Precision::Bf16,
        resident_weights: 100,
        kv_bytes_per_token: 2,
        workspace_bytes: 1,
        margin_basis_points: 500,
    };
    let mut d = Device {
        architecture: "sm90",
        engine: "test",
        driver: 2,
        precisions: &[Precision::Bf16],
        available_bytes: 191,
    };
    let plan = req.estimate(&d, 20, 2).unwrap();
    assert_eq!((plan.total, plan.margin, plan.kv), (191, 10, 80));
    d.available_bytes = 190;
    assert!(req.estimate(&d, 20, 2).is_err());
    d.available_bytes = u64::MAX;
    assert!(req.estimate(&d, u32::MAX, u32::MAX).is_err());
    d.driver = 1;
    assert!(req.estimate(&d, 20, 2).is_err());
    d.driver = 2;
    d.architecture = "cpu";
    assert!(req.estimate(&d, 20, 2).is_err());
    d.architecture = "sm90";
    d.engine = "other";
    assert!(req.estimate(&d, 20, 2).is_err());
    d.engine = "test";
    d.precisions = &[Precision::Fp16];
    assert!(req.estimate(&d, 20, 2).is_err());
}
