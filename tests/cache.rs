mod common;
use burncloud_inference::{Cache, Error, Manifest};
use common::Temp;
use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    sync::atomic::{AtomicUsize, Ordering},
};
const BLOCK: usize = 1024 * 1024;

#[test]
fn incomplete_files_resume_in_the_same_revision_only() {
    let temp = Temp::new();
    let cache = Cache::open(&temp.0).unwrap();
    let data = vec![b'x'; BLOCK + 3];
    let a = Manifest::new("m", "1", "origin", &data).unwrap();
    let b = Manifest::new("m", "1", "other", &data).unwrap();
    let mut copied = vec![];
    for m in [&a, &b, &a] {
        let result = cache.acquire("user", m, |offset, buf| {
            copied.push(offset);
            if offset != 0 {
                return Err(Error::Timeout);
            }
            buf.fill(b'x');
            Ok(())
        });
        assert!(matches!(result, Err(Error::Timeout)));
    }
    assert_eq!(copied, [0, BLOCK as u64, 0, BLOCK as u64, BLOCK as u64]);
    assert!(!cache.evict("user", &a).unwrap());
    let artifact = cache
        .acquire("user", &a, |offset, buf| {
            assert_eq!(offset, BLOCK as u64);
            buf.fill(b'x');
            Ok(())
        })
        .unwrap();
    assert_eq!(fs::read(artifact.path()).unwrap(), data);
}

#[test]
fn concurrent_downloads_reuse_verified_content_and_hold_leases() {
    let temp = Temp::new();
    let cache = Cache::open(&temp.0).unwrap();
    let m = Manifest::new("model", "1", "source", b"good").unwrap();
    let calls = AtomicUsize::new(0);
    let obtain = || {
        cache
            .acquire("tenant", &m, |_, buf| {
                calls.fetch_add(1, Ordering::SeqCst);
                buf.copy_from_slice(b"good");
                Ok(())
            })
            .unwrap()
    };
    let (a, b) = std::thread::scope(|s| {
        let ops = [s.spawn(obtain), s.spawn(obtain)];
        let [x, y] = ops.map(|op| op.join().unwrap());
        (x, y)
    });
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(a.path(), b.path());
    assert!(matches!(cache.evict("tenant", &m), Err(Error::Busy)));
    let other = cache.acquire("separate", &m, |_, _buf| Err(Error::Unavailable));
    assert!(matches!(other, Err(Error::Unavailable)));
    drop(a);
    assert!(matches!(cache.evict("tenant", &m), Err(Error::Busy)));
    drop(b);
    assert!(cache.evict("tenant", &m).unwrap());
    let forged = cache.acquire("tenant", &m, |_, buf| {
        buf.copy_from_slice(b"fake");
        Ok(())
    });
    assert!(matches!(forged, Err(Error::Integrity)));
    let valid = obtain();
    fs::write(valid.path(), b"fake").unwrap();
    assert!(matches!(valid.verify(), Err(Error::Integrity)));
    assert!(cache.acquire("tenant", &m, |_, _| Ok(())).is_err());
}

#[test]
fn ranges_require_matching_etag_and_content_range() {
    let temp = Temp::new();
    let cache = Cache::open(&temp.0).unwrap();
    let m = Manifest::new("m", "v", "mirror", b"abc").unwrap();
    for (tag, range, valid) in [
        ("invalid", "0-2", false),
        (m.sha256(), "1-2", false),
        (m.sha256(), "0-2", true),
    ] {
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = socket.local_addr().unwrap();
        let response=format!("HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {range}/3\r\nETag: \"{tag}\"\r\nContent-Length: 3\r\n\r\nabc");
        let thread = std::thread::spawn(move || {
            let (mut s, _) = socket.accept().unwrap();
            let mut req = Vec::new();
            while !req.ends_with(b"\r\n\r\n") {
                let mut byte = [0];
                s.read_exact(&mut byte).unwrap();
                req.push(byte[0]);
            }
            assert!(String::from_utf8(req).unwrap().contains("Range: bytes=0-2"));
            s.write_all(response.as_bytes()).unwrap();
        });
        assert_eq!(cache.acquire_local_http("tenant", &m, addr).is_ok(), valid);
        thread.join().unwrap();
    }
    assert!(cache
        .acquire_local_http("tenant", &m, "192.0.2.1:1".parse().unwrap())
        .is_err());
}

#[test]
fn reject_inconsistent_whole_digest_and_recheck_damaged_part() {
    let temp = Temp::new();
    let cache = Cache::open(&temp.0).unwrap();
    let bytes = vec![b'a'; BLOCK + 1];
    let good = Manifest::new("m", "1", "source", &bytes).unwrap();
    let mut json = serde_json::to_value(&good).unwrap();
    json["sha256"] = serde_json::Value::String("f".repeat(64));
    let corrupt: Manifest = serde_json::from_value(json).unwrap();
    assert!(matches!(
        cache.acquire("tenant", &corrupt, |_, data| {
            data.fill(b'a');
            Ok(())
        }),
        Err(Error::Integrity)
    ));
    assert!(!cache.evict("tenant", &corrupt).unwrap());
    let _ = cache.acquire("tenant", &good, |offset, data| {
        if offset > 0 {
            return Err(Error::Timeout);
        }
        data.fill(b'a');
        Ok(())
    });
    let tenant = fs::read_dir(&temp.0)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let part = fs::read_dir(tenant.join(good.sha256()))
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.extension().is_some_and(|s| s == "part"))
        .unwrap();
    let mut file = fs::OpenOptions::new().write(true).open(part).unwrap();
    file.write_all(b"z").unwrap();
    drop(file);
    let mut starts = Vec::new();
    cache
        .acquire("tenant", &good, |offset, data| {
            starts.push(offset);
            data.fill(b'a');
            Ok(())
        })
        .unwrap();
    assert_eq!(starts, [0, BLOCK as u64]);
}

#[cfg(unix)]
#[test]
fn reject_linked_sources_before_copy() {
    let temp = Temp::new();
    let source = temp.0.join("source");
    let link = temp.0.join("link");
    let cache = Cache::open(temp.0.join("cache")).unwrap();
    let manifest = Manifest::new("m", "v", "disk", b"good").unwrap();
    fs::write(&source, b"good").unwrap();
    std::os::unix::fs::symlink(&source, &link).unwrap();
    assert!(cache.acquire_file("t", &manifest, &link).is_err());
    fs::remove_file(&link).unwrap();
    fs::hard_link(&source, &link).unwrap();
    assert!(cache.acquire_file("t", &manifest, &link).is_err());
    assert!(cache.acquire_file("t", &manifest, &source).is_err());
    fs::remove_file(link).unwrap();
    cache.acquire_file("t", &manifest, &source).unwrap();
}
