//! Opt-in loopback interoperability check for two real CPU predictors.
use burncloud_inference::{Cache, Engine, Manifest, Precision, SklearnWorker};
use ring::rand::{SecureRandom, SystemRandom};
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    net::TcpStream,
    path::Path,
    time::Duration,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const TIMEOUT: Duration = Duration::from_secs(15);

fn post(engine: &Engine, body: &Value, auth: &str) -> Result<(String, String)> {
    let addr = engine.addr();
    let mut connection = TcpStream::connect_timeout(&addr, TIMEOUT)?;
    connection.set_read_timeout(Some(TIMEOUT))?;
    let raw = body.to_string();
    write!(connection,"POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{raw}",raw.len())?;
    let mut response = String::new();
    connection.take(131_072).read_to_string(&mut response)?;
    let (head, body) = response.split_once("\r\n\r\n").ok_or("invalid response")?;
    Ok((head.to_owned(), body.to_owned()))
}

fn verify(engine: &mut Engine, key: [u8; 32], expected: &str) -> Result<()> {
    engine.ready()?;
    let auth = format!("Authorization: Bearer {}\r\n", hex::encode(key));
    let mut request =
        json!({"model":"demo","max_tokens":1,"messages":[{"role":"user","content":"cb"}]});
    for headers in [
        String::new(),
        auth.repeat(2),
        "Authorization: Bearer wrong\r\n".into(),
    ] {
        assert!(post(engine, &request, &headers)?
            .0
            .starts_with("HTTP/1.1 401"));
    }
    assert_eq!(engine.ask("cb", 1)?, expected);
    let (head, raw) = post(engine, &request, &auth)?;
    assert!(head.starts_with("HTTP/1.1 200") && head.contains("application/json"));
    let data: Value = serde_json::from_str(&raw)?;
    assert_eq!(data["choices"][0]["message"]["content"], expected);
    assert_eq!(data["usage"]["prompt_tokens"], 2);
    assert_eq!(data["usage"]["completion_tokens"], 1);
    assert_eq!(data["usage"]["total_tokens"], 3);
    request["stream"] = true.into();
    request["stream_options"] = json!({"include_usage":true});
    let (head, raw) = post(engine, &request, &auth)?;
    assert!(head.starts_with("HTTP/1.1 200") && head.contains("text/event-stream"));
    let mut frames = raw.split("\n\n");
    let mut next = || -> Result<Value> {
        let payload = frames
            .next()
            .and_then(|line| line.strip_prefix("data: "))
            .ok_or("missing SSE")?;
        Ok(serde_json::from_str(payload)?)
    };
    let first = next()?;
    assert_eq!(first["choices"][0]["delta"]["content"], expected);
    assert!(first.get("usage").is_none());
    assert_eq!(next()?["usage"], data["usage"]);
    assert_eq!(frames.collect::<Vec<_>>(), ["data: [DONE]", ""]);
    request["max_tokens"] = 1025.into();
    assert!(post(engine, &request, &auth)?.0.starts_with("HTTP/1.1 400"));
    request["max_tokens"] = 1.into();
    request["model"] = "wrong".into();
    assert!(post(engine, &request, &auth)?.0.starts_with("HTTP/1.1 400"));
    Ok(())
}

fn compare(root: &Path, paths: &[String]) -> Result<()> {
    let corpus = b"abXabXabXcbYcbY";
    let manifest = Manifest::new("demo", "v1", "fixture", corpus)?;
    let source = root.join("corpus");
    fs::write(&source, corpus)?;
    let cache = Cache::open(root.join("cache"))?;
    for (backend, expected) in [("rust-bigram", "X"), ("sklearn-tree", "Y")] {
        let artifact = cache.acquire_file("tenant", &manifest, &source)?;
        let mut key = [0; 32];
        SystemRandom::new()
            .fill(&mut key)
            .map_err(|_| "RNG unavailable")?;
        let mut engine = if backend == "rust-bigram" {
            Engine::start_authenticated(&paths[1], artifact, TIMEOUT, key)?
        } else {
            let worker = SklearnWorker {
                python: Path::new(&paths[2]),
                adapter: Path::new(&paths[3]),
                version: "1.8.0",
                precision: Precision::Fp32,
            };
            Engine::start_sklearn(&worker, artifact, TIMEOUT, key)?
        };
        verify(&mut engine, key, expected)?;
        let address = engine.addr();
        engine.stop()?;
        assert!(!engine.alive()? && TcpStream::connect_timeout(&address, TIMEOUT).is_err());
        println!("backend={backend} artifact={} prompt=cb prediction={expected} authenticated=ok json=ok sse=ok limits=ok stop=ok",manifest.sha256());
    }
    assert!(cache.evict("tenant", &manifest)?);
    Ok(())
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.len() != 4 {
        return Err("usage: swap LOCAL_ENGINE PYTHON ADAPTER".into());
    }
    let dir = std::env::temp_dir().join(format!("bc-swap-{}", std::process::id()));
    fs::create_dir(&dir)?;
    let result = compare(&dir, &args);
    fs::remove_dir_all(dir)?;
    result
}
