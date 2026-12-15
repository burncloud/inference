mod common;

use burncloud_inference::{Artifact, Cache, Engine, Error, Manifest};
use common::Temp;
use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    time::Duration,
};

const EXE: &str = env!("CARGO_BIN_EXE_burncloud-local-engine");
const TIMEOUT: Duration = Duration::from_secs(4);
const TEXT: &[u8] = b"hello world\nhello worker\n";
fn file(root: &Temp, text: &[u8]) -> (Cache, Manifest, Artifact) {
    let cache = Cache::open(root.0.join("cache")).unwrap();
    let manifest = Manifest::new("burncloud-bigram", "r1", "disk", text).unwrap();
    let src = root.0.join("source");
    fs::write(&src, text).unwrap();
    let file = cache.acquire_file("tenant", &manifest, &src).unwrap();
    (cache, manifest, file)
}
fn post(engine: &Engine, payload: &serde_json::Value) -> String {
    post_with_headers(engine, payload, "")
}
fn post_with_headers(engine: &Engine, payload: &serde_json::Value, headers: &str) -> String {
    let addr = engine.addr();
    let mut stream = TcpStream::connect_timeout(&addr, TIMEOUT).unwrap();
    stream.set_read_timeout(Some(TIMEOUT)).unwrap();
    let body = payload.to_string();
    let request=format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len());
    stream.write_all(request.as_bytes()).unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    response
}

#[test]
fn real_process_full_and_streamed_completions_and_stop() {
    let root = Temp::new();
    let (cache, m, artifact) = file(&root, TEXT);
    let mut engine = Engine::start(EXE, artifact, TIMEOUT).unwrap();
    assert!(engine.alive().unwrap());
    engine.ready().unwrap();
    assert_eq!(engine.ask("hello", 4).unwrap(), " wo ");
    assert!(engine.ask("hello", 1025).is_err());
    let mut payload = serde_json::json!({"model":"burncloud-bigram","stream":false,"max_tokens":4,"messages":[{"role":"user","content":"hello"}],"service_tier":"default"});
    let raw = post(&engine, &payload);
    let data: serde_json::Value =
        serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(data["usage"]["total_tokens"], 9);
    assert_eq!(data["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    payload["stream"] = true.into();
    payload["stream_options"] = serde_json::json!({"include_usage":true});
    let events = post(&engine, &payload);
    assert!(events.contains("text/event-stream"));
    assert!(events.contains("\"completion_tokens\":4"));
    assert!(events.ends_with("data: [DONE]\n\n"));
    payload["model"] = "other".into();
    assert!(post(&engine, &payload).starts_with("HTTP/1.1 400"));
    assert!(matches!(cache.evict("tenant", &m), Err(Error::Busy)));
    let addr = engine.addr();
    engine.stop().unwrap();
    engine.stop().unwrap();
    assert!(!engine.alive().unwrap());
    assert!(engine.ready().is_err());
    assert!(TcpStream::connect_timeout(&addr, TIMEOUT).is_err());
    assert!(cache.evict("tenant", &m).unwrap());
}

#[test]
fn reject_invalid_engine_before_publication_and_release_leases() {
    let root = Temp::new();
    let (cache, m, artifact) = file(&root, &[255, 254, 255]);
    assert!(Engine::start(EXE, artifact, TIMEOUT).is_err());
    assert!(cache.evict("tenant", &m).unwrap());
    let (_, _, artifact) = file(&root, TEXT);
    fs::write(artifact.path(), b"corrupt").unwrap();
    assert!(matches!(
        Engine::start(EXE, artifact, TIMEOUT),
        Err(Error::Integrity)
    ));
}

#[test]
fn startup_deadline_and_port_conflict() {
    let root = Temp::new();
    let (_, _, artifact) = file(&root, TEXT);
    assert!(Engine::start(EXE, artifact, Duration::from_nanos(1)).is_err());
    let (_, _, artifact) = file(&root, b"GGUF");
    let bound = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = bound.local_addr().unwrap().port();
    assert!(matches!(
        Engine::start_llama(EXE, artifact, port, TIMEOUT),
        Err(Error::Io(_))
    ));
}

#[test]
fn exact_router_meter_for_unicode_text_and_stream() {
    let root = Temp::new();
    let (_, _, artifact) = file(&root, "你好世界".as_bytes());
    let engine = Engine::start(EXE, artifact, TIMEOUT).unwrap();
    let mut payload = serde_json::json!({"model":"burncloud-bigram","messages":[{"role":"system","content":"🙂"},{"role":"user","content":"你好"}],"max_tokens":2});
    let expected = serde_json::json!({"prompt_tokens":3,"completion_tokens":2,"total_tokens":5,
        "prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},
        "completion_tokens_details":{"audio_tokens":0,"reasoning_tokens":0,
        "accepted_prediction_tokens":0,"rejected_prediction_tokens":0}});
    let raw = post(&engine, &payload);
    let parsed: serde_json::Value =
        serde_json::from_str(raw.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(parsed["choices"][0]["message"]["content"], "世界");
    assert_eq!(parsed["usage"], expected);
    payload["stream"] = true.into();
    payload["stream_options"] = serde_json::json!({"include_usage":true});
    let stream = post(&engine, &payload);
    let messages: Vec<serde_json::Value> = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|text| *text != "[DONE]")
        .map(|text| serde_json::from_str(text).unwrap())
        .collect();
    assert_eq!(messages.len(), 2);
    assert_eq!(messages[0]["choices"][0]["delta"]["content"], "世界");
    assert!(messages[0].get("usage").is_none());
    assert_eq!(messages[1]["usage"], expected);
}

#[test]
fn authenticated_worker_checks_each_probe_completion_and_stream() {
    let root = Temp::new();
    let (cache, manifest, artifact) = file(&root, TEXT);
    let mut key = [0xab; 32];
    key[1] = 0;
    key[2] = b'\n';
    let mut worker = Engine::start_authenticated(EXE, artifact, TIMEOUT, key).unwrap();
    worker.ready().unwrap();
    assert_eq!(worker.ask("hello", 4).unwrap(), " wo ");
    let token = hex::encode(key);
    let valid = format!("authorization: Bearer {token}\r\n");
    let wrong = format!("Authorization: Bearer {}\r\n", hex::encode([0xab; 32]));
    let mut body = serde_json::json!({"model":"burncloud-bigram","messages":[{"role":"user","content":"hello"}],"max_tokens":4});
    for stream in [false, true] {
        body["stream"] = stream.into();
        for bad in [
            String::new(),
            wrong.clone(),
            format!("{valid}{valid}"),
            format!("{valid}{wrong}"),
            format!("{wrong}{valid}"),
            format!("Authorization: Basic {token}\r\n"),
            format!("Authorization: Bearer {token},Bearer {token}\r\n"),
            format!("Authorization: Bearer {}\r\n", &token[..63]),
            format!("Authorization: Bearer {}\r\n", token.to_uppercase()),
        ] {
            let failed = post_with_headers(&worker, &body, &bad);
            assert!(failed.starts_with("HTTP/1.1 401 Unauthorized\r\n"));
            assert!(failed.contains("WWW-Authenticate: Bearer\r\n"));
            assert!(!failed.contains(&token));
            assert!(!failed.contains("choices"));
        }
        let ok = post_with_headers(&worker, &body, &valid);
        assert!(ok.starts_with("HTTP/1.1 200 OK\r\n"));
        assert_eq!(ok.ends_with("data: [DONE]\n\n"), stream);
        assert!(ok.contains("\"content\":\" wo \""));
        assert!(!ok.contains(&token));
    }
    worker.ready().unwrap();
    worker.stop().unwrap();
    assert!(cache.evict("tenant", &manifest).unwrap());
}

#[test]
fn truncated_private_pipe_never_falls_back_to_an_open_listener() {
    use std::process::{Command, Stdio};
    let root = Temp::new();
    let (_, manifest, artifact) = file(&root, TEXT);
    let mut child = Command::new(EXE)
        .arg(artifact.path())
        .args([manifest.model(), manifest.sha256(), "--auth-stdin"])
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(&[b'x'; 31]).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(!output.status.success());
    assert_eq!(output.stdout.len(), 0);
    assert!(!String::from_utf8_lossy(&output.stderr).contains(&"x".repeat(31)));
}

#[test]
fn authenticated_requests_require_objects_at_every_level() {
    let root = Temp::new();
    let (_, _, artifact) = file(&root, TEXT);
    let key = [0x81; 32];
    let mut worker = Engine::start_authenticated(EXE, artifact, TIMEOUT, key).unwrap();
    let auth = format!("Authorization: Bearer {}\r\n", hex::encode(key));
    let messages = serde_json::json!([{"role":"user","content":"hello"}]);
    let model = "burncloud-bigram";
    for bad in [
        serde_json::json!([model, messages, false, 4, null, null, null]),
        serde_json::json!({"model":model,"messages":[["user","hello"]],"max_tokens":4}),
        serde_json::json!({"model":model,"messages":messages,"stream":true,"stream_options":[true]}),
        serde_json::json!({"model":model,"messages":messages,"stream":true,"stream_options":null}),
    ] {
        assert!(post_with_headers(&worker, &bad, &auth).starts_with("HTTP/1.1 400 Bad Request\r\n"));
        assert!(post(&worker, &bad).starts_with("HTTP/1.1 401 Unauthorized\r\n"));
    }
    let valid = serde_json::json!({"model":model,"messages":messages,"stream":true,"stream_options":{"include_usage":true}});
    assert!(post_with_headers(&worker, &valid, &auth).starts_with("HTTP/1.1 200 OK\r\n"));
    worker.ready().unwrap();
}

#[test]
fn incompatible_sklearn_release_precision_or_size_never_spawns() {
    use burncloud_inference::{Precision, SklearnWorker};
    use std::path::Path;
    let root = Temp::new();
    for (version, precision, corpus) in [
        ("1.7.0", Precision::Fp32, TEXT),
        ("1.8.0", Precision::Int8, TEXT),
        ("1.8.0", Precision::Fp32, &b"x"[..]),
    ] {
        let (cache, manifest, artifact) = file(&root, corpus);
        let worker = SklearnWorker {
            python: Path::new("/nonexistent"),
            adapter: Path::new("/nonexistent"),
            version,
            precision,
        };
        assert!(matches!(
            Engine::start_sklearn(&worker, artifact, TIMEOUT, [0; 32]),
            Err(Error::Incompatible)
        ));
        assert!(cache.evict("tenant", &manifest).unwrap());
    }
}
