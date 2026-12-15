//! CPU character bigram engine with loopback-only OpenAI-compatible completions.

use burncloud_inference::Error;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread,
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

struct Model {
    name: String,
    start: char,
    transitions: BTreeMap<char, char>,
    token: Option<Zeroizing<String>>,
}
impl Model {
    fn load() -> Result<Self, Error> {
        let mut args = std::env::args_os().skip(1);
        let path = args.next().ok_or(Error::Invalid("file"))?;
        let name = args
            .next()
            .and_then(|a| a.into_string().ok())
            .ok_or(Error::Invalid("model"))?;
        let expected = args
            .next()
            .and_then(|a| a.into_string().ok())
            .ok_or(Error::Invalid("digest"))?;
        let token = match args.next().as_deref().and_then(std::ffi::OsStr::to_str) {
            Some("--auth-stdin") => {
                let mut secret = Zeroizing::new([0; 32]);
                std::io::stdin().read_exact(&mut secret[..])?;
                Some(Zeroizing::new(hex::encode(&secret[..])))
            }
            Some("--local-test") => None,
            _ => return Err(Error::Invalid("authorization mode")),
        };
        if args.next().is_some() || name.len() > 128 || name.is_empty() {
            return Err(Error::Invalid("arguments"));
        }
        let mut text = String::new();
        std::fs::File::open(path)?
            .take(8_388_609)
            .read_to_string(&mut text)?;
        if text.len() > 8_388_608
            || hex::encode(ring::digest::digest(&ring::digest::SHA256, text.as_bytes()).as_ref())
                != expected
        {
            return Err(Error::Integrity);
        }
        let start = text.chars().next().ok_or(Error::Invalid("empty corpus"))?;
        let mut counts = BTreeMap::<(char, char), u32>::new();
        for pair in text.chars().zip(text.chars().skip(1)) {
            *counts.entry(pair).or_default() += 1;
            if counts.len() > 262_144 {
                return Err(Error::Invalid("vocabulary"));
            }
        }
        let mut best = BTreeMap::<char, (char, u32)>::new();
        for ((from, to), n) in counts {
            let slot = best.entry(from).or_insert((to, n));
            if n > slot.1 {
                *slot = (to, n);
            }
        }
        Ok(Self {
            name,
            token,
            start,
            transitions: best.into_iter().map(|(from, (to, _))| (from, to)).collect(),
        })
    }
    fn generate(&self, request: &Request) -> Result<(String, Value), Error> {
        if request.model != self.name
            || request.messages.is_empty()
            || request.messages.len() > 128
            || request
                .service_tier
                .as_deref()
                .is_some_and(|tier| tier != "default")
            || request.max_tokens.is_some() && request.max_completion_tokens.is_some()
        {
            return Err(Error::Invalid("completion request"));
        }
        let limit = request
            .max_tokens
            .or(request.max_completion_tokens)
            .unwrap_or(16);
        if !(1..=1024).contains(&limit) {
            return Err(Error::Invalid("output limit"));
        }
        let mut tokens = 0;
        let mut next = self.start;
        for msg in &request.messages {
            if !matches!(
                msg.role.as_str(),
                "user" | "assistant" | "system" | "developer"
            ) {
                return Err(Error::Invalid("role"));
            }
            for c in msg.content.chars() {
                tokens += 1;
                next = c;
            }
        }
        if tokens == 0 {
            return Err(Error::Invalid("empty prompt"));
        }
        let mut output = String::new();
        for _ in 0..limit {
            next = self.transitions.get(&next).copied().unwrap_or(self.start);
            output.push(next);
        }
        let generated = output.chars().count();
        let usage = json!({
            "prompt_tokens":tokens,
            "completion_tokens":generated,
            "total_tokens":tokens+generated,
            "prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},
            "completion_tokens_details":{
                "reasoning_tokens":0,"audio_tokens":0,
                "accepted_prediction_tokens":0,"rejected_prediction_tokens":0
            }
        });
        Ok((output, usage))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    model: String,
    messages: Vec<Message>,
    #[serde(default)]
    stream: bool,
    max_tokens: Option<u32>,
    max_completion_tokens: Option<u32>,
    service_tier: Option<String>,
    stream_options: Option<StreamOptions>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Message {
    role: String,
    content: String,
}

fn authorized(headers: &[httparse::Header<'_>], expected: &str) -> bool {
    let mut auth = headers
        .iter()
        .filter(|h| h.name.eq_ignore_ascii_case("authorization"));
    let provided = auth.next().and_then(|h| h.value.strip_prefix(b"Bearer "));
    auth.next().is_none() && provided.is_some_and(|p| bool::from(p.ct_eq(expected.as_bytes())))
}

fn decode_request(raw: &[u8]) -> Result<Request, Error> {
    let request: Request = serde_json::from_slice(raw)?;
    let json: Value = serde_json::from_slice(raw)?;
    if !json.is_object()
        || !json
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|messages| messages.iter().all(Value::is_object))
        || json
            .get("stream_options")
            .is_some_and(|options| !options.is_object())
    {
        return Err(Error::Invalid("completion shape"));
    }
    Ok(request)
}

enum Operation {
    Chat(Request),
    Models,
}

fn read_request(stream: &mut TcpStream, model: &Model) -> Result<Option<Operation>, Error> {
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut block = Zeroizing::new([0u8; 4096]);
    let mut data = Zeroizing::new(Vec::with_capacity(16_384 + 65_536));
    let mut body = None;
    loop {
        stream.set_read_timeout(Some(
            deadline
                .checked_duration_since(Instant::now())
                .ok_or(Error::Timeout)?,
        ))?;
        let count = stream.read(&mut block[..])?;
        if count == 0 {
            return Err(Error::Unavailable);
        }
        data.extend_from_slice(&block[..count]);
        if body.is_none() {
            let mut headers = [httparse::EMPTY_HEADER; 64];
            let mut parsed = httparse::Request::new(&mut headers);
            if let httparse::Status::Complete(head) =
                parsed.parse(&data).map_err(|_| Error::Invalid("HTTP"))?
            {
                let list = parsed.method == Some("GET") && parsed.path == Some("/v1/models");
                let chat =
                    parsed.method == Some("POST") && parsed.path == Some("/v1/chat/completions");
                if head > 16_384
                    || !(list || chat)
                    || parsed
                        .headers
                        .iter()
                        .any(|h| h.name.eq_ignore_ascii_case("transfer-encoding"))
                {
                    return Err(Error::Invalid("route"));
                }
                if model
                    .token
                    .as_ref()
                    .is_some_and(|expected| !authorized(parsed.headers, expected))
                {
                    return Ok(None);
                }
                let mut lengths = parsed
                    .headers
                    .iter()
                    .filter(|h| h.name.eq_ignore_ascii_case("content-length"));
                if list {
                    if model.token.is_none()
                        || head != data.len()
                        || lengths.next().is_some_and(|h| h.value != b"0")
                        || lengths.next().is_some()
                    {
                        return Err(Error::Invalid("metadata request"));
                    }
                    return Ok(Some(Operation::Models));
                }
                let n = lengths
                    .next()
                    .and_then(|h| std::str::from_utf8(h.value).ok())
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|n| *n <= 65_536)
                    .ok_or(Error::Invalid("size"))?;
                if lengths.next().is_some() {
                    return Err(Error::Invalid("duplicate length"));
                }
                body = Some((head, head + n));
            } else if data.len() > 16_384 {
                return Err(Error::Invalid("headers"));
            }
        }
        if let Some((start, end)) = body {
            if data.len() > end {
                return Err(Error::Invalid("extra data"));
            }
            if data.len() == end {
                return decode_request(&data[start..]).map(|r| Some(Operation::Chat(r)));
            }
        }
    }
}

fn response(input: &Request, model: &Model) -> Result<(&'static str, String), Error> {
    let (output, usage) = model.generate(input)?;
    if input.stream {
        let part = json!({"object":"chat.completion.chunk","model":model.name,"choices":[{"index":0,"delta":{"role":"assistant","content":output},"finish_reason":"length"}]});
        let mut body = format!("data: {part}\n\n");
        if input
            .stream_options
            .as_ref()
            .is_some_and(|opt| opt.include_usage)
        {
            let tail = json!({"object":"chat.completion.chunk","model":model.name,"choices":[],"usage":usage});
            body.push_str("data: ");
            body.push_str(&tail.to_string());
            body.push_str("\n\n");
        }
        body.push_str("data: [DONE]\n\n");
        Ok(("text/event-stream", body))
    } else {
        if input.stream_options.is_some() {
            return Err(Error::Invalid("stream options"));
        }
        Ok(("application/json",json!({"object":"chat.completion","model":model.name,"choices":[{"index":0,"message":{"role":"assistant","content":output},"finish_reason":"length"}],"usage":usage}).to_string()))
    }
}
fn serve(mut stream: TcpStream, model: &Model) -> Result<(), Error> {
    let (status, challenge, kind, body) = match read_request(&mut stream, model).and_then(|req| {
        req.map(|r| match r {
            Operation::Chat(chat) => response(&chat, model),
            Operation::Models => Ok((
                "application/json",
                serde_json::json!({"ready":true,"data":[{"id":model.name}]}).to_string(),
            )),
        })
        .transpose()
    }) {
        Ok(Some((kind, body))) => ("200 OK", "", kind, body),
        Ok(None) => (
            "401 Unauthorized",
            "WWW-Authenticate: Bearer\r\n",
            "application/json",
            r#"{"error":"unauthorized"}"#.to_owned(),
        ),
        Err(_) => (
            "400 Bad Request",
            "",
            "application/json",
            r#"{"error":"invalid_request"}"#.to_owned(),
        ),
    };
    stream.set_write_timeout(Some(Duration::from_secs(1)))?;
    write!(stream,"HTTP/1.1 {status}\r\n{challenge}Content-Type: {kind}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len())?;
    Ok(())
}
fn main() -> Result<(), Error> {
    let model = Model::load()?;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    writeln!(std::io::stdout(), "{}", listener.local_addr()?)?;
    let running = Arc::new(AtomicBool::new(true));
    let signal = Arc::clone(&running);
    thread::Builder::new().spawn(move || {
        let _ = std::io::stdin().read_exact(&mut [0]);
        signal.store(false, Ordering::Release);
    })?;
    while running.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = serve(stream, &model);
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(3));
            }
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(())
}
