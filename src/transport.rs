//! Bounded local HTTP with strict framing and a fixed deadline.

use crate::{Error, Manifest};
use std::{
    io::{Read, Write},
    net::{SocketAddr, TcpStream},
    time::{Duration, Instant},
};

pub(crate) fn exchange(
    addr: SocketAddr,
    request: &[u8],
    expected: u16,
    limit: usize,
    deadline: Instant,
    required: &[(&str, &str)],
) -> Result<Vec<u8>, Error> {
    let remaining = || {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|v| !v.is_zero())
            .ok_or(Error::Timeout)
    };
    let mut stream = TcpStream::connect_timeout(&addr, remaining()?)?;
    stream.set_write_timeout(Some(remaining()?))?;
    stream.write_all(request)?;
    let mut data = Vec::new();
    let mut chunk = [0; 8192];
    let mut expected_end = None;
    loop {
        stream.set_read_timeout(Some(remaining()?))?;
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Err(Error::Unavailable);
        }
        data.extend_from_slice(&chunk[..n]);
        if expected_end.is_none() {
            let mut headers = [httparse::EMPTY_HEADER; 64];
            let mut res = httparse::Response::new(&mut headers);
            if let httparse::Status::Complete(head) =
                res.parse(&data).map_err(|_| Error::Unavailable)?
            {
                if res.code != Some(expected)
                    || head > 16384
                    || res
                        .headers
                        .iter()
                        .any(|h| h.name.eq_ignore_ascii_case("transfer-encoding"))
                {
                    return Err(Error::Unavailable);
                }
                let header = |name: &str| {
                    let mut hits = res
                        .headers
                        .iter()
                        .filter(|h| h.name.eq_ignore_ascii_case(name));
                    let val = hits
                        .next()
                        .and_then(|h| std::str::from_utf8(h.value).ok())?;
                    hits.next().is_none().then_some(val)
                };
                if !required.iter().all(|(k, v)| header(k) == Some(*v)) {
                    return Err(Error::Integrity);
                }
                let size = header("content-length")
                    .and_then(|n| n.parse::<usize>().ok())
                    .filter(|n| *n <= limit)
                    .ok_or(Error::Unavailable)?;
                expected_end = Some((head, head + size));
            } else if data.len() > 16384 {
                return Err(Error::Unavailable);
            }
        }
        if let Some((head, end)) = expected_end {
            if data.len() > end {
                return Err(Error::Unavailable);
            }
            if data.len() == end {
                return Ok(data.split_off(head));
            }
        }
    }
}

pub(crate) fn download(
    addr: SocketAddr,
    m: &Manifest,
    offset: u64,
    buf: &mut [u8],
) -> Result<(), Error> {
    let end = offset + buf.len() as u64 - 1;
    let etag = format!("\"{}\"", m.sha256);
    let req=format!("GET /artifacts/{} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nRange: bytes={offset}-{end}\r\nIf-Match: {etag}\r\n\r\n",m.sha256);
    let range = format!("bytes {offset}-{end}/{}", m.bytes);
    let body = exchange(
        addr,
        req.as_bytes(),
        206,
        buf.len(),
        Instant::now() + Duration::from_secs(5),
        &[("etag", &etag), ("content-range", &range)],
    )?;
    if body.len() != buf.len() {
        return Err(Error::Integrity);
    }
    buf.copy_from_slice(&body);
    Ok(())
}

/// Apply a verified mapping to a dedicated loopback Router. The supervisor owns the route
/// exclusively and must fence the generation and price before requesting publication.
/// # Errors
/// Refuses remote targets, invalid names, mismatched replies, timeouts and failed updates.
pub fn update_route(
    addr: SocketAddr,
    token: [u8; 32],
    model: &str,
    channel: &str,
    listed: bool,
) -> Result<(), Error> {
    use serde_json::{json, Value};
    use zeroize::Zeroizing;
    if !addr.ip().is_loopback()
        || addr.port() == 0
        || !crate::model::label(model)
        || !crate::model::label(channel)
    {
        return Err(Error::Invalid("route"));
    }
    let body = json!({"model":model,"channel":channel,"max_output_tokens":1024,
                    "status":if listed {"listed"}else{"delisted"}});
    let encoded = serde_json::to_vec(&body)?;
    let credential = Zeroizing::new(hex::encode(token));
    let mut request=Zeroizing::new(format!("POST /admin/v1/catalog HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",credential.as_str(),encoded.len()).into_bytes());
    request.extend_from_slice(&encoded);
    let response = exchange(
        addr,
        &request,
        200,
        4096,
        Instant::now() + Duration::from_secs(3),
        &[],
    )?;
    let mut received: Value = serde_json::from_slice(&response)?;
    if received
        .as_object_mut()
        .and_then(|o| o.remove("updated_at"))
        .and_then(|n| n.as_u64())
        .is_none_or(|at| at == 0)
        || received != body
    {
        return Err(Error::Conflict);
    }
    Ok(())
}
