//! Supervised engines with real completion probes on loopback.

use crate::{transport::exchange, Artifact, Error, Precision};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, SocketAddr, TcpListener},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};
use zeroize::Zeroizing;

fn reported_addr(child: &mut Child, deadline: Instant) -> Result<SocketAddr, Error> {
    let out = child.stdout.take().ok_or(Error::Unavailable)?;
    let (tx, rx) = mpsc::sync_channel(1);
    thread::Builder::new().spawn(move || {
        let mut line = String::new();
        let response = BufReader::new(out.take(128))
            .read_line(&mut line)
            .ok()
            .and_then(|_| line.trim().parse::<SocketAddr>().ok());
        let _ = tx.send(response);
    })?;
    let wait = deadline.saturating_duration_since(Instant::now());
    let reported = rx.recv_timeout(wait).map_err(|_| Error::Timeout)?;
    reported
        .filter(|a| a.ip() == Ipv4Addr::LOCALHOST && a.port() != 0)
        .ok_or(Error::Unavailable)
}

fn complete(
    addr: SocketAddr,
    model: &str,
    prompt: &str,
    limit: u32,
    authorization: &str,
    deadline: Instant,
) -> Result<String, Error> {
    if prompt.is_empty() || prompt.len() > 8192 || !(1..=1024).contains(&limit) {
        return Err(Error::Invalid("prompt or output limit"));
    }
    let body=json!({"model":model,"messages":[{"role":"user","content":prompt}],"stream":false,"max_tokens":limit}).to_string();
    let request=Zeroizing::new(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n{authorization}Connection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",body.len()));
    let payload = exchange(addr, request.as_bytes(), 200, 1024 * 1024, deadline, &[])?;
    let parsed: Value = serde_json::from_slice(&payload)?;
    let usage = &parsed["usage"];
    let input = usage["prompt_tokens"]
        .as_u64()
        .filter(|p| *p > 0)
        .ok_or(Error::Unavailable)?;
    let generated = usage["completion_tokens"]
        .as_u64()
        .filter(|n| (1..=u64::from(limit)).contains(n))
        .ok_or(Error::Unavailable)?;
    let total = input.checked_add(generated).ok_or(Error::Unavailable)?;
    if parsed["model"] != model || usage["total_tokens"].as_u64() != Some(total) {
        return Err(Error::Unavailable);
    }
    parsed
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .ok_or(Error::Unavailable)
}

/// Optional, operator-provided CPU adapter for bounded UTF-8 character prediction.
pub struct SklearnWorker<'a> {
    /// Absolute path to an isolated Python interpreter with scikit-learn installed.
    pub python: &'a Path,
    /// Operator-approved path to the authenticated worker script.
    pub adapter: &'a Path,
    /// Requested scikit-learn release. The child verifies the installed version.
    pub version: &'a str,
    /// Precision of the input feature matrix.
    pub precision: Precision,
}

/// A single child owned by this process. Dropping the handle terminates the child.
pub struct Engine {
    process: Child,
    addr: SocketAddr,
    artifact: Option<Artifact>,
    local: bool,
    authorization: Zeroizing<String>,
}

impl Engine {
    /// Launch without authentication only in an isolated, trusted native test.
    /// # Errors
    /// Rejects corrupt files, failed starts, mismatched model IDs and expired readiness deadlines.
    pub fn start(
        executable: impl AsRef<Path>,
        artifact: Artifact,
        timeout: Duration,
    ) -> Result<Self, Error> {
        Self::launch(
            executable.as_ref(),
            artifact,
            None,
            timeout,
            None,
            None,
            Stdio::null(),
        )
    }

    /// Launch the CPU worker with a private 32-byte key provided through its stdin pipe.
    /// Authenticated probes and the gateway both use the lowercase hexadecimal bearer token.
    /// # Errors
    /// Rejects corrupt artifacts, unavailable workers and failed authenticated readiness probes.
    pub fn start_authenticated(
        executable: impl AsRef<Path>,
        artifact: Artifact,
        timeout: Duration,
        key: [u8; 32],
    ) -> Result<Self, Error> {
        Self::launch(
            executable.as_ref(),
            artifact,
            None,
            timeout,
            Some(Zeroizing::new(key)),
            None,
            Stdio::null(),
        )
    }
    /// Launch a trusted local llama.cpp server for a verified GGUF and a reserved port.
    /// # Errors
    /// Fails on busy ports, invalid artifacts, unsuccessful readiness checks or timeouts.
    pub fn start_llama(
        executable: impl AsRef<Path>,
        artifact: Artifact,
        port: u16,
        timeout: Duration,
    ) -> Result<Self, Error> {
        if port == 0 {
            return Err(Error::Invalid("port"));
        }
        let mut magic = [0; 4];
        std::fs::File::open(artifact.path())?.read_exact(&mut magic)?;
        if &magic != b"GGUF" {
            return Err(Error::Invalid("GGUF"));
        }
        Self::launch(
            executable.as_ref(),
            artifact,
            Some(port),
            timeout,
            None,
            None,
            Stdio::null(),
        )
    }

    /// Run the optional scikit-learn predictor through the same authenticated protocol.
    /// The deployment operator controls both paths. Only FP32 input features are supported.
    /// # Errors
    /// Rejects incompatible versions, unsupported precision or corpus size, and failed probes.
    pub fn start_sklearn(
        worker: &SklearnWorker<'_>,
        artifact: Artifact,
        timeout: Duration,
        key: [u8; 32],
    ) -> Result<Self, Error> {
        if worker.version != "1.8.0"
            || worker.precision != Precision::Fp32
            || !(3..=65_536).contains(&artifact.manifest().size())
        {
            return Err(Error::Incompatible);
        }
        Self::launch(
            worker.python,
            artifact,
            None,
            timeout,
            Some(Zeroizing::new(key)),
            Some(worker.adapter),
            Stdio::null(),
        )
    }

    /// Launch the trusted built-in worker with a Linux open-file-description lock on stderr.
    /// The child inherits this descriptor across exec, before its first instruction. Its lifetime
    /// therefore fences recovery even if the parent disappears before receiving the endpoint.
    /// The worker must keep stderr open and the private directory must never be replaced.
    /// # Errors
    /// Returns busy if a prior worker owns the fence and propagates startup failures.
    #[cfg(target_os = "linux")]
    pub fn start_fenced(
        executable: impl AsRef<Path>,
        artifact: Artifact,
        timeout: Duration,
        key: [u8; 32],
        fence: &Path,
    ) -> Result<Self, Error> {
        let file = crate::cache::writable(fence)?;
        file.try_lock().map_err(|_| Error::Busy)?;
        file.set_len(0)?;
        Self::launch(
            executable.as_ref(),
            artifact,
            None,
            timeout,
            Some(Zeroizing::new(key)),
            None,
            Stdio::from(file),
        )
    }

    /// Confirm no fenced worker holds this file. The caller must already own the controller
    /// lock preventing concurrent launches. No PID lookup or endpoint guess is involved.
    /// # Errors
    /// Unknown ownership and live workers block recovery.
    #[cfg(target_os = "linux")]
    pub fn confirm_exit(fence: &Path) -> Result<(), Error> {
        drop(crate::cache::exclusive(fence)?);
        Ok(())
    }

    fn launch(
        executable: &Path,
        artifact: Artifact,
        port: Option<u16>,
        timeout: Duration,
        key: Option<Zeroizing<[u8; 32]>>,
        adapter: Option<&Path>,
        diagnostics: Stdio,
    ) -> Result<Self, Error> {
        if timeout.is_zero() || timeout > Duration::from_secs(3600) {
            return Err(Error::Invalid("deadline"));
        }
        artifact.verify()?;
        let deadline = Instant::now() + timeout;
        let executable = if adapter.is_some() {
            if !executable.is_absolute() {
                return Err(Error::Invalid("absolute Python path"));
            }
            executable.to_path_buf()
        } else {
            executable.canonicalize()?
        };
        let mut cmd = Command::new(executable);
        cmd.env_clear().stdin(Stdio::piped()).stderr(diagnostics);
        if let Some(script) = adapter {
            cmd.args(["-I", "-B"])
                .arg(script.canonicalize()?)
                .env("OMP_NUM_THREADS", "1")
                .env("OPENBLAS_NUM_THREADS", "1");
        }
        let mut addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port.unwrap_or_default()));
        let model = artifact.manifest().model();
        if port.is_some() {
            drop(TcpListener::bind(addr)?);
            cmd.arg("--model")
                .arg(artifact.path())
                .args([
                    "--alias",
                    model,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    &addr.port().to_string(),
                ])
                .stdout(Stdio::null());
        } else {
            cmd.arg(artifact.path())
                .arg(model)
                .arg(artifact.manifest().sha256())
                .arg(if key.is_some() {
                    "--auth-stdin"
                } else {
                    "--local-test"
                })
                .stdout(Stdio::piped());
        }
        let mut authorization = Zeroizing::new(String::new());
        let mut child = cmd.spawn()?;
        let boot = (|| {
            if let Some(secret) = key {
                child
                    .stdin
                    .as_mut()
                    .ok_or(Error::Unavailable)?
                    .write_all(&secret[..])?;
                let token = Zeroizing::new(hex::encode(&secret[..]));
                *authorization = format!("Authorization: Bearer {}\r\n", token.as_str());
            }
            if port.is_none() {
                addr = reported_addr(&mut child, deadline)?;
            }
            while Instant::now() < deadline {
                if child.try_wait()?.is_some() {
                    return Err(Error::Unavailable);
                }
                if complete(addr, model, "ready", 1, &authorization, deadline).is_ok()
                    && child.try_wait()?.is_none()
                {
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(Error::Timeout)
        })();
        if let Err(e) = boot {
            let _ = child.kill();
            child.wait()?;
            return Err(e);
        }
        Ok(Self {
            process: child,
            addr,
            artifact: Some(artifact),
            local: port.is_none(),
            authorization,
        })
    }

    /// Re-probe an authenticated local endpoint after a potentially slow Router rebind.
    /// The endpoint and key must both come from the owning controller.
    /// # Errors
    /// Rejects nonlocal addresses and unexpected models, usage, responses or deadlines.
    pub fn probe_authenticated(addr: SocketAddr, model: &str, key: [u8; 32]) -> Result<(), Error> {
        if addr.ip() != Ipv4Addr::LOCALHOST || addr.port() == 0 || !crate::model::label(model) {
            return Err(Error::Invalid("probe"));
        }
        let token = Zeroizing::new(hex::encode(key));
        let header = Zeroizing::new(format!("Authorization: Bearer {}\r\n", token.as_str()));
        complete(
            addr,
            model,
            "ready",
            1,
            &header,
            Instant::now() + Duration::from_secs(2),
        )
        .map(drop)
    }

    /// Local endpoint of the launched worker.
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
    /// Return the currently leased version.
    #[must_use]
    pub fn manifest(&self) -> Option<&crate::Manifest> {
        self.artifact.as_ref().map(Artifact::manifest)
    }

    pub(crate) fn tenant(&self) -> Option<&str> {
        self.artifact.as_ref().map(Artifact::tenant)
    }

    /// Check child liveness without sending an inference request.
    /// # Errors
    /// Fails if the OS cannot observe this child.
    pub fn alive(&mut self) -> Result<bool, Error> {
        Ok(self.artifact.is_some() && self.process.try_wait()?.is_none())
    }

    /// Check model readiness using a single-token completion.
    /// # Errors
    /// Fails if the worker exited or the endpoint does not serve the expected model.
    pub fn ready(&mut self) -> Result<(), Error> {
        self.ask("ready", 1).map(drop)
    }

    /// Make a bounded nonstreaming request to the local process.
    /// # Errors
    /// Rejects invalid prompts, inconsistent usage, stale or unavailable services.
    pub fn ask(&mut self, prompt: &str, limit: u32) -> Result<String, Error> {
        if !self.alive()? {
            return Err(Error::Unavailable);
        }
        let model = self.manifest().ok_or(Error::Unavailable)?.model();
        let output = complete(
            self.addr,
            model,
            prompt,
            limit,
            &self.authorization,
            Instant::now() + Duration::from_secs(5),
        )?;
        if !self.alive()? {
            return Err(Error::Unavailable);
        }
        Ok(output)
    }

    /// Close the admission pipe, wait for in-flight work, and reap only this owned child.
    /// # Errors
    /// Propagates errors observing or reaping the child.
    pub fn stop(&mut self) -> Result<(), Error> {
        drop(self.process.stdin.take());
        let deadline = Instant::now() + Duration::from_secs(4);
        while self.local && self.process.try_wait()?.is_none() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        if self.process.try_wait()?.is_none() {
            self.process.kill()?;
        }
        self.process.wait()?;
        self.artifact = None;
        self.authorization = Zeroizing::new(String::new());
        Ok(())
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::complete;
    use serde_json::json;
    use std::{
        io::{Read, Write},
        net::TcpListener,
        thread,
        time::{Duration, Instant},
    };

    #[test]
    fn listening_socket_is_not_readiness() {
        for (id, total) in [("different", 2), ("wanted", 1)] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let handle = thread::spawn(move || {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0; 2048];
                let _ = s.read(&mut buf).unwrap();
                let body=json!({"model":id,"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":total},"choices":[{"message":{"content":"data"}}]}).to_string();
                write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
            });
            assert!(complete(
                addr,
                "wanted",
                "x",
                1,
                "",
                Instant::now() + Duration::from_secs(3)
            )
            .is_err());
            handle.join().unwrap();
        }
    }
}

#[cfg(test)]
mod input_bounds {
    use super::*;
    #[test]
    fn invalid_prompts_and_limits_fail_before_engine_contact() {
        let addr = SocketAddr::from(([127, 0, 0, 1], 0));
        let long = "中".repeat(2731);
        for (prompt, limit) in [("", 1), (long.as_str(), 1), ("x", 0), ("x", 1025)] {
            assert!(matches!(
                complete(addr, "model", prompt, limit, "", Instant::now()),
                Err(Error::Invalid(_))
            ));
        }
    }
}
