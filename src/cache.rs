//! Tenant-local immutable artifacts with independently checked resume points.

use crate::{
    model::{hash, label, BLOCK},
    Error, Manifest,
};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

pub(crate) fn private_dir(path: &Path) -> Result<(), Error> {
    if !path.try_exists()? {
        let mut dir = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            dir.mode(0o700);
        }
        dir.recursive(true).create(path)?;
    }
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_dir() {
        return Err(Error::Invalid("cache directory"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o022 != 0 {
            return Err(Error::Invalid("writable cache directory"));
        }
    }
    Ok(())
}

pub(crate) fn regular(path: &Path) -> Result<bool, Error> {
    match fs::symlink_metadata(path) {
        Ok(m) if m.is_file() => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if m.nlink() != 1 {
                    return Err(Error::Invalid("linked cache file"));
                }
            }
            Ok(true)
        }
        Ok(_) => Err(Error::Invalid("irregular cache file")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e.into()),
    }
}

pub(crate) fn writable(path: &Path) -> Result<File, Error> {
    regular(path)?;
    let mut op = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        op.mode(0o600);
    }
    Ok(op
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(path)?)
}

pub(crate) struct Held(File);

impl Drop for Held {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

pub(crate) fn exclusive(path: &Path) -> Result<Held, Error> {
    let lock = writable(path)?;
    lock.try_lock().map_err(|e| match e {
        fs::TryLockError::WouldBlock => Error::Busy,
        fs::TryLockError::Error(err) => Error::Io(err),
    })?;
    Ok(Held(lock))
}

fn checked(path: &Path, m: &Manifest) -> Result<(), Error> {
    if !regular(path)? || fs::metadata(path)?.len() != m.bytes {
        return Err(Error::Integrity);
    }
    let copy = Manifest::from_reader(&m.model, &m.version, &m.source, File::open(path)?)?;
    if &copy != m {
        return Err(Error::Integrity);
    }
    Ok(())
}

/// The model file remains leased until this handle drops.
pub struct Artifact {
    tenant: String,
    path: PathBuf,
    manifest: Manifest,
    _lease: Held,
}

impl Artifact {
    /// Tenant owning this lease.
    #[must_use]
    pub fn tenant(&self) -> &str {
        &self.tenant
    }
    /// Read-only deployment path under the trusted cache root.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
    /// The exact version and publisher of the admitted model.
    #[must_use]
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }
    /// Revalidate all blocks and the full digest before loading.
    /// # Errors
    /// Refuses missing, changed or damaged content.
    pub fn verify(&self) -> Result<(), Error> {
        checked(&self.path, &self.manifest)
    }
}

/// The service account must control this root and its ancestors.
#[derive(Clone)]
pub struct Cache(PathBuf);
impl Cache {
    /// Open a dedicated cache root.
    /// # Errors
    /// Rejects unsafe roots and inaccessible files.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        private_dir(path.as_ref())?;
        Ok(Self(path.as_ref().canonicalize()?))
    }
    fn slot(&self, tenant: &str, m: &Manifest) -> Result<PathBuf, Error> {
        m.validate()?;
        if !label(tenant) {
            return Err(Error::Invalid("tenant"));
        }
        let dir = self.0.join(hash(tenant.as_bytes())).join(&m.sha256);
        private_dir(dir.parent().ok_or(Error::Invalid("cache path"))?)?;
        private_dir(&dir)?;
        Ok(dir)
    }
    /// Lease a local file using a separately approved manifest.
    /// # Errors
    /// Rejects incomplete, oversized, linked or incorrectly hashed sources.
    pub fn acquire_file(
        &self,
        tenant: &str,
        m: &Manifest,
        path: impl AsRef<Path>,
    ) -> Result<Artifact, Error> {
        let mut file = None;
        self.acquire(tenant, m, |offset, buf| {
            if file.is_none() {
                let source = path.as_ref();
                if !regular(source)? || fs::metadata(source)?.len() != m.bytes {
                    return Err(Error::Integrity);
                }
                file = Some(File::open(source)?);
            }
            let f = file.as_mut().ok_or(Error::Integrity)?;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(buf)?;
            Ok(())
        })
    }
    /// Download from an approved loopback mirror serving /artifacts/{sha256} with a strong digest `ETag`.
    /// # Errors
    /// Rejects non-loopback destinations, incorrect ranges, revisions, hashes and unavailable sources.
    pub fn acquire_local_http(
        &self,
        tenant: &str,
        m: &Manifest,
        addr: std::net::SocketAddr,
    ) -> Result<Artifact, Error> {
        if !addr.ip().is_loopback() {
            return Err(Error::Invalid("mirror"));
        }
        self.acquire(tenant, m, |offset, buf| {
            crate::transport::download(addr, m, offset, buf)
        })
    }
    /// Read ranges from a trusted adapter, resuming only verified blocks of the same manifest.
    /// # Errors
    /// Rejects inconsistent data and propagates adapter or filesystem errors.
    pub fn acquire(
        &self,
        tenant: &str,
        m: &Manifest,
        mut read: impl FnMut(u64, &mut [u8]) -> Result<(), Error>,
    ) -> Result<Artifact, Error> {
        let dir = self.slot(tenant, m)?;
        let writer = writable(&dir.join("writer"))?;
        writer.lock()?;
        let _writer = Held(writer);
        let lease_path = dir.join("lease");
        let path = dir.join("artifact");
        if regular(&path)? {
            checked(&path, m)?;
        } else {
            let _exclusive = exclusive(&lease_path)?;
            let part = dir.join(hash(&serde_json::to_vec(m)?) + ".part");
            fill(&part, m, &mut read)?;
            checked(&part, m)?;
            fs::rename(part, &path)?;
            #[cfg(unix)]
            File::open(&dir)?.sync_all()?;
        }
        let lease = writable(&lease_path)?;
        lease.lock_shared()?;
        Ok(Artifact {
            tenant: tenant.to_owned(),
            path,
            manifest: m.clone(),
            _lease: Held(lease),
        })
    }
    /// Hold the worker fence during eviction, including after a controller exit.
    ///
    /// # Errors
    /// Returns busy while a worker owns the fence or the artifact is leased.
    pub fn evict_fenced(&self, tenant: &str, m: &Manifest, fence: &Path) -> Result<bool, Error> {
        let _worker = exclusive(fence)?;
        self.evict(tenant, m)
    }

    /// Remove an unused file without invalidating a live model.
    /// # Errors
    /// Fails when a reader holds a lease or when storage rejects the operation.
    pub fn evict(&self, tenant: &str, m: &Manifest) -> Result<bool, Error> {
        let dir = self.slot(tenant, m)?;
        let _writer = exclusive(&dir.join("writer"))?;
        let _lease = exclusive(&dir.join("lease"))?;
        let path = dir.join("artifact");
        if !regular(&path)? {
            return Ok(false);
        }
        fs::remove_file(path)?;
        Ok(true)
    }
}

fn fill(
    part: &Path,
    m: &Manifest,
    read: &mut impl FnMut(u64, &mut [u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut file = writable(part)?;
    let mut left = m.bytes;
    let mut offset = 0;
    let mut existing = file.metadata()?.len();
    let mut buf = vec![0; BLOCK];
    for chunk in &m.blocks {
        let n = usize::try_from(left.min(BLOCK as u64)).map_err(|_| Error::Integrity)?;
        let end = offset + n as u64;
        let bytes = &mut buf[..n];
        if end <= existing {
            file.read_exact(bytes)?;
        }
        if end > existing || hash(bytes) != *chunk {
            existing = offset;
            file.set_len(offset)?;
            file.seek(SeekFrom::Start(offset))?;
            read(offset, bytes)?;
            if hash(bytes) != *chunk {
                return Err(Error::Integrity);
            }
            file.write_all(bytes)?;
            file.sync_data()?;
        }
        left -= n as u64;
        offset = end;
    }
    file.set_len(m.bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod recovery_tests {
    use super::*;
    #[test]
    fn stale_tail_and_single_corrupt_block_are_replaced_at_the_exact_offset() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("bc-unit-fill-{}-{stamp}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let file = root.join("part");
        let data = vec![0xAB; BLOCK + 3];
        let manifest = Manifest::new("m", "v", "store", &data).unwrap();
        let mut f = writable(&file).unwrap();
        f.write_all(&data[..BLOCK]).unwrap();
        f.write_all(b"bad_and_extra").unwrap();
        drop(f);
        let mut offsets = Vec::new();
        fill(&file, &manifest, &mut |pos, buf| {
            offsets.push((pos, buf.len()));
            buf.copy_from_slice(&data[usize::try_from(pos).unwrap()..]);
            Ok(())
        })
        .unwrap();
        assert_eq!(offsets, vec![(BLOCK as u64, 3)]);
        assert_eq!(fs::read(&file).unwrap(), data);
        fill(&file, &manifest, &mut |_, _| {
            panic!("verified block was fetched twice")
        })
        .unwrap();
        checked(&file, &manifest).unwrap();
        fs::remove_dir_all(root).unwrap();
    }
}
