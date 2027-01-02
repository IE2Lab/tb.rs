// Stub crate for CPU-only builds without the sibling qc.rs repository.
use std::io;
use std::path::{Path, PathBuf};

pub fn prepare<F>(_name: &str, _native_pack: bool, _generate: F) -> io::Result<PathBuf>
where
    F: FnOnce(&Path) -> io::Result<()>,
{
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "atomli-shader-build stub: WebGPU shader builds require the full qc.rs repository",
    ))
}

pub fn export(_out: &Path, _env_key: &str, _files: &[&str]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "atomli-shader-build stub: WebGPU shader builds require the full qc.rs repository",
    ))
}
