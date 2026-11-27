//! GPU memory. Models are fully offloaded to the GPU, so what limits them is
//! VRAM, not system RAM. We ask llama.cpp itself (`llama-server
//! --list-devices`), which reports every device its backend will use with
//! total and free memory: Metal's usable working set on Apple Silicon, real
//! VRAM on CUDA/Vulkan/ROCm.

use serde::Serialize;
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct Device {
    /// llama.cpp's device id, e.g. `MTL0`, `CUDA0`, `Vulkan1`.
    pub id: String,
    pub name: String,
    pub total: u64,
    pub free: u64,
}

impl Device {
    /// Apple Silicon: the GPU shares system memory.
    pub fn unified(&self) -> bool {
        self.id.starts_with("MTL")
    }
}

/// Parse `llama-server --list-devices` output:
/// `  MTL0: Apple M1 Max (53084 MiB, 53083 MiB free)`.
pub fn parse(out: &str) -> Vec<Device> {
    let mib = |s: &str| -> Option<u64> {
        Some(s.trim().split_whitespace().next()?.parse::<u64>().ok()? << 20)
    };
    out.lines()
        .skip_while(|l| !l.trim_start().starts_with("Available devices"))
        .skip(1)
        .filter_map(|l| {
            let (id, rest) = l.trim().split_once(": ")?;
            let open = rest.rfind('(')?;
            let name = rest[..open].trim().to_string();
            let inner = rest[open + 1..].trim_end_matches(')');
            let (total, free) = inner.split_once(',')?;
            let d = Device {
                id: id.trim().to_string(),
                name,
                total: mib(total)?,
                free: mib(free.trim_end_matches("free"))?,
            };
            // CPU-side backends (BLAS, CPU) report no memory of their own.
            (d.total > 0 && !matches!(d.id.as_str(), "CPU" | "BLAS")).then_some(d)
        })
        .collect()
}

/// Ask llama.cpp which GPUs it will use. `None` if it couldn't be run.
pub fn probe(llama_server: &Path) -> Option<Vec<Device>> {
    let mut child = crate::process::command(llama_server)
        .arg("--list-devices")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .ok()?;
    // Never hang on a broken driver.
    let deadline = std::time::Instant::now() + Duration::from_secs(20);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50))
            }
            _ => {
                let _ = child.kill();
                return None;
            }
        }
    }
    let out = child.wait_with_output().ok()?;
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    text.contains("Available devices").then(|| parse(&text))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_devices() {
        let mac = "load_backend: loaded ...\nAvailable devices:\n  MTL0: Apple M1 Max (53084 MiB, 53083 MiB free)\n  BLAS: Accelerate (0 MiB, 0 MiB free)\n";
        let d = parse(mac);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].id, "MTL0");
        assert_eq!(d[0].name, "Apple M1 Max");
        assert_eq!(d[0].total, 53084 << 20);
        assert!(d[0].unified());

        let cuda = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 4090 (24076 MiB, 22811 MiB free)\n  CUDA1: NVIDIA GeForce RTX 3090 (24253 MiB, 23960 MiB free)\n";
        let d = parse(cuda);
        assert_eq!(d.len(), 2);
        assert_eq!(d[1].free, 23960 << 20);
        assert!(!d[0].unified());

        assert!(parse("Available devices:\n").is_empty());
    }
}
