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

/// Each process's GPU memory as (in VRAM, in shared system memory), from
/// Windows' performance counters. When VRAM runs short, the Windows driver
/// evicts part of a process's GPU memory or moves it to system RAM, and the
/// GPU then works over PCIe: prompt processing slows to a crawl and looks
/// frozen. `None` elsewhere.
pub fn process_memory() -> Option<std::collections::HashMap<u32, (u64, u64)>> {
    #[cfg(windows)]
    {
        let script = "(Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage','\\GPU Process Memory(*)\\Shared Usage' \
                      -ErrorAction SilentlyContinue).CounterSamples | ForEach-Object { \
                      $_.InstanceName + ' ' + $_.Path.Split('\\')[-1].Substring(0, 1) + ' ' + [int64]$_.CookedValue }";
        let out = crate::process::command("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .output()
            .ok()?;
        Some(parse_process_memory(&String::from_utf8_lossy(&out.stdout)))
    }
    #[cfg(not(windows))]
    None
}

/// `pid_1234_luid_0x..._phys_0 d|s <bytes>` lines (dedicated / shared),
/// summed per process over adapters.
fn parse_process_memory(text: &str) -> std::collections::HashMap<u32, (u64, u64)> {
    let mut m: std::collections::HashMap<u32, (u64, u64)> = std::collections::HashMap::new();
    for line in text.lines() {
        let mut it = line.split_whitespace();
        let (Some(inst), Some(kind), Some(n)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let Some(pid) = inst
            .strip_prefix("pid_")
            .and_then(|r| r.split('_').next())
            .and_then(|p| p.parse().ok())
        else {
            continue;
        };
        let n = n.parse::<u64>().unwrap_or(0);
        let e = m.entry(pid).or_default();
        match kind {
            "d" => e.0 += n,
            "s" => e.1 += n,
            _ => {}
        }
    }
    m
}

/// PCIe traffic (receive + transmit, MB/s) summed over NVIDIA GPUs, from a
/// one-second `nvidia-smi dmon` sample. A model that fits in VRAM moves
/// almost nothing over PCIe while it works; gigabytes a second means the
/// driver is shuffling its memory in and out of VRAM. `None` without nvidia-smi.
pub fn pcie_mbps() -> Option<u64> {
    let bin = crate::config::which("nvidia-smi")?;
    let out = crate::process::command(bin)
        .args(["dmon", "-s", "t", "-c", "1"])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| parse_dmon(&String::from_utf8_lossy(&out.stdout)))
        .flatten()
}

/// `# gpu rxpci txpci` header, then `0 4210 10076` rows.
fn parse_dmon(text: &str) -> Option<u64> {
    let header = text.lines().find(|l| l.starts_with("# gpu") || l.starts_with("#gpu"))?;
    let cols: Vec<&str> = header.trim_start_matches('#').split_whitespace().collect();
    let rx = cols.iter().position(|c| *c == "rxpci")?;
    let tx = cols.iter().position(|c| *c == "txpci")?;
    let mut total = 0;
    let mut rows = 0;
    for l in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = l.split_whitespace().collect();
        let n = |i: usize| f.get(i).and_then(|v| v.parse::<u64>().ok());
        if let (Some(r), Some(t)) = (n(rx), n(tx)) {
            total += r + t;
            rows += 1;
        }
    }
    (rows > 0).then_some(total)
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
    #[test]
    fn shared_counters() {
        let m = super::parse_process_memory(
            "pid_42_luid_0x00000000_0x000146f6_phys_0 d 20000000000\n\
             pid_42_luid_0x00000000_0x000146f6_phys_0 s 838860800\n\
             pid_42_luid_0x00000000_0x00015ba3_phys_0 s 1048576\n\
             pid_7_luid_0x0_0x1_phys_0 d 0\n",
        );
        assert_eq!(m[&42], (20000000000, 838860800 + 1048576));
        assert_eq!(m[&7], (0, 0));
        let d = "# gpu     sm    mem    enc    dec    jpg    ofa  rxpci  txpci \n\
                 # Idx      %      %      %      %      %      %   MB/s   MB/s \n\
                 \x20   0    100      4      0      0      0      0   4210  10076 \n";
        assert_eq!(super::parse_dmon(d), Some(14286));
        let t = "# gpu  rxpci  txpci \n# Idx   MB/s   MB/s \n    0      3      1 \n    1      -      - \n";
        assert_eq!(super::parse_dmon(t), Some(4));
    }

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
