//! Launching other programs. Every child process Cranium starts must go
//! through here: on Windows, a process started from a GUI app opens its own
//! console window unless it's created with `CREATE_NO_WINDOW`, which made
//! terminal windows flash up for every background helper command.

use std::ffi::OsStr;

/// Windows `CREATE_NO_WINDOW`.
#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
/// Windows `CREATE_NEW_PROCESS_GROUP`: unaffected by Ctrl-C in our console.
#[cfg(windows)]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

/// A blocking command that never opens a console window.
pub fn command(program: impl AsRef<OsStr>) -> std::process::Command {
    #[allow(unused_mut)]
    let mut c = std::process::Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(CREATE_NO_WINDOW);
    }
    c
}

/// An async command that never opens a console window.
pub fn tokio_command(program: impl AsRef<OsStr>) -> tokio::process::Command {
    #[allow(unused_mut)]
    let mut c = tokio::process::Command::new(program);
    #[cfg(windows)]
    c.creation_flags(CREATE_NO_WINDOW);
    c
}

/// A command that outlives Cranium (servers it starts on demand): no
/// window, and in its own process group so it isn't killed with us.
pub fn detached(program: impl AsRef<OsStr>) -> std::process::Command {
    #[allow(unused_mut)]
    let mut c = std::process::Command::new(program);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        c.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP);
    }
    c
}

// ---------- helpers that must not outlive Cranium ----------
//
// llama-server, mlx and tunnel processes are killed when Cranium stops them
// or exits normally. If Cranium itself is killed (force quit, crash), they
// keep running: holding GPU memory, or a Funnel port the next launch then
// can't take. So each one is written down in `~/.cranium/run/<our pid>.json`
// while it runs, and the next launch stops whatever a dead Cranium left.
//
// A process is identified by its OS-reported start time and program, never
// by its arguments (a tunnel's include its token), so a reused PID is never
// mistaken for one of ours.

use serde::{Deserialize, Serialize};
use std::sync::Mutex;

#[derive(Serialize, Deserialize, Clone)]
struct Entry {
    pid: u32,
    id: String,
}

#[derive(Serialize, Deserialize, Default)]
struct RunFile {
    /// The Cranium process that started these.
    owner: Option<Entry>,
    children: Vec<Entry>,
}

/// Children being tracked; `id` is filled in once it's been read.
static TRACKED: Mutex<Vec<(u32, Option<String>)>> = Mutex::new(Vec::new());
static OWNER: std::sync::OnceLock<Option<Entry>> = std::sync::OnceLock::new();

fn run_dir() -> std::path::PathBuf {
    crate::config::home().join("run")
}

/// "When it started + what it is", as the OS reports it; `None` if it's gone.
fn identity(pid: u32) -> Option<String> {
    #[cfg(unix)]
    {
        let out = command("ps")
            .args(["-o", "lstart=", "-o", "comm=", "-p", &pid.to_string()])
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (out.status.success() && !s.is_empty()).then_some(s)
    }
    #[cfg(windows)]
    {
        let script = format!(
            "$p = Get-Process -Id {pid} -ErrorAction SilentlyContinue; if ($p) {{ $p.Path + '|' + $p.StartTime.ToFileTimeUtc() }}"
        );
        let out = command("powershell")
            .args(["-NoProfile", "-NonInteractive", "-Command", &script])
            .output()
            .ok()?;
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (!s.is_empty()).then_some(s)
    }
}

fn save(list: &[(u32, Option<String>)]) {
    let me = std::process::id();
    let path = run_dir().join(format!("{me}.json"));
    let children: Vec<Entry> = list
        .iter()
        .filter_map(|(pid, id)| Some(Entry { pid: *pid, id: id.clone()? }))
        .collect();
    if children.is_empty() {
        let _ = std::fs::remove_file(&path);
        return;
    }
    let owner = OWNER
        .get_or_init(|| identity(me).map(|id| Entry { pid: me, id }))
        .clone();
    let _ = std::fs::create_dir_all(run_dir());
    if let Ok(json) = serde_json::to_vec_pretty(&RunFile { owner, children }) {
        let _ = std::fs::write(path, json);
    }
}

/// Keeps a child on the list until dropped (when it's stopped normally).
pub struct Tracked(u32);

impl Drop for Tracked {
    fn drop(&mut self) {
        let mut t = TRACKED.lock().unwrap();
        t.retain(|(pid, _)| *pid != self.0);
        save(&t);
    }
}

/// Write down a child that must be stopped if Cranium dies without stopping it.
pub fn track(pid: Option<u32>) -> Option<Tracked> {
    let pid = pid?;
    TRACKED.lock().unwrap().push((pid, None));
    // Reading the identity runs a command; don't hold up the caller.
    std::thread::spawn(move || {
        let Some(id) = identity(pid) else { return };
        let mut t = TRACKED.lock().unwrap();
        if let Some(e) = t.iter_mut().find(|(p, _)| *p == pid) {
            e.1 = Some(id);
            save(&t);
        }
    });
    Some(Tracked(pid))
}

/// Stop helpers left running by a Cranium that's no longer running.
/// Returns how many were stopped.
pub fn reap_leftovers() -> usize {
    reap_in(&run_dir())
}

fn reap_in(run: &std::path::Path) -> usize {
    let Ok(dir) = std::fs::read_dir(run) else {
        return 0;
    };
    let me = std::process::id();
    let mut stopped = 0;
    for f in dir.flatten() {
        let path = f.path();
        if path.extension().is_none_or(|x| x != "json") {
            continue;
        }
        let file: RunFile = std::fs::read(&path)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        // Another Cranium that's still running owns these.
        if let Some(o) = &file.owner
            && o.pid != me
            && identity(o.pid).as_deref() == Some(o.id.as_str())
        {
            continue;
        }
        for c in &file.children {
            if identity(c.pid).as_deref() == Some(c.id.as_str()) {
                tracing::info!("stopping {} (pid {}), left running by an earlier Cranium", c.id, c.pid);
                kill(c.pid, &c.id);
                stopped += 1;
            }
        }
        let _ = std::fs::remove_file(&path);
    }
    stopped
}

fn kill(pid: u32, id: &str) {
    #[cfg(unix)]
    {
        let _ = command("kill").arg(pid.to_string()).status();
        for _ in 0..30 {
            if identity(pid).as_deref() != Some(id) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = command("kill").args(["-9", &pid.to_string()]).status();
    }
    #[cfg(windows)]
    {
        let _ = id;
        let _ = command("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .status();
    }
}

#[cfg(test)]
mod tests {
    /// Guard: nothing outside this module may create processes directly,
    /// or console windows come back on Windows.
    #[test]
    fn all_processes_go_through_this_module() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut offenders = vec![];
        let mut stack = vec![root.join("src"), root.join("app/src-tauri/src")];
        while let Some(dir) = stack.pop() {
            for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("process.rs") {
                    let text = std::fs::read_to_string(&p).unwrap();
                    for (i, line) in text.lines().enumerate() {
                        if line.contains("Command::new(") && !line.trim_start().starts_with("//") {
                            offenders.push(format!(
                                "{}:{}",
                                p.strip_prefix(root).unwrap().display(),
                                i + 1
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            offenders.is_empty(),
            "use crate::process::command()/tokio_command()/detached() instead of Command::new at: {offenders:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn reaps_only_orphaned_children() {
        let home = std::env::temp_dir().join(format!("cranium-reap-{}", std::process::id()));
        std::fs::create_dir_all(home.join("run")).unwrap();
        let mut orphan = super::command("sleep").arg("30").spawn().unwrap();
        let mut other = super::command("sleep").arg("30").spawn().unwrap();
        let id = |p: u32| super::identity(p).unwrap();
        // A dead owner's child, and a live owner's child (we're the live owner here).
        let dead = super::RunFile {
            owner: Some(super::Entry { pid: 999_999, id: "gone".into() }),
            children: vec![super::Entry { pid: orphan.id(), id: id(orphan.id()) }],
        };
        let alive_owner = super::RunFile {
            owner: Some(super::Entry { pid: other.id(), id: id(other.id()) }),
            children: vec![super::Entry { pid: other.id(), id: id(other.id()) }],
        };
        std::fs::write(home.join("run/1.json"), serde_json::to_vec(&dead).unwrap()).unwrap();
        std::fs::write(home.join("run/2.json"), serde_json::to_vec(&alive_owner).unwrap()).unwrap();
        assert_eq!(super::reap_in(&home.join("run")), 1);
        assert!(orphan.wait().is_ok());
        assert!(other.try_wait().unwrap().is_none(), "a running owner's child must be left alone");
        assert!(home.join("run/2.json").exists());
        let _ = other.kill();
        let _ = std::fs::remove_dir_all(&home);
    }
}
