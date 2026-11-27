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
}
