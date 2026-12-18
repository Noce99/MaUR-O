//! The secrets `mauro`'s downloads need, the access tokens of the services
//! they ask: `config/secrets.toml`, never in git.
//!
//! A table per service and a key per secret:
//!
//! ```toml
//! [mapillary]
//! access_token = "MLY|…"
//! ```
//!
//! Which file: the one `$MAURO_SECRETS` names, else `config/secrets.toml` in
//! the source tree this binary was built from, as [`crate::defaults`] finds
//! `config/defaults.toml` (so on a cluster it is found through the shared
//! home too). `.gitignore` keeps it out of the repository, and it is written
//! readable by its owner alone.
//!
//! A secret is never a command-line argument: a command line shows in `ps`,
//! and the terminal interface's jobs keep theirs in their folders. Each
//! subcommand reads the secret it needs itself, here, and the interface only
//! writes this file ([`set`]). An environment variable (for Mapillary's
//! token, `$MAPILLARY_ACCESS_TOKEN`) comes before the file.

use std::path::{Path, PathBuf};

use toml_edit::{value, DocumentMut, Item, Table};

/// The environment variable naming a secrets file to use instead.
pub const ENV: &str = "MAURO_SECRETS";

/// The environment variable a Mapillary token may be given in.
pub const MAPILLARY_ENV: &str = "MAPILLARY_ACCESS_TOKEN";

/// The file's table, and key, of the Mapillary token.
pub const MAPILLARY: (&str, &str) = ("mapillary", "access_token");

/// The secrets file, where there can be one: `$MAURO_SECRETS`, else
/// `config/secrets.toml` in the source tree, where that tree is still there.
pub fn file() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os(ENV).filter(|p| !p.is_empty()) {
        return Some(PathBuf::from(path));
    }
    let config = Path::new(env!("CARGO_MANIFEST_DIR")).join("config");
    config.is_dir().then(|| config.join("secrets.toml"))
}

/// Where Mapillary's token comes from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    /// `$MAPILLARY_ACCESS_TOKEN`.
    Environment,
    /// The secrets file.
    File(PathBuf),
}

/// The Mapillary token, and where it came from: `$MAPILLARY_ACCESS_TOKEN`,
/// else the secrets file. `None` where neither has one.
pub fn mapillary_token() -> Option<(String, Source)> {
    if let Some(token) = std::env::var(MAPILLARY_ENV)
        .ok()
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
    {
        return Some((token, Source::Environment));
    }
    let path = file()?;
    let (table, key) = MAPILLARY;
    get(&path, table, key).map(|token| (token, Source::File(path)))
}

/// Secret `key` of table `table` in the file at `path`; `None` where the
/// file, the table or the key is not there, or holds nothing.
pub fn get(path: &Path, table: &str, key: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let document: DocumentMut = text.parse().ok()?;
    document
        .get(table)?
        .get(key)?
        .as_str()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Puts `secret` as `key` of table `table` into the file at `path`, made
/// where it is not there, everything else in it kept, comments included.
/// Written through a temporary file, readable by its owner alone.
pub fn set(path: &Path, table: &str, key: &str, secret: &str) -> Result<(), String> {
    let secret = secret.trim();
    if secret.is_empty() {
        return Err("there is no secret to save".into());
    }
    let mut document: DocumentMut = match std::fs::read_to_string(path) {
        Ok(text) => text
            .parse()
            .map_err(|e| format!("{} is not TOML: {e}", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            "# The secrets mauro's downloads need (src/bin/mauro/secrets.rs).\n\
             # Never in git: .gitignore leaves this file out.\n"
                .parse()
                .expect("a comment is TOML")
        }
        Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
    };
    if !document.contains_table(table) {
        document.insert(table, Item::Table(Table::new()));
    }
    let item = document
        .get_mut(table)
        .and_then(Item::as_table_mut)
        .ok_or_else(|| format!("{table} in {} is not a table", path.display()))?;
    item.insert(key, value(secret));
    write_private(path, document.to_string().as_bytes())
}

/// Writes `path` all at once, readable and writable by its owner alone.
fn write_private(path: &Path, content: &[u8]) -> Result<(), String> {
    use std::io::Write;
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).map_err(|e| format!("cannot make {}: {e}", dir.display()))?;
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let temporary = path.with_file_name(format!(".{name}.tmp"));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = options
        .open(&temporary)
        .and_then(|mut file| {
            file.write_all(content)?;
            file.sync_all()
        })
        .and_then(|()| {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&temporary, std::fs::Permissions::from_mode(0o600))?;
            }
            std::fs::rename(&temporary, path)
        });
    written.map_err(|e| {
        std::fs::remove_file(&temporary).ok();
        format!("cannot write {}: {e}", path.display())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_secret_is_saved_and_read_back_with_the_rest_kept() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config").join("secrets.toml");
        assert_eq!(get(&path, "mapillary", "access_token"), None);
        assert!(set(&path, "mapillary", "access_token", "  ").is_err());

        set(&path, "mapillary", "access_token", " MLY|1|abc ").unwrap();
        assert_eq!(
            get(&path, "mapillary", "access_token").as_deref(),
            Some("MLY|1|abc")
        );
        // Another service's secret, and a comment, stay when one changes.
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, format!("{text}\n# mine\n[other]\nkey = \"x\"\n")).unwrap();
        set(&path, "mapillary", "access_token", "MLY|2|def").unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("# mine") && text.contains("key = \"x\""));
        assert_eq!(
            get(&path, "mapillary", "access_token").as_deref(),
            Some("MLY|2|def")
        );
        assert_eq!(get(&path, "other", "missing"), None);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    #[test]
    fn a_file_that_is_not_toml_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.toml");
        std::fs::write(&path, "this is [ not toml").unwrap();
        assert!(set(&path, "mapillary", "access_token", "MLY|1|abc").is_err());
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "this is [ not toml"
        );
    }
}
