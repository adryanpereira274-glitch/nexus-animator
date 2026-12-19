//! Motor do app de animação em Rust. O que roda dentro do Blender (compile.py) continua em Python.
pub mod animator;
pub mod app;
mod body_physics;
pub mod cloth;
pub mod export;
pub mod model;
pub mod native;
pub mod py;
pub mod qa;
pub mod render;
pub mod rig;
pub mod sculta_import;
pub mod server;
pub mod small;
pub mod spec;
mod vision_gait;

use std::path::{Path, PathBuf};

/// Raiz do projeto (onde estão specs/, models/, out/, viewer.html).
pub fn root() -> PathBuf {
    // shortcut: fixa a raiz em engine-rs/.. na compilação; MVP_ROOT muda se o binário for copiado para outro lugar
    let dir = std::env::var_os("MVP_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(".."));
    canon(&dir).unwrap_or(dir)
}

/// canonicalize sem o prefixo \\?\ do Windows (para imprimir e comparar caminhos).
pub fn canon(path: &Path) -> Option<PathBuf> {
    let p = std::fs::canonicalize(path).ok()?;
    let s = p.to_string_lossy();
    Some(match s.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with("UNC") => PathBuf::from(rest),
        _ => p,
    })
}

/// Caminho relativo à raiz em estilo POSIX (como `relative_to(ROOT).as_posix()`).
pub fn rel_posix(path: &Path) -> String {
    let root = root();
    let full = canon(path).unwrap_or_else(|| path.to_path_buf());
    full.strip_prefix(&root).unwrap_or(&full).to_string_lossy().replace('\\', "/")
}

/// Lê JSON aceitando BOM (utf-8-sig).
pub fn read_json(path: &Path) -> Result<serde_json::Value, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(text.trim_start_matches('\u{feff}')).map_err(|e| format!("{}: {e}", path.display()))
}

/// st_mtime como o CPython calcula (sec + nsec * 1e-9), para o perfil bater nos dois lados.
pub fn py_mtime(path: &Path) -> std::io::Result<f64> {
    let d = std::fs::metadata(path)?.modified()?.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    Ok(d.as_secs() as f64 + d.subsec_nanos() as f64 * 1e-9)
}
