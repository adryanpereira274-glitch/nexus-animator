//! Tela para assistir (porte de server.py): http://127.0.0.1:8765
//! Rotas: `/` (viewer.html), `/versions` (JSON), `/textures/*` (models/textures) e qualquer arquivo dentro de out/.
use std::path::{Path, PathBuf};

use axum::{
    body::Body,
    http::{header, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};

/// Versões prontas (com preview.png), da mais nova para a mais antiga: ["out/x/v001", ...].
pub fn versions(root: &Path) -> Vec<String> {
    let mut done: Vec<(std::time::SystemTime, String)> = vec![];
    for anim in std::fs::read_dir(root.join("out")).into_iter().flatten().flatten() {
        for v in std::fs::read_dir(anim.path()).into_iter().flatten().flatten() {
            let name = v.file_name().to_string_lossy().into_owned();
            let png = v.path().join("preview.png");
            if !name.starts_with('v') {
                continue;
            }
            if let Ok(mtime) = std::fs::metadata(&png).and_then(|m| m.modified()) {
                done.push((mtime, format!("out/{}/{name}", anim.file_name().to_string_lossy())));
            }
        }
    }
    done.sort_by(|a, b| b.0.cmp(&a.0));
    done.into_iter().map(|(_, p)| p).collect()
}

fn mime(path: &Path) -> &'static str {
    match path.extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("html") => "text/html",
        Some("json") => "application/json",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("glb") => "model/gltf-binary",
        Some("gltf") => "model/gltf+json",
        Some("txt" | "log") => "text/plain",
        _ => "application/octet-stream",
    }
}

/// Resolve `rel` dentro de `base`; None se sair da pasta ou não for arquivo.
pub fn confined(base: &Path, rel: &str) -> Option<PathBuf> {
    let base = crate::canon(base)?;
    let target = crate::canon(&base.join(rel.trim_start_matches('/')))?;
    (target.starts_with(&base) && target.is_file()).then_some(target)
}

fn not_found() -> Response {
    StatusCode::NOT_FOUND.into_response()
}

async fn file(path: PathBuf) -> Response {
    match tokio::fs::read(&path).await {
        Ok(bytes) => ([(header::CONTENT_TYPE, mime(&path))], Body::from(bytes)).into_response(),
        Err(_) => not_found(),
    }
}

async fn route(uri: Uri) -> Response {
    let root = crate::root();
    let raw = uri.path();
    let path = percent_encoding::percent_decode_str(raw).decode_utf8_lossy().into_owned();
    if path == "/versions" {
        let body = serde_json::to_vec(&versions(&root)).unwrap_or_default();
        return ([(header::CONTENT_TYPE, "application/json"), (header::CACHE_CONTROL, "no-store")], body).into_response();
    }
    if path == "/" {
        return file(root.join("viewer.html")).await;
    }
    let found = match path.strip_prefix("/textures/") {
        Some(rel) => confined(&root.join("models").join("textures"), rel),
        // só a tela e os resultados são servidos
        None => crate::canon(&root.join(path.trim_start_matches('/')))
            .filter(|t| crate::canon(&root.join("out")).is_some_and(|out| t.starts_with(out)) && t.is_file()),
    };
    match found {
        Some(p) => file(p).await,
        None => not_found(),
    }
}

pub fn router() -> Router {
    Router::new().fallback(get(route))
}

pub async fn serve(addr: &str) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    println!("Tela em http://{addr}");
    axum::serve(listener, router()).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confined_refuses_escapes() {
        let dir = tempfile::tempdir().unwrap();
        let inner = dir.path().join("out");
        std::fs::create_dir_all(&inner).unwrap();
        std::fs::write(inner.join("a.json"), "{}").unwrap();
        std::fs::write(dir.path().join("secret.txt"), "x").unwrap();
        assert!(confined(&inner, "a.json").is_some());
        assert!(confined(&inner, "../secret.txt").is_none());
        assert!(confined(&inner, "missing.json").is_none());
    }
}
