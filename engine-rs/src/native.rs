//! Pipeline nativo (sem Blender): spec -> pose -> skinning -> QA -> anim.glb + report.json + anatomia.json + fotos.
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::animator::{animate, Anim};
use crate::model::Model;
use crate::render::{default_view, sheet, sheet_views, View};
use crate::spec::Res;

const MAX_SHEET: i64 = 12;

fn columns(model: &Model, anim: &Anim, frames: &[i64]) -> Vec<Vec<glam::DVec3>> {
    frames.iter().map(|f| anim.skin(model, (*f - 1).clamp(0, anim.frames as i64 - 1) as usize)).collect()
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array().into_iter().flatten().filter_map(Value::as_i64).collect()
}

fn save(img: &image::RgbImage, path: &Path) -> Res<()> {
    img.save(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// QA completo, sem gravar nada (modo --rapido e base do build).
pub fn evaluate(spec: &Value, model: &Model, limits: Option<&Value>) -> Res<(Anim, crate::qa::Stretch, Value)> {
    let driven = crate::vision_gait::generate(spec)?;
    let spec = driven.as_ref().unwrap_or(spec);
    let mut anim = animate(spec, model)?;
    crate::vision_gait::stabilize_head(spec, model, &mut anim)?;
    let simulated = crate::cloth::simulate(spec, model, &mut anim)?;
    let body = crate::body_physics::simulate(spec, model, &mut anim)?;
    let st = crate::qa::stretch(model, &anim);
    let warnings = crate::qa::motion(spec, model, &anim);
    let mut report = crate::qa::report(spec, model, &anim, &st, warnings, limits);
    if simulated {
        report["cloth_sim"] = Value::Bool(true);
    }
    if let Some(body) = body { report["body_physics"] = body; }
    if let Some(c) = spec.get("VisionConfidence") {
        report["VisionConfidence"] = c.clone();
        report["walk_speed_m_s"] = spec["speed"].clone();
    }
    Ok((anim, st, report))
}

/// Quadro a quadro de um trecho (sem versão): out/<name>/zoom.png
pub fn zoom(spec: &Value, model: &Model, a: i64, b: i64) -> Res<PathBuf> {
    let driven = crate::vision_gait::generate(spec)?;
    let spec = driven.as_ref().unwrap_or(spec);
    let mut anim = animate(spec, model)?;
    crate::vision_gait::stabilize_head(spec, model, &mut anim)?;
    crate::cloth::simulate(spec, model, &mut anim)?;
    crate::body_physics::simulate(spec, model, &mut anim)?;
    let base = crate::root().join("out").join(spec["name"].as_str().ok_or("'name'")?);
    std::fs::create_dir_all(&base).map_err(|e| e.to_string())?;
    let frames: Vec<i64> = (a..=b).collect();
    let png = base.join("zoom.png");
    save(&sheet(&columns(model, &anim, &frames), &model.triangles, &default_view(&model.positions), 250, None), &png)?;
    Ok(png)
}

fn next_version(base: &Path) -> Res<PathBuf> {
    let re = regex::Regex::new(r"^v(\d+)$").unwrap();
    let last = std::fs::read_dir(base)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|d| re.captures(&d.file_name().to_string_lossy()).and_then(|c| c[1].parse::<u32>().ok()))
        .max()
        .unwrap_or(0);
    let out = base.join(format!("v{:03}", last + 1));
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    Ok(out)
}

fn write_json(path: &Path, value: &Value) -> Res<()> {
    std::fs::write(path, serde_json::to_string(value).map_err(|e| e.to_string())?).map_err(|e| format!("{}: {e}", path.display()))
}

/// Compila uma versão: out/<name>/vNNN com spec.json, report.json, anatomia.json, anim.glb e as fotos.
pub fn build(spec_path: &Path, spec: &Value, model: &Model, limits: Option<&Value>) -> Res<PathBuf> {
    let name = spec["name"].as_str().ok_or("'name'")?;
    if !regex::Regex::new(r"^[\w-]+$").unwrap().is_match(name) {
        return Err("name só aceita letras, números, _ e -".into());
    }
    let (anim, st, report) = evaluate(spec, model, limits)?;
    let out = next_version(&crate::root().join("out").join(name))?;
    std::fs::copy(spec_path, out.join("spec.json")).map_err(|e| e.to_string())?;
    write_json(&out.join("report.json"), &report)?;
    write_json(&out.join("anatomia.json"), &crate::qa::anatomy(model, limits))?;
    crate::export::write_anim_glb(model, &anim, &out.join("anim.glb"), name)?;
    let view = default_view(&model.positions);
    if !st.spots.is_empty() {
        let frames: Vec<i64> = st.spots.iter().filter_map(|s| s["frame"].as_i64()).collect();
        let width = model.height() * 0.3;
        let views: Vec<View> = st.spot_points.iter().map(|c| View { center: *c, width }).collect();
        let heat = vec![st.heat.clone(); frames.len()];
        let heat = (!st.heat.is_empty()).then_some(heat.as_slice());
        save(&sheet_views(&columns(model, &anim, &frames), &model.triangles, &views, 300, heat), &out.join("detail.png"))?;
    }
    let tl = ints(&report["timeline_frames"]);
    if !tl.is_empty() {
        save(&sheet(&columns(model, &anim, &tl[..tl.len().min(MAX_SHEET as usize)]), &model.triangles, &view, 250, None), &out.join("timeline.png"))?;
    }
    // preview.png por último: /versions só lista a versão quando ela existe
    let pf = ints(&report["preview_frames"]);
    save(&sheet(&columns(model, &anim, &pf), &model.triangles, &view, 300, None), &out.join("preview.png"))?;
    Ok(out)
}
