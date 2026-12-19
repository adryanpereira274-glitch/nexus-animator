//! Importação de receitas Sculta para o rig nativo.
use std::path::Path;

use serde_json::json;

/// Prepara uma receita de rig nativo para a malha Sculta.
/// `meters_per_unit` é obrigatório para OBJ, cujo eixo Z já é o eixo vertical do app.
pub fn prepare(
    input: &Path,
    rig_base: &Path,
    out_spec: &Path,
    meters_per_unit: Option<f64>,
    light_parts: &[String],
) -> Result<Vec<String>, String> {
    if !out_spec
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.ends_with(".rig.json"))
    {
        return Err("--saida deve terminar em .rig.json".into());
    }
    let mut recipe = crate::read_json(rig_base)?;
    let model_path = crate::canon(input).ok_or(format!(
        "modelo de entrada não encontrado: {}",
        input.display()
    ))?;
    let ext = input
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (model_path, output_name) = match ext.as_str() {
        "obj" => {
            let factor =
                meters_per_unit.ok_or("OBJ Sculta exige --metros-por-unidade explícito")?;
            if !factor.is_finite() || factor <= 0.0 {
                return Err("metros-por-unidade deve ser positivo e finito".into());
            }
            (
                model_path.clone(),
                input
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("sculta")
                    .to_string(),
            )
        }
        "glb" => (
            model_path.clone(),
            input
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("sculta")
                .to_string(),
        ),
        _ => return Err(format!("formato Sculta não suportado: .{ext}")),
    };
    if crate::canon(out_spec).is_some() && crate::canon(rig_base) == crate::canon(out_spec) {
        return Err("--saida não pode sobrescrever o rig-base".into());
    }
    let name = recipe["name"]
        .as_str()
        .filter(|s| !s.is_empty())
        .unwrap_or(&output_name)
        .to_string();
    recipe["name"] = json!(name);
    recipe["model"] = json!(model_path.to_string_lossy());
    if recipe.get("bones").is_none() && recipe.get("template").is_none() {
        return Err("rig_base precisa de bones ou template/points".into());
    }
    recipe["sem_blender"] = json!(true);
    recipe["sculta_import"] = json!(true);
    if ext == "obj" {
        recipe["sculta_meters_per_unit"] = json!(meters_per_unit.unwrap());
    }
    if crate::canon(input).is_some() && crate::canon(input) == crate::canon(out_spec) {
        return Err("--saida não pode sobrescrever o modelo de entrada".into());
    }
    recipe["sculta_light_parts"] = json!(light_parts);
    if recipe.get("overwrite").is_none() {
        recipe["overwrite"] = json!(false);
    }
    let default_glb = crate::root().join("models").join(format!("{name}.glb"));
    if crate::canon(input).is_some() && crate::canon(input) == crate::canon(&default_glb) {
        return Err(format!(
            "saída padrão de rig não pode sobrescrever o input {}",
            input.display()
        ));
    }
    let bones = crate::rig::resolve_bones(&recipe)?;
    let (prims, mut warnings) = match ext.as_str() {
        "obj" => crate::rig::load_sculta_obj(
            input,
            meters_per_unit.ok_or("OBJ Sculta exige --metros-por-unidade explícito")?,
        )?,
        "glb" => {
            let (_, _, p, warnings) = crate::rig::load_sculta_glb(input)?;
            (p, warnings)
        }
        _ => return Err(format!("formato Sculta não suportado: .{ext}")),
    };
    for part in light_parts {
        if !prims.iter().any(|p| p.name.eq_ignore_ascii_case(part)) {
            return Err(format!("peça light desconhecida: {part}"));
        }
    }
    let bounds = prims
        .iter()
        .flat_map(|p| p.positions.iter().copied())
        .collect::<Vec<_>>();
    if !bounds.is_empty() {
        let lo = bounds.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        let hi = bounds.iter().map(|p| p.z).fold(f64::NEG_INFINITY, f64::max);
        let base_lo = bones
            .iter()
            .map(|b| b.head.z.min(b.tail.z))
            .fold(f64::INFINITY, f64::min);
        let base_hi = bones
            .iter()
            .map(|b| b.head.z.max(b.tail.z))
            .fold(f64::NEG_INFINITY, f64::max);
        let (mesh_h, base_h) = (hi - lo, base_hi - base_lo);
        if mesh_h > 1e-5 && base_h > 1e-5 && (mesh_h / base_h < 0.15 || mesh_h / base_h > 6.0) {
            warnings.push(format!(
                "escala incompatível possível: malha {:.4} m vs base {:.4} m",
                mesh_h, base_h
            ));
        }
    }
    if let Some(parent) = out_spec.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let data = serde_json::to_vec_pretty(&recipe).map_err(|e| e.to_string())?;
    std::fs::write(out_spec, data).map_err(|e| format!("{}: {e}", out_spec.display()))?;
    Ok(warnings)
}
