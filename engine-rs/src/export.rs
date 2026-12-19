//! Grava `anim.glb`: o GLB do modelo de origem com um bloco `animations` (TRS de cada osso por quadro).
use std::path::Path;

use glam::{DMat4, DQuat, DVec3};
use serde_json::{json, Value};

use crate::animator::Anim;
use crate::model::{gltf_to_arm_matrix, Model};
use crate::rig::{node_matrix, CHUNK_BIN, CHUNK_JSON, GLTF_MAGIC, GLTF_VERSION};
use crate::spec::Res;

/// Mundo de repouso de um nó glTF (pai antes de filho, memorizado).
fn rest_world(i: usize, nodes: &[Value], parent_of: &[Option<usize>], memo: &mut [Option<DMat4>]) -> DMat4 {
    if let Some(m) = memo[i] {
        return m;
    }
    let local = node_matrix(&nodes[i]);
    let m = match parent_of[i] {
        Some(p) => rest_world(p, nodes, parent_of, memo) * local,
        None => local,
    };
    memo[i] = Some(m);
    m
}

/// Acrescenta bytes ao bin (alinhado a 4) com um bufferView e um accessor float; devolve o índice do accessor.
fn push_acc(gltf: &mut Value, bin: &mut Vec<u8>, bytes: &[u8], count: usize, kind: &str, scalar_range: Option<(f64, f64)>) -> Res<usize> {
    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let views = gltf["bufferViews"].as_array_mut().ok_or("bufferViews ausente")?;
    let view = views.len();
    views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()}));
    bin.extend_from_slice(bytes);
    let mut acc = json!({"bufferView": view, "componentType": 5126, "count": count, "type": kind});
    if let Some((lo, hi)) = scalar_range {
        acc["min"] = json!([lo]);
        acc["max"] = json!([hi]);
    }
    let accs = gltf["accessors"].as_array_mut().ok_or("accessors ausente")?;
    accs.push(acc);
    Ok(accs.len() - 1)
}

fn le<I: IntoIterator<Item = f32>>(values: I) -> Vec<u8> {
    values.into_iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Grava `out` (.glb): o GLB de `model` com uma animação `name`, um canal de translation/rotation/scale por osso.
pub fn write_anim_glb(model: &Model, anim: &Anim, out: &Path, name: &str) -> Res<()> {
    let frames = anim.frames;
    if frames == 0 || anim.fps <= 0 || anim.deltas.len() != frames {
        return Err(format!("animação inválida: {frames} quadros, {} em deltas, fps {}", anim.deltas.len(), anim.fps));
    }
    let mut gltf = model.gltf.clone();
    let mut bin = model.bin.clone();
    if let Some(obj) = gltf.as_object_mut() {
        obj.shift_remove("animations");
    }
    for key in ["bufferViews", "accessors"] {
        if !gltf[key].is_array() {
            gltf[key] = json!([]);
        }
    }
    if gltf["buffers"].get(0).is_none() {
        gltf["buffers"] = json!([{"byteLength": 0}]);
    }

    let nodes = gltf["nodes"].as_array().cloned().unwrap_or_default();
    let mut parent_of = vec![None; nodes.len()];
    for (i, n) in nodes.iter().enumerate() {
        for c in n["children"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
            if let Some(slot) = parent_of.get_mut(c as usize) {
                *slot = Some(i);
            }
        }
    }
    let mut memo = vec![None; nodes.len()];
    for i in 0..nodes.len() {
        rest_world(i, &nodes, &parent_of, &mut memo);
    }
    let rest: Vec<DMat4> = memo.into_iter().map(|m| m.unwrap_or(DMat4::IDENTITY)).collect();
    let mut bone_at = vec![None; nodes.len()];
    for (b, rb) in model.bones.iter().enumerate() {
        if let Some(slot) = bone_at.get_mut(rb.node) {
            *slot = Some(b);
        }
    }

    // pose de mundo glTF de cada osso em cada quadro: Dg * rest, com Dg = C⁻¹ · D · C
    let c = gltf_to_arm_matrix();
    let ci = c.transpose();
    let pose = |f: usize, b: usize| ci * anim.deltas[f][b] * c * model.bones[b].rest_world_gltf;

    // TRS local = inversa(mundo do pai) · mundo do osso; quaternions sem salto de sinal
    let mut trs: Vec<Vec<(DVec3, DQuat, DVec3)>> = vec![Vec::with_capacity(frames); model.bones.len()];
    for f in 0..frames {
        for (b, rb) in model.bones.iter().enumerate() {
            let parent_world = match parent_of[rb.node] {
                Some(p) => match bone_at[p] {
                    Some(pb) => pose(f, pb),
                    None => rest[p],
                },
                None => DMat4::IDENTITY,
            };
            let (s, mut q, t) = (parent_world.inverse() * pose(f, b)).to_scale_rotation_translation();
            if let Some(&(_, prev, _)) = trs[b].last() {
                if q.dot(prev) < 0.0 {
                    q = -q;
                }
            }
            trs[b].push((t, q, s));
        }
    }

    let times: Vec<f32> = (0..frames).map(|f| (f as f64 / anim.fps as f64) as f32).collect();
    let t_acc = push_acc(&mut gltf, &mut bin, &le(times.clone()), frames, "SCALAR", Some((times[0] as f64, times[frames - 1] as f64)))?;
    let mut samplers = vec![];
    let mut channels = vec![];
    for (rb, track) in model.bones.iter().zip(&trs) {
        let t_out = push_acc(&mut gltf, &mut bin, &le(track.iter().flat_map(|(t, _, _)| t.to_array().map(|v| v as f32))), frames, "VEC3", None)?;
        let r_out = push_acc(&mut gltf, &mut bin, &le(track.iter().flat_map(|(_, q, _)| q.to_array().map(|v| v as f32))), frames, "VEC4", None)?;
        let s_out = push_acc(&mut gltf, &mut bin, &le(track.iter().flat_map(|(_, _, s)| s.to_array().map(|v| v as f32))), frames, "VEC3", None)?;
        for (path, output) in [("translation", t_out), ("rotation", r_out), ("scale", s_out)] {
            samplers.push(json!({"input": t_acc, "output": output, "interpolation": "LINEAR"}));
            channels.push(json!({"sampler": samplers.len() - 1, "target": {"node": rb.node, "path": path}}));
        }
    }
    gltf["animations"] = json!([{"name": name, "samplers": samplers, "channels": channels}]);

    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    gltf["buffers"][0]["byteLength"] = json!(bin.len());
    let mut text = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    while text.len() % 4 != 0 {
        text.push(b' ');
    }
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let mut file = Vec::with_capacity(total);
    for v in [GLTF_MAGIC, GLTF_VERSION, total as u32, text.len() as u32, CHUNK_JSON] {
        file.extend_from_slice(&v.to_le_bytes());
    }
    file.extend_from_slice(&text);
    file.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    file.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    file.extend_from_slice(&bin);
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(out, file).map_err(|e| format!("{}: {e}", out.display()))
}
