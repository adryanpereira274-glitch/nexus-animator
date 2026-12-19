//! Porte de native_rig.py: rig .glb/.obj -> .glb com skin (JOINTS_0/WEIGHTS_0) + .perfil.json, sem Blender.
//! O GLB é lido/escrito à mão como serde_json::Value para copiar materiais/texturas sem perder campos.
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use glam::{DMat3, DMat4, DQuat, DVec3};
use serde_json::{json, Map, Value};

use crate::py::round_to;
use crate::spec::{humanoid_bones, Res};

pub const GLTF_MAGIC: u32 = 0x4654_6C67;
pub const GLTF_VERSION: u32 = 2;
pub const CHUNK_JSON: u32 = 0x4E4F_534A;
pub const CHUNK_BIN: u32 = 0x004E_4942;

pub struct Prim {
    pub name: String,
    pub positions: Vec<DVec3>,
    pub normals_gltf: Option<Vec<[f32; 3]>>,
    pub uv: Option<Vec<[f32; 2]>>,
    pub indices: Vec<u32>,
    pub material: Option<Value>,
    pub mode: Value,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
}

#[derive(Clone, Debug)]
pub struct Bone {
    pub name: String,
    pub parent: Option<String>,
    pub head: DVec3,
    pub tail: DVec3,
}

type ObjCorner = (usize, Option<usize>, Option<usize>);
type ObjTriangle = [ObjCorner; 3];

/// glTF (Y-up, +Z frente) -> app/Blender (Z-up, -Y frente)
fn gltf_to_blender(p: DVec3) -> DVec3 {
    DVec3::new(p.x, -p.z, p.y)
}

/// app/Blender -> glTF, em float32 como o numpy
fn blender_to_gltf(p: DVec3) -> [f32; 3] {
    [p.x as f32, p.z as f32, (-p.y) as f32]
}

fn f32x3(v: [f32; 3]) -> DVec3 {
    DVec3::new(v[0] as f64, v[1] as f64, v[2] as f64)
}

/// Matriz 3x3 ortonormal (det=+1) com eixo local +Y alinhado a `direction`.
fn bone_frame(direction: DVec3) -> DMat3 {
    let y = direction / direction.length();
    let reference = if y.z.abs() < 0.95 { DVec3::Z } else { DVec3::X };
    let x = y.cross(reference).normalize();
    let z = x.cross(y);
    DMat3::from_cols(x, y, z)
}

/// Matriz 3x3 -> quaternion [x, y, z, w] (mesma fórmula do Python).
fn mat3_to_quat_xyzw(m: &DMat3) -> [f64; 4] {
    let a = |r: usize, c: usize| m.col(c)[r];
    let tr = a(0, 0) + a(1, 1) + a(2, 2);
    let q = if tr > 0.0 {
        let s = 2.0 * (tr + 1.0).sqrt();
        [
            (a(2, 1) - a(1, 2)) / s,
            (a(0, 2) - a(2, 0)) / s,
            (a(1, 0) - a(0, 1)) / s,
            0.25 * s,
        ]
    } else if a(0, 0) > a(1, 1) && a(0, 0) > a(2, 2) {
        let s = 2.0 * (1.0 + a(0, 0) - a(1, 1) - a(2, 2)).sqrt();
        [
            0.25 * s,
            (a(0, 1) + a(1, 0)) / s,
            (a(0, 2) + a(2, 0)) / s,
            (a(2, 1) - a(1, 2)) / s,
        ]
    } else if a(1, 1) > a(2, 2) {
        let s = 2.0 * (1.0 + a(1, 1) - a(0, 0) - a(2, 2)).sqrt();
        [
            (a(0, 1) + a(1, 0)) / s,
            0.25 * s,
            (a(1, 2) + a(2, 1)) / s,
            (a(0, 2) - a(2, 0)) / s,
        ]
    } else {
        let s = 2.0 * (1.0 + a(2, 2) - a(0, 0) - a(1, 1)).sqrt();
        [
            (a(0, 2) + a(2, 0)) / s,
            (a(1, 2) + a(2, 1)) / s,
            0.25 * s,
            (a(1, 0) - a(0, 1)) / s,
        ]
    };
    let n = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    q.map(|v| v / n)
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_f64)
        .collect()
}

pub fn node_matrix(node: &Value) -> DMat4 {
    if let Some(m) = node.get("matrix") {
        let m: [f64; 16] = nums(m)
            .try_into()
            .unwrap_or(DMat4::IDENTITY.to_cols_array());
        return DMat4::from_cols_array(&m);
    }
    let get = |k: &str, d: Vec<f64>| node.get(k).map(nums).unwrap_or(d);
    let t = get("translation", vec![0.0; 3]);
    let q = get("rotation", vec![0.0, 0.0, 0.0, 1.0]);
    let s = get("scale", vec![1.0; 3]);
    // sem normalizar, como o Python
    let rot = DMat3::from_quat(DQuat::from_xyzw(q[0], q[1], q[2], q[3]));
    let rs = DMat3::from_cols(rot.x_axis * s[0], rot.y_axis * s[1], rot.z_axis * s[2]);
    let mut m = DMat4::from_mat3(rs);
    m.w_axis = DVec3::new(t[0], t[1], t[2]).extend(1.0);
    m
}

/// Lê um accessor e devolve (valores como f64, componentes por elemento).
pub fn read_accessor(gltf: &Value, bin: &[u8], idx: usize) -> Res<(Vec<f64>, usize)> {
    let acc = &gltf["accessors"][idx];
    let bv = &gltf["bufferViews"][acc["bufferView"]
        .as_u64()
        .ok_or("accessor sem bufferView")? as usize];
    let ctype = acc["componentType"].as_u64().unwrap_or(0);
    let size = match ctype {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        _ => return Err(format!("componentType desconhecido: {ctype}")),
    };
    let ncomp = match acc["type"].as_str().unwrap_or("") {
        "SCALAR" => 1,
        "VEC2" => 2,
        "VEC3" => 3,
        "VEC4" => 4,
        "MAT4" => 16,
        other => return Err(format!("tipo de accessor desconhecido: {other}")),
    };
    let count = acc["count"].as_u64().unwrap_or(0) as usize;
    let offset =
        (bv["byteOffset"].as_u64().unwrap_or(0) + acc["byteOffset"].as_u64().unwrap_or(0)) as usize;
    let elem = size * ncomp;
    let stride = bv["byteStride"]
        .as_u64()
        .map(|s| s as usize)
        .filter(|s| *s != 0)
        .unwrap_or(elem);
    let mut out = Vec::with_capacity(count * ncomp);
    for i in 0..count {
        for c in 0..ncomp {
            let at = offset + i * stride + c * size;
            let b = bin
                .get(at..at + size)
                .ok_or("accessor passa do fim do buffer")?;
            out.push(match ctype {
                5120 => b[0] as i8 as f64,
                5121 => b[0] as f64,
                5122 => i16::from_le_bytes([b[0], b[1]]) as f64,
                5123 => u16::from_le_bytes([b[0], b[1]]) as f64,
                5125 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
                _ => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
            });
        }
    }
    Ok((out, ncomp))
}

/// Separa um .glb em (json, bin).
pub fn parse_glb(raw: &[u8], path: &Path) -> Res<(Value, Vec<u8>)> {
    let u32_at = |p: usize| u32::from_le_bytes(raw[p..p + 4].try_into().unwrap());
    if raw.len() < 12 {
        return Err(format!("GLB inválido (curto demais): {}", path.display()));
    }
    if u32_at(0) != GLTF_MAGIC || u32_at(4) != GLTF_VERSION {
        return Err(format!(
            "Arquivo não é glTF 2.0 binário (.glb): {}",
            path.display()
        ));
    }
    let (mut pos, mut gltf, mut bin) = (12, None, vec![]);
    while pos + 8 <= raw.len() {
        let (clen, ctype) = (u32_at(pos) as usize, u32_at(pos + 4));
        pos += 8;
        let chunk = &raw[pos..(pos + clen).min(raw.len())];
        pos += clen;
        if ctype == CHUNK_JSON {
            gltf = Some(serde_json::from_slice(chunk).map_err(|e| format!("JSON do GLB: {e}"))?);
        } else if ctype == CHUNK_BIN {
            bin = chunk.to_vec();
        }
    }
    Ok((
        gltf.ok_or(format!("GLB sem chunk JSON: {}", path.display()))?,
        bin,
    ))
}

pub fn load_glb(path: &Path) -> Res<(Value, Vec<u8>, Vec<Prim>)> {
    let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (gltf, bin) = parse_glb(&raw, path)?;
    let nodes = gltf["nodes"].as_array().cloned().unwrap_or_default();
    let mut world = vec![DMat4::IDENTITY; nodes.len()];
    let mut visited = HashSet::new();
    fn walk(
        i: usize,
        parent: DMat4,
        nodes: &[Value],
        world: &mut [DMat4],
        visited: &mut HashSet<usize>,
    ) {
        if i >= nodes.len() || !visited.insert(i) {
            return;
        }
        let m = parent * node_matrix(&nodes[i]);
        world[i] = m;
        for c in nodes[i]["children"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
        {
            walk(c as usize, m, nodes, world, visited);
        }
    }
    let roots: Vec<usize> = match gltf["scenes"].as_array() {
        Some(scenes) if !scenes.is_empty() => {
            let s = gltf["scene"].as_u64().unwrap_or(0) as usize;
            scenes[s]["nodes"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|v| v.as_u64().map(|v| v as usize))
                .collect()
        }
        _ => (0..nodes.len()).collect(),
    };
    for r in roots {
        walk(r, DMat4::IDENTITY, &nodes, &mut world, &mut visited);
    }
    let mut prims = vec![];
    for (n, node) in nodes.iter().enumerate() {
        let Some(mesh_idx) = node["mesh"].as_u64() else {
            continue;
        };
        let m3 = glam::DMat3::from_mat4(world[n]);
        let t = world[n].w_axis.truncate();
        let normal_mat = if m3.determinant().abs() > 1e-12 {
            m3.inverse().transpose()
        } else {
            DMat3::IDENTITY
        };
        let mesh = &gltf["meshes"][mesh_idx as usize];
        for prim in mesh["primitives"].as_array().into_iter().flatten() {
            let attrs = &prim["attributes"];
            let Some(pos_idx) = attrs["POSITION"].as_u64() else {
                continue;
            };
            let (pos, _) = read_accessor(&gltf, &bin, pos_idx as usize)?;
            let positions = pos
                .chunks_exact(3)
                .map(|c| gltf_to_blender(m3 * DVec3::new(c[0], c[1], c[2]) + t))
                .collect();
            let normals_gltf = match attrs["NORMAL"].as_u64() {
                Some(i) => Some(
                    read_accessor(&gltf, &bin, i as usize)?
                        .0
                        .chunks_exact(3)
                        .map(|c| {
                            let w = normal_mat * DVec3::new(c[0], c[1], c[2]);
                            let len = w.length();
                            let w = if len > 1e-8 { w / len } else { w };
                            [w.x as f32, w.y as f32, w.z as f32]
                        })
                        .collect(),
                ),
                None => None,
            };
            let uv = match attrs["TEXCOORD_0"].as_u64() {
                Some(i) => Some(
                    read_accessor(&gltf, &bin, i as usize)?
                        .0
                        .chunks_exact(2)
                        .map(|c| [c[0] as f32, c[1] as f32])
                        .collect(),
                ),
                None => None,
            };
            let indices = match prim["indices"].as_u64() {
                Some(i) => read_accessor(&gltf, &bin, i as usize)?
                    .0
                    .into_iter()
                    .map(|v| v as u32)
                    .collect(),
                None => (0..pos.len() as u32 / 3).collect(),
            };
            prims.push(Prim {
                name: mesh["name"]
                    .as_str()
                    .map(String::from)
                    .unwrap_or(format!("mesh_{}", prims.len())),
                positions,
                normals_gltf,
                uv,
                indices,
                material: prim.get("material").cloned(),
                mode: prim.get("mode").cloned().unwrap_or(json!(4)),
                joints: vec![],
                weights: vec![],
            });
        }
    }
    if prims.is_empty() {
        return Err(format!("Nenhuma malha encontrada em {}", path.display()));
    }
    Ok((gltf, bin, prims))
}

/// Pré-valida modo TRIANGLES antes de load_glb interpretar accessor de índices.
pub fn load_sculta_glb(path: &Path) -> Res<(Value, Vec<u8>, Vec<Prim>, Vec<String>)> {
    let raw = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (gltf, _) = parse_glb(&raw, path)?;
    for (mi, mesh) in gltf["meshes"].as_array().into_iter().flatten().enumerate() {
        for (pi, prim) in mesh["primitives"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            let mode = prim["mode"].as_u64().unwrap_or(4);
            if mode != 4 {
                return Err(format!(
                    "peça {} primitiva {pi}: modo GLB {mode} não é TRIANGLES",
                    mesh["name"]
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("mesh_{mi}"))
                ));
            }
        }
    }
    let (g, b, p) = load_glb(path)?;
    let warnings = validate_sculta_prims(&p)?;
    Ok((g, b, p, warnings))
}

/// Lê um .obj simples (triângulos/quads).
pub fn load_obj(path: &Path, up_axis: &str) -> Res<Vec<Prim>> {
    let text = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let text = String::from_utf8_lossy(&text);
    let (mut verts, mut uvs, mut faces) = (vec![], vec![], vec![]);
    let float = |s: &str| {
        s.parse::<f64>()
            .map_err(|_| format!("número inválido no OBJ: {s:?}"))
    };
    let index = |s: &str, len: usize| -> Res<usize> {
        let i: i64 = s
            .parse()
            .map_err(|_| format!("índice inválido no OBJ: {s:?}"))?;
        Ok(if i > 0 { i - 1 } else { len as i64 + i } as usize)
    };
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() || parts[0].starts_with('#') {
            continue;
        }
        match parts[0] {
            "v" if parts.len() >= 4 => verts.push(DVec3::new(
                float(parts[1])?,
                float(parts[2])?,
                float(parts[3])?,
            )),
            "vt" if parts.len() >= 3 => {
                uvs.push([float(parts[1])? as f32, (1.0 - float(parts[2])?) as f32])
            }
            "f" if parts.len() >= 4 => {
                let mut poly = vec![];
                for tok in &parts[1..] {
                    let segs: Vec<&str> = tok.split('/').collect();
                    let vi = index(segs[0], verts.len())?;
                    let ti = match segs.get(1) {
                        Some(s) if !s.is_empty() => Some(index(s, uvs.len())?),
                        _ => None,
                    };
                    poly.push((vi, ti));
                }
                for k in 1..poly.len() - 1 {
                    faces.push([poly[0], poly[k], poly[k + 1]]);
                }
            }
            _ => {}
        }
    }
    if verts.is_empty() || faces.is_empty() {
        return Err(format!("OBJ vazio ou sem faces: {}", path.display()));
    }
    if up_axis.eq_ignore_ascii_case("y") {
        verts = verts.into_iter().map(gltf_to_blender).collect();
    }
    let vert = |i: usize| {
        verts
            .get(i)
            .copied()
            .ok_or(format!("índice de vértice fora do OBJ: {}", i + 1))
    };
    let (positions, uv, indices) = if !uvs.is_empty() {
        let (mut pos, mut uv, mut idx, mut cache) = (vec![], vec![], vec![], HashMap::new());
        for tri in &faces {
            for &(vi, ti) in tri {
                let at = match cache.get(&(vi, ti)) {
                    Some(&at) => at,
                    None => {
                        let at = pos.len() as u32;
                        cache.insert((vi, ti), at);
                        pos.push(vert(vi)?);
                        uv.push(match ti {
                            Some(t) => *uvs.get(t).ok_or("índice de UV fora do OBJ")?,
                            None => [0.0, 0.0],
                        });
                        at
                    }
                };
                idx.push(at);
            }
        }
        (pos, Some(uv), idx)
    } else {
        let idx = faces.iter().flatten().map(|&(vi, _)| vi as u32).collect();
        (verts.clone(), None, idx)
    };
    Ok(vec![Prim {
        name: path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
        positions,
        normals_gltf: None,
        uv,
        indices,
        material: None,
        mode: json!(4),
        joints: vec![],
        weights: vec![],
    }])
}

/// Lê OBJ Sculta em peças `o`, mantendo seams de posição/UV/normal e ordem do winding.
pub fn load_sculta_obj(path: &Path, meters_per_unit: f64) -> Res<(Vec<Prim>, Vec<String>)> {
    if !meters_per_unit.is_finite() || meters_per_unit <= 0.0 {
        return Err("meters_per_unit deve ser positivo e finito".into());
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (mut v, mut vt, mut vn) = (
        Vec::<DVec3>::new(),
        Vec::<[f32; 2]>::new(),
        Vec::<DVec3>::new(),
    );
    let mut groups: Vec<(String, Option<Value>, Vec<ObjTriangle>)> = vec![];
    let mut name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("Sculta")
        .to_string();
    let mut material: Option<String> = None;
    let mut mtls = HashMap::<String, Value>::new();
    let parse_index = |s: &str, n: usize, what: &str| -> Res<Option<usize>> {
        if s.is_empty() {
            return Ok(None);
        }
        let x = s
            .parse::<i64>()
            .map_err(|_| format!("índice {what} inválido: {s}"))?;
        let i = if x > 0 { x - 1 } else { n as i64 + x };
        if i < 0 || i >= n as i64 {
            return Err(format!(
                "índice {what} fora do arquivo na face: {s} (total {n})"
            ));
        }
        Ok(Some(i as usize))
    };
    for (ln, line) in text.lines().enumerate() {
        let mut it = line.split_whitespace();
        let Some(tag) = it.next() else { continue };
        match tag {
            "o" | "g" => {
                let n = it.collect::<Vec<_>>().join(" ");
                if !n.is_empty() {
                    name = n;
                }
            }
            "v" => {
                let a = it
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("OBJ linha {}: {e}", ln + 1))?;
                if a.len() < 3 {
                    return Err(format!("OBJ linha {}: v incompleto", ln + 1));
                }
                v.push(DVec3::new(
                    a[0] * meters_per_unit,
                    a[1] * meters_per_unit,
                    a[2] * meters_per_unit,
                ));
                if !v.last().unwrap().is_finite() {
                    return Err(format!("OBJ linha {}: vértice não finito", ln + 1));
                }
            }
            "vt" => {
                let a = it
                    .map(str::parse::<f32>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("OBJ linha {}: {e}", ln + 1))?;
                if a.len() < 2 {
                    return Err(format!("OBJ linha {}: vt incompleto", ln + 1));
                }
                vt.push([a[0], 1.0 - a[1]]);
                if !vt.last().unwrap().iter().all(|x| x.is_finite()) {
                    return Err(format!("OBJ linha {}: UV não finito", ln + 1));
                }
            }
            "vn" => {
                let a = it
                    .map(str::parse::<f64>)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("OBJ linha {}: {e}", ln + 1))?;
                if a.len() < 3 {
                    return Err(format!("OBJ linha {}: vn incompleto", ln + 1));
                }
                vn.push(DVec3::new(a[0], a[1], a[2]));
                if !vn.last().unwrap().is_finite() {
                    return Err(format!("OBJ linha {}: normal não finita", ln + 1));
                }
            }
            "usemtl" => {
                material = Some(it.collect::<Vec<_>>().join(" "));
            }
            "mtllib" => {
                for lib in it {
                    if let Ok(src) =
                        std::fs::read_to_string(path.parent().unwrap_or(Path::new(".")).join(lib))
                    {
                        let mut cur = None;
                        for l in src.lines() {
                            let mut p = l.split_whitespace();
                            match p.next() {
                                Some("newmtl") => cur = Some(p.collect::<Vec<_>>().join(" ")),
                                Some("Kd") => {
                                    if let Some(n) = cur.clone() {
                                        let q = p
                                            .filter_map(|x| x.parse::<f64>().ok())
                                            .collect::<Vec<_>>();
                                        if q.len() == 3 {
                                            mtls.insert(n, serde_json::json!({"pbrMetallicRoughness":{"baseColorFactor":[q[0],q[1],q[2],1.0],"metallicFactor":0.0,"roughnessFactor":1.0}}));
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            "f" => {
                let row = it
                    .map(|s| -> Res<ObjCorner> {
                        let mut a = s.split('/');
                        let x = parse_index(a.next().unwrap_or(""), v.len(), "vertex")?
                            .ok_or("índice de vertex vazio")?;
                        let y = parse_index(a.next().unwrap_or(""), vt.len(), "UV")?;
                        let z = parse_index(a.next().unwrap_or(""), vn.len(), "normal")?;
                        Ok((x, y, z))
                    })
                    .collect::<Res<Vec<_>>>()?;
                if row.len() < 3 {
                    return Err(format!(
                        "OBJ linha {}: face com menos de 3 vértices",
                        ln + 1
                    ));
                }
                let face_material = material.as_ref().and_then(|m| mtls.get(m)).cloned();
                if groups
                    .last()
                    .is_none_or(|g| g.0 != name || g.1 != face_material)
                {
                    groups.push((name.clone(), face_material, vec![]));
                }
                for i in 1..row.len() - 1 {
                    groups
                        .last_mut()
                        .unwrap()
                        .2
                        .push([row[0], row[i], row[i + 1]]);
                }
            }
            _ => {}
        }
    }
    if groups.is_empty() {
        return Err(format!("OBJ sem faces: {}", path.display()));
    }
    let mut prims = vec![];
    for (part, material, faces) in groups {
        let mut pos = vec![];
        let mut uv = vec![];
        let mut norms = vec![];
        let mut indices = vec![];
        let mut cache = HashMap::<(usize, Option<usize>, Option<usize>), u32>::new();
        let mut has_uv = false;
        let mut has_norm = false;
        for face in faces {
            for token in face {
                let (vi, ti, ni) = token;
                has_uv |= ti.is_some();
                has_norm |= ni.is_some();
                let ix = *cache.entry((vi, ti, ni)).or_insert_with(|| {
                    let ix = pos.len() as u32;
                    pos.push(v[vi]);
                    uv.push(ti.map(|i| vt[i]).unwrap_or([0.0, 0.0]));
                    norms.push(
                        ni.map(|i| {
                            let n = vn[i];
                            [n.x as f32, n.z as f32, -n.y as f32]
                        })
                        .unwrap_or([0.0, 0.0, 1.0]),
                    );
                    ix
                });
                indices.push(ix);
            }
        }
        prims.push(Prim {
            name: part,
            positions: pos,
            normals_gltf: if has_norm { Some(norms) } else { None },
            uv: if has_uv { Some(uv) } else { None },
            indices,
            material,
            mode: json!(4),
            joints: vec![],
            weights: vec![],
        });
    }
    let warnings = validate_sculta_prims(&prims)?;
    Ok((prims, warnings))
}

/// Verificações por peça para malhas importadas: índices, degenerados e incidência de arestas.
pub fn validate_sculta_prims(prims: &[Prim]) -> Res<Vec<String>> {
    struct Topology {
        edges: HashMap<((i64, i64, i64), (i64, i64, i64)), usize>,
        deg: usize,
        usable: usize,
        triangles: usize,
        missing_uv: bool,
    }
    let mut by_piece = HashMap::<String, Topology>::new();
    for prim in prims {
        if prim.mode.as_u64().unwrap_or(4) != 4 {
            return Err(format!(
                "peça {}: modo GLB {} não é TRIANGLES",
                prim.name, prim.mode
            ));
        }
        if prim.indices.len() % 3 != 0 {
            return Err(format!(
                "peça {}: lista de índices não forma triângulos",
                prim.name
            ));
        }
        let entry = by_piece
            .entry(prim.name.clone())
            .or_insert_with(|| Topology {
                edges: HashMap::new(),
                deg: 0,
                usable: 0,
                triangles: 0,
                missing_uv: false,
            });
        entry.triangles += prim.indices.len() / 3;
        entry.missing_uv |= prim.uv.is_none();
        for p in &prim.positions {
            if !p.is_finite() {
                return Err(format!("peça {}: posição não finita", prim.name));
            }
        }
        for tri in prim.indices.chunks_exact(3) {
            if tri.iter().any(|&i| i as usize >= prim.positions.len()) {
                return Err(format!(
                    "peça {}: índice {} fora de {} vértices",
                    prim.name,
                    tri.iter()
                        .find(|&&i| i as usize >= prim.positions.len())
                        .unwrap(),
                    prim.positions.len()
                ));
            }
            let p = [
                prim.positions[tri[0] as usize],
                prim.positions[tri[1] as usize],
                prim.positions[tri[2] as usize],
            ];
            if (p[1] - p[0]).cross(p[2] - p[0]).length_squared() < 1e-20 {
                entry.deg += 1;
                continue;
            }
            entry.usable += 1;
            let key = |q: DVec3| {
                (
                    (q.x * 1e6).round() as i64,
                    (q.y * 1e6).round() as i64,
                    (q.z * 1e6).round() as i64,
                )
            };
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let (a, b) = (key(p[a]), key(p[b]));
                *entry
                    .edges
                    .entry(if a < b { (a, b) } else { (b, a) })
                    .or_default() += 1;
            }
        }
    }
    let mut names = by_piece.keys().cloned().collect::<Vec<_>>();
    names.sort();
    let mut warnings = Vec::new();
    for name in names {
        let t = &by_piece[&name];
        if t.usable == 0 {
            return Err(format!(
                "peça {name}: nenhum triângulo utilizável ({} degenerados)",
                t.deg
            ));
        }
        let topology = if !t.edges.is_empty() && t.edges.values().all(|&n| n == 2) {
            "fechada"
        } else if t.edges.values().any(|&n| n > 2) {
            "não-manifold"
        } else {
            "painel/aberta"
        };
        warnings.push(format!(
            "peça {name}: {} triângulos utilizáveis, topologia {topology}",
            t.usable
        ));
        if t.deg > 0 {
            warnings.push(format!("peça {name}: {} triângulos degenerados", t.deg));
        }
        if t.missing_uv {
            warnings.push(format!("peça {name}: sem UV em uma ou mais primitivas"));
        }
    }
    Ok(warnings)
}

fn dvec(v: &Value, what: &str) -> Res<DVec3> {
    let n = nums(v);
    if n.len() != 3 {
        return Err(format!("{what} precisa de [x, y, z]"));
    }
    Ok(DVec3::new(n[0], n[1], n[2]))
}

/// Expande template 'humano' e espelhamento .L -> .R em lista validada de ossos.
pub fn resolve_bones(spec: &Value) -> Res<Vec<Bone>> {
    let raw = match spec.get("template") {
        Some(t) if t == "humano" => humanoid_bones(spec.get("points").unwrap_or(&json!({})))?,
        Some(_) => return Err("template desconhecido (só 'humano')".into()),
        None => spec["bones"].as_array().cloned().unwrap_or_default(),
    };
    if raw.is_empty() {
        return Err("spec sem 'bones' nem 'template'".into());
    }
    let mut bones = vec![];
    for b in &raw {
        let name = b["name"].as_str().ok_or("osso sem 'name'")?.to_string();
        bones.push(Bone {
            parent: b["parent"]
                .as_str()
                .filter(|p| !p.is_empty())
                .map(String::from),
            head: dvec(&b["head"], &format!("head de {name}"))?,
            tail: dvec(&b["tail"], &format!("tail de {name}"))?,
            name,
        });
    }
    if spec
        .get("mirror")
        .map_or(true, |m| m.as_bool().unwrap_or(true))
    {
        let flip = |n: &str| {
            n.strip_suffix(".L")
                .map_or(n.to_string(), |s| format!("{s}.R"))
        };
        let names: HashSet<String> = bones.iter().map(|b| b.name.clone()).collect();
        let mirrored: Vec<Bone> = bones
            .iter()
            .filter(|b| b.name.ends_with(".L") && !names.contains(&flip(&b.name)))
            .map(|b| Bone {
                name: flip(&b.name),
                parent: b.parent.as_deref().map(flip),
                head: DVec3::new(-b.head.x, b.head.y, b.head.z),
                tail: DVec3::new(-b.tail.x, b.tail.y, b.tail.z),
            })
            .collect();
        bones.extend(mirrored);
    }
    let mut seen = HashSet::new();
    for b in &bones {
        if !seen.insert(b.name.clone()) {
            return Err(format!("osso duplicado: {}", b.name));
        }
        if (b.tail - b.head).length() < 1e-5 {
            return Err(format!("osso {} com comprimento zero", b.name));
        }
    }
    for b in &bones {
        if let Some(p) = &b.parent {
            if !seen.contains(p) {
                return Err(format!("pai '{p}' de {} não existe", b.name));
            }
        }
    }
    Ok(bones)
}

/// Pesos por distância ao segmento do osso + difusão laplaciana nas arestas; top-4 normalizado.
pub fn compute_skin_weights(
    positions: &[DVec3],
    indices: &[u32],
    bones: &[Bone],
    smooth_iters: usize,
    smooth_alpha: f64,
    falloff_power: f64,
) -> (Vec<[u16; 4]>, Vec<[f32; 4]>) {
    let (n, nb) = (positions.len(), bones.len());
    let scale: Vec<f64> = bones
        .iter()
        .map(|b| ((b.tail - b.head).length() * 0.35).max(0.02))
        .collect();
    let mut dists = vec![0.0; n * nb];
    for (j, b) in bones.iter().enumerate() {
        let v = b.tail - b.head;
        let len_sq = v.length_squared();
        for (i, p) in positions.iter().enumerate() {
            let t = ((*p - b.head).dot(v) / len_sq).clamp(0.0, 1.0);
            dists[i * nb + j] = (*p - (b.head + v * t)).length();
        }
    }
    let mut w: Vec<f64> = dists
        .iter()
        .enumerate()
        .map(|(k, d)| 1.0 / ((d / scale[k % nb]).powf(falloff_power) + 1e-6))
        .collect();
    for row in w.chunks_mut(nb) {
        let s: f64 = row.iter().sum();
        row.iter_mut().for_each(|x| *x /= s);
    }
    // arestas únicas (a < b), na ordem do np.unique
    let edges: Vec<(usize, usize)> = indices[..indices.len() / 3 * 3]
        .chunks_exact(3)
        .flat_map(|t| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])])
        .map(|(a, b)| (a.min(b) as usize, a.max(b) as usize))
        .filter(|&(a, b)| a != b && b < n)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if smooth_iters > 0 && !edges.is_empty() {
        let mut deg = vec![0.0; n];
        for &(a, b) in &edges {
            deg[a] += 1.0;
            deg[b] += 1.0;
        }
        for _ in 0..smooth_iters {
            let mut acc = vec![0.0; n * nb];
            for &(a, b) in &edges {
                (0..nb).for_each(|j| acc[a * nb + j] += w[b * nb + j]);
            }
            for &(a, b) in &edges {
                (0..nb).for_each(|j| acc[b * nb + j] += w[a * nb + j]);
            }
            for i in (0..n).filter(|&i| deg[i] > 0.0) {
                for j in 0..nb {
                    let avg = acc[i * nb + j] / deg[i];
                    w[i * nb + j] = (1.0 - smooth_alpha) * w[i * nb + j] + smooth_alpha * avg;
                }
            }
        }
    }
    let k = nb.min(4);
    let mut joints = vec![[0u16; 4]; n];
    let mut weights = vec![[0f32; 4]; n];
    for i in 0..n {
        let row = &w[i * nb..(i + 1) * nb];
        let mut order: Vec<usize> = (0..nb).collect();
        order.sort_by(|a, b| row[*b].total_cmp(&row[*a]));
        let mut top: Vec<(usize, f64)> = order[..k]
            .iter()
            .map(|&j| (j, if row[j] >= 0.01 { row[j] } else { 0.0 }))
            .collect();
        let mut sum: f64 = top.iter().map(|t| t.1).sum();
        if sum < 1e-6 {
            let d = &dists[i * nb..(i + 1) * nb];
            let best = (0..nb).min_by(|a, b| d[*a].total_cmp(&d[*b])).unwrap_or(0);
            top.iter_mut().for_each(|t| t.1 = 0.0);
            top[0] = (best, 1.0);
            sum = 1.0;
        }
        for (s, (j, x)) in top.into_iter().enumerate() {
            joints[i][s] = j as u16;
            weights[i][s] = (x / sum) as f32;
        }
    }
    (joints, weights)
}

struct Glb {
    buf: Vec<u8>,
    views: Vec<Value>,
    accessors: Vec<Value>,
}

impl Glb {
    fn view(&mut self, raw: &[u8], target: Option<u32>) -> usize {
        while self.buf.len() % 4 != 0 {
            self.buf.push(0);
        }
        let mut bv = json!({"buffer": 0, "byteOffset": self.buf.len(), "byteLength": raw.len()});
        if let Some(t) = target {
            bv["target"] = json!(t);
        }
        self.buf.extend_from_slice(raw);
        self.views.push(bv);
        self.views.len() - 1
    }

    /// rows: elementos com `ncomp` componentes já em bytes little-endian; min/max só para float.
    fn accessor(
        &mut self,
        raw: Vec<u8>,
        count: usize,
        comp: u32,
        kind: &str,
        target: Option<u32>,
        minmax: Option<(Vec<f64>, Vec<f64>)>,
    ) -> usize {
        let bv = self.view(&raw, target);
        let mut acc =
            json!({"bufferView": bv, "componentType": comp, "count": count, "type": kind});
        if let Some((lo, hi)) = minmax {
            acc["min"] = json!(lo);
            acc["max"] = json!(hi);
        }
        self.accessors.push(acc);
        self.accessors.len() - 1
    }
}

fn f32_bytes<const N: usize>(rows: &[[f32; N]]) -> Vec<u8> {
    rows.iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn pad4(mut data: Vec<u8>, pad: u8) -> Vec<u8> {
    while data.len() % 4 != 0 {
        data.push(pad);
    }
    data
}

/// Exporta um glTF 2.0 binário (.glb) com skeleton + skinning.
pub fn export_rigged_glb(
    out_path: &Path,
    prims: &[Prim],
    bones: &[Bone],
    src: Option<(&Value, &[u8])>,
    rig_name: &str,
) -> Res<()> {
    let mut g = Glb {
        buf: vec![],
        views: vec![],
        accessors: vec![],
    };
    let mut out = json!({
        "asset": {"version": "2.0", "generator": "MVP-animation native_rig"},
        "scene": 0,
        "scenes": [{"name": rig_name, "nodes": []}],
        "nodes": [], "meshes": [], "skins": [], "buffers": [], "bufferViews": [], "accessors": [],
    });
    let mut has_materials = false;
    if let Some((src_gltf, src_bin)) = src {
        if let Some(images) = src_gltf["images"].as_array() {
            let mut map = HashMap::new();
            let mut new_images = vec![];
            for img in images {
                let mut copy = img.clone();
                if let Some(old) = img["bufferView"].as_u64() {
                    let idx = match map.get(&old) {
                        Some(&i) => i,
                        None => {
                            let bv = &src_gltf["bufferViews"][old as usize];
                            let o = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
                            let l = bv["byteLength"].as_u64().unwrap_or(0) as usize;
                            let i =
                                g.view(src_bin.get(o..o + l).ok_or("imagem fora do buffer")?, None);
                            map.insert(old, i);
                            i
                        }
                    };
                    copy["bufferView"] = json!(idx);
                }
                new_images.push(copy);
            }
            out["images"] = Value::Array(new_images);
        }
        for key in [
            "samplers",
            "textures",
            "materials",
            "extensionsUsed",
            "extensionsRequired",
        ] {
            if let Some(v) = src_gltf.get(key) {
                out[key] = v.clone();
                has_materials |= key == "materials";
            }
        }
    }
    let mut inline_material_ids = HashMap::<String, u32>::new();
    if src.is_none() {
        let mut mats = vec![];
        for prim in prims {
            if let Some(m) = prim.material.as_ref().filter(|m| m.is_object()) {
                let key = serde_json::to_string(m).map_err(|e| e.to_string())?;
                if !inline_material_ids.contains_key(&key) {
                    let id = mats.len() as u32;
                    inline_material_ids.insert(key, id);
                    mats.push(m.clone());
                }
            }
        }
        if !mats.is_empty() {
            out["materials"] = Value::Array(mats);
            has_materials = true;
        }
    }
    let index: HashMap<&str, usize> = bones
        .iter()
        .enumerate()
        .map(|(i, b)| (b.name.as_str(), i))
        .collect();
    let heads: Vec<DVec3> = bones
        .iter()
        .map(|b| f32x3(blender_to_gltf(b.head)))
        .collect();
    let tails: Vec<[f32; 3]> = bones.iter().map(|b| blender_to_gltf(b.tail)).collect();
    let rots: Vec<DMat3> = (0..bones.len())
        .map(|i| bone_frame(f32x3(tails[i]) - heads[i]))
        .collect();
    let mut nodes: Vec<Value> = vec![];
    let mut roots = vec![];
    for (i, b) in bones.iter().enumerate() {
        let (t, r) = match &b.parent {
            Some(p) => {
                let pi = index[p.as_str()];
                (
                    rots[pi].transpose() * (heads[i] - heads[pi]),
                    rots[pi].transpose() * rots[i],
                )
            }
            None => {
                roots.push(i);
                (heads[i], rots[i])
            }
        };
        nodes.push(json!({
            "name": b.name,
            "translation": [t.x, t.y, t.z],
            "rotation": mat3_to_quat_xyzw(&r),
            "extras": {"tail_gltf": tails[i].map(|v| v as f64)},
        }));
    }
    for (i, b) in bones.iter().enumerate() {
        if let Some(p) = &b.parent {
            let node = nodes[index[p.as_str()]].as_object_mut().unwrap();
            node.entry("children")
                .or_insert(json!([]))
                .as_array_mut()
                .unwrap()
                .push(json!(i));
        }
    }
    let ibms: Vec<[f32; 16]> = (0..bones.len())
        .map(|i| {
            let inv = rots[i].transpose();
            let mut m = DMat4::from_mat3(inv);
            m.w_axis = (-(inv * heads[i])).extend(1.0);
            m.to_cols_array().map(|v| v as f32)
        })
        .collect();
    let ibm = g.accessor(f32_bytes(&ibms), ibms.len(), 5126, "MAT4", None, None);
    let mut skin = json!({"name": rig_name, "joints": (0..bones.len()).collect::<Vec<_>>(), "inverseBindMatrices": ibm});
    if roots.len() == 1 {
        skin["skeleton"] = json!(roots[0]);
    }
    out["skins"] = json!([skin]);
    let arm = nodes.len();
    nodes.push(json!({"name": rig_name, "children": roots}));
    let mut mesh_prims = vec![];
    for prim in prims {
        let pos: Vec<[f32; 3]> = prim.positions.iter().map(|p| blender_to_gltf(*p)).collect();
        let lo = (0..3)
            .map(|c| pos.iter().map(|p| p[c]).fold(f32::INFINITY, f32::min) as f64)
            .collect();
        let hi = (0..3)
            .map(|c| pos.iter().map(|p| p[c]).fold(f32::NEG_INFINITY, f32::max) as f64)
            .collect();
        let minmax = if pos.is_empty() { None } else { Some((lo, hi)) };
        let mut attrs = Map::new();
        attrs.insert(
            "POSITION".into(),
            json!(g.accessor(
                f32_bytes(&pos),
                pos.len(),
                5126,
                "VEC3",
                Some(34962),
                minmax
            )),
        );
        if let Some(n) = &prim.normals_gltf {
            attrs.insert(
                "NORMAL".into(),
                json!(g.accessor(f32_bytes(n), n.len(), 5126, "VEC3", Some(34962), None)),
            );
        }
        if let Some(uv) = &prim.uv {
            attrs.insert(
                "TEXCOORD_0".into(),
                json!(g.accessor(f32_bytes(uv), uv.len(), 5126, "VEC2", Some(34962), None)),
            );
        }
        let joints: Vec<u8> = prim
            .joints
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        attrs.insert(
            "JOINTS_0".into(),
            json!(g.accessor(joints, prim.joints.len(), 5123, "VEC4", Some(34962), None)),
        );
        attrs.insert(
            "WEIGHTS_0".into(),
            json!(g.accessor(
                f32_bytes(&prim.weights),
                prim.weights.len(),
                5126,
                "VEC4",
                Some(34962),
                None
            )),
        );
        let idx = if pos.len() <= 65535 {
            let raw = prim
                .indices
                .iter()
                .flat_map(|&i| (i as u16).to_le_bytes())
                .collect();
            g.accessor(raw, prim.indices.len(), 5123, "SCALAR", Some(34963), None)
        } else {
            let raw = prim.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
            g.accessor(raw, prim.indices.len(), 5125, "SCALAR", Some(34963), None)
        };
        let mut p = json!({"attributes": attrs, "indices": idx, "mode": prim.mode});
        if let Some(m) = prim
            .material
            .as_ref()
            .filter(|m| !m.is_null() && has_materials)
        {
            if src.is_none() && m.is_object() {
                let key = serde_json::to_string(m).map_err(|e| e.to_string())?;
                if let Some(id) = inline_material_ids.get(&key) {
                    p["material"] = json!(id);
                }
            } else {
                p["material"] = m.clone();
            }
        }
        mesh_prims.push(p);
    }
    out["meshes"] = json!([{"name": format!("{rig_name}_mesh"), "primitives": mesh_prims}]);
    let mesh_node = nodes.len();
    nodes.push(json!({"name": format!("{rig_name}_mesh"), "mesh": 0, "skin": 0}));
    out["scenes"][0]["nodes"] = json!([arm, mesh_node]);
    out["nodes"] = Value::Array(nodes);
    let bin = pad4(std::mem::take(&mut g.buf), 0);
    out["buffers"] = json!([{"byteLength": bin.len()}]);
    out["bufferViews"] = Value::Array(g.views);
    out["accessors"] = Value::Array(g.accessors);
    let text = pad4(serde_json::to_vec(&out).map_err(|e| e.to_string())?, b' ');
    let total = 12 + 8 + text.len() + 8 + bin.len();
    let mut file = Vec::with_capacity(total);
    for v in [
        GLTF_MAGIC,
        GLTF_VERSION,
        total as u32,
        text.len() as u32,
        CHUNK_JSON,
    ] {
        file.extend_from_slice(&v.to_le_bytes());
    }
    file.extend_from_slice(&text);
    file.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    file.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    file.extend_from_slice(&bin);
    if let Some(dir) = out_path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(out_path, file).map_err(|e| format!("{}: {e}", out_path.display()))
}

/// Salva <modelo>.perfil.json compatível com load_profile (Rust e Python).
pub fn write_profile(model_path: &Path, bones: &[Bone]) -> Res<PathBuf> {
    let map: Map<String, Value> = bones
        .iter()
        .map(|b| {
            let d = b.tail - b.head;
            (b.name.clone(), json!({"dir": [round_to(d.x, 6), round_to(d.y, 6), round_to(d.z, 6)], "x": round_to(b.head.x, 6)}))
        })
        .collect();
    let mtime = crate::py_mtime(model_path).map_err(|e| e.to_string())?;
    let payload = json!({"mtime": mtime, "bones": map});
    let path = model_path.with_file_name(format!(
        "{}.perfil.json",
        model_path.file_name().unwrap_or_default().to_string_lossy()
    ));
    let mut text = vec![];
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
    serde::Serialize::serialize(
        &payload,
        &mut serde_json::Serializer::with_formatter(&mut text, fmt),
    )
    .map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

pub struct RigResult {
    pub output: PathBuf,
    pub profile: PathBuf,
    pub bones: usize,
    pub vertices: usize,
    pub primitives: usize,
    pub warnings: Vec<String>,
}

/// Cria o rig completo sem Blender a partir de uma spec .rig.json.
pub fn rig_native(spec_path: &Path, out_dir: Option<&Path>) -> Res<RigResult> {
    let root = crate::root();
    let spec = crate::read_json(spec_path)?;
    let name = spec["name"].as_str().ok_or("'name'")?;
    if !regex::Regex::new(r"^[\w-]+$").unwrap().is_match(name) {
        return Err("name só aceita letras, números, _ e -".into());
    }
    let model = root.join(spec["model"].as_str().ok_or("'model'")?);
    let model =
        crate::canon(&model).ok_or(format!("modelo não encontrado: {}", model.display()))?;
    let ext = model
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let sculta_import = spec
        .get("sculta_import")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let (src, mut prims, mut import_warnings) = match ext.as_str() {
        "glb" => {
            if sculta_import { let (g,b,p,w)=load_sculta_glb(&model)?;(Some((g,b)),p,w) }
            else { let (g,b,p)=load_glb(&model)?;(Some((g,b)),p,vec![]) }
        }
        "obj" if spec.get("sculta_meters_per_unit").is_some() => { let (p,w)=load_sculta_obj(&model,spec["sculta_meters_per_unit"].as_f64().ok_or("sculta_meters_per_unit inválido")?)?;(None,p,w) },
        "obj" => (None, load_obj(&model, spec["up"].as_str().unwrap_or("z"))?, vec![]),
        _ => return Err(format!(
            "modo sem Blender suporta .glb e .obj (recebido '.{ext}'); para .fbx/.blend use sem --sem-blender ou converta para .glb"
        )),
    };
    if sculta_import && ext == "glb" {
        for warning in validate_sculta_prims(&prims)? {
            if !import_warnings.contains(&warning) {
                import_warnings.push(warning);
            }
        }
    }
    let mut bones = resolve_bones(&spec)?;
    let body_bone_count = bones.len();
    let iters = spec["smooth_iters"].as_f64().unwrap_or(8.0) as usize;
    let alpha = spec["smooth_alpha"].as_f64().unwrap_or(0.45);
    let power = spec["falloff_power"].as_f64().unwrap_or(4.0);
    let light_parts: Vec<String> = spec["sculta_light_parts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .map(str::to_string)
        .collect();
    let mut cloth_meta = None;
    if !light_parts.is_empty() {
        let hips = bones
            .iter()
            .position(|b| b.name == "Hips")
            .ok_or("light_parts exige osso Hips na base")?;
        let selected: Vec<&Prim> = prims
            .iter()
            .filter(|p| light_parts.iter().any(|n| n.eq_ignore_ascii_case(&p.name)))
            .collect();
        let mut missing = vec![];
        for n in &light_parts {
            if !prims.iter().any(|p| n.eq_ignore_ascii_case(&p.name)) {
                missing.push(n.clone());
            }
        }
        if !missing.is_empty() {
            return Err(format!("peças light desconhecidas: {}", missing.join(", ")));
        }
        if selected.iter().any(|p| p.uv.is_none()) {
            import_warnings.push("uma ou mais peças light não possuem UV".into());
        }
        let all: Vec<DVec3> = selected
            .iter()
            .flat_map(|p| p.positions.iter().copied())
            .collect();
        let min = DVec3::new(
            all.iter().map(|p| p.x).fold(f64::INFINITY, f64::min),
            all.iter().map(|p| p.y).fold(f64::INFINITY, f64::min),
            all.iter().map(|p| p.z).fold(f64::INFINITY, f64::min),
        );
        let max = DVec3::new(
            all.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max),
            all.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max),
            all.iter().map(|p| p.z).fold(f64::NEG_INFINITY, f64::max),
        );
        let hips_pos = bones[hips].head;
        let top = hips_pos.z.max(max.z);
        let bottom = min.z.min(top - 0.05);
        let rx = ((max.x - min.x) * 0.5).max(0.025);
        let ry = ((max.y - min.y) * 0.5).max(0.025);
        let start = bones.len();
        for c in 0..12 {
            let a = std::f64::consts::TAU * c as f64 / 12.0;
            let root = DVec3::new(
                (min.x + max.x) * 0.5 + rx * a.cos(),
                (min.y + max.y) * 0.5 + ry * a.sin(),
                top,
            );
            let mut head = root;
            for j in 0..3 {
                let tail = DVec3::new(root.x, root.y, top - (top - bottom) * (j + 1) as f64 / 3.0);
                bones.push(Bone {
                    name: format!("Roupa_{c:02}_{j}"),
                    parent: Some(if j == 0 {
                        "Hips".to_string()
                    } else {
                        format!("Roupa_{c:02}_{}", j - 1)
                    }),
                    head,
                    tail,
                });
                head = tail;
            }
        }
        let mut legs = vec![];
        for side in ["L", "R"] {
            let upper = format!("UpperLeg.{side}");
            let lower = format!("LowerLeg.{side}");
            if bones.iter().any(|b| b.name == upper) && bones.iter().any(|b| b.name == lower) {
                legs.push(json!([upper, lower, 0.08]));
            }
        }
        cloth_meta = Some(json!({"hips":"Hips","legs":legs,"height":top-bottom}));
        let cloth_bones = bones[start..].to_vec();
        for p in prims
            .iter_mut()
            .filter(|p| light_parts.iter().any(|n| n.eq_ignore_ascii_case(&p.name)))
        {
            let (j, w) =
                compute_skin_weights(&p.positions, &p.indices, &cloth_bones, iters, alpha, power);
            p.joints = j.into_iter().map(|r| r.map(|i| i + start as u16)).collect();
            p.weights = w;
        }
    }
    if !prims.is_empty() {
        let zs = prims.iter().flat_map(|p| p.positions.iter().map(|v| v.z));
        let min = zs.clone().fold(f64::INFINITY, f64::min);
        let max = zs.fold(f64::NEG_INFINITY, f64::max);
        let bh = bones
            .iter()
            .map(|b| b.head.z.max(b.tail.z))
            .fold(f64::NEG_INFINITY, f64::max)
            - bones
                .iter()
                .map(|b| b.head.z.min(b.tail.z))
                .fold(f64::INFINITY, f64::min);
        let mh = max - min;
        if bh > 1e-5 && mh > 1e-5 && (mh / bh < 0.15 || mh / bh > 6.0) {
            import_warnings.push(format!(
                "escala possivelmente incompatível: peça {} altura {:.4} m, base {:.4} m",
                prims[0].name, mh, bh
            ));
        }
    }
    let mut vertices = 0;
    for prim in prims.iter_mut() {
        if prim.joints.is_empty() {
            (prim.joints, prim.weights) = compute_skin_weights(
                &prim.positions,
                &prim.indices,
                &bones[..body_bone_count],
                iters,
                alpha,
                power,
            );
        }
        vertices += prim.positions.len();
    }
    let target = out_dir
        .map(Path::to_path_buf)
        .unwrap_or(root.join("models"));
    std::fs::create_dir_all(&target).map_err(|e| e.to_string())?;
    let target = crate::canon(&target).unwrap_or(target);
    let out_path = target.join(format!("{name}.glb"));
    if out_path == model {
        return Err(format!(
            "a saída não pode sobrescrever o modelo de entrada: {}",
            model.display()
        ));
    }
    if out_path.parent() != Some(target.as_path()) {
        return Err(format!(
            "caminho fora da pasta permitida: {}",
            out_path.display()
        ));
    }
    if out_path.exists() && !spec["overwrite"].as_bool().unwrap_or(false) {
        return Err(format!(
            "{} já existe; use outro name ou \"overwrite\": true",
            out_path.display()
        ));
    }
    export_rigged_glb(
        &out_path,
        &prims,
        &bones,
        src.as_ref().map(|(g, b)| (g, b.as_slice())),
        name,
    )?;
    let profile = write_profile(&out_path, &bones)?;
    let sidecar = out_path.with_file_name(format!(
        "{}.bones.json",
        out_path.file_name().unwrap_or_default().to_string_lossy()
    ));
    let mut meta = if sculta_import {
        json!({})
    } else {
        crate::read_json(&sidecar).unwrap_or_else(|_| json!({}))
    };
    if let Some(info) = cloth_meta {
        meta["_cloth"] = json!(serde_json::to_string(&info).map_err(|e| e.to_string())?);
    } else if let Some(map) = meta.as_object_mut() {
        map.remove("_cloth");
    }
    if meta.as_object().is_some_and(|m| !m.is_empty()) {
        std::fs::write(
            &sidecar,
            serde_json::to_vec_pretty(&meta).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("{}: {e}", sidecar.display()))?;
    } else if sidecar.exists() {
        std::fs::remove_file(&sidecar).map_err(|e| format!("{}: {e}", sidecar.display()))?;
    }
    Ok(RigResult {
        output: out_path,
        profile,
        bones: bones.len(),
        vertices,
        primitives: prims.len(),
        warnings: import_warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_obj(contents: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "sculta-{}-{}.obj",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&p, contents).unwrap();
        p
    }

    #[test]
    fn sculta_closed_box_with_uv_seams_is_closed_and_keeps_winding() {
        let p=temp_obj("o box\nv 0 0 0\nv 1 0 0\nv 1 2 0\nv 0 2 0\nv 0 0 3\nv 1 0 3\nv 1 2 3\nv 0 2 3\nvt 0 0\nvt 1 0\nvt 1 1\nf 1/1 3/2 2/3\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\nf 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n");
        let (ps, ws) = load_sculta_obj(&p, 1.0).unwrap();
        let _ = std::fs::remove_file(p);
        assert_eq!(ps.len(), 1);
        assert_eq!(ps[0].indices.len(), 36);
        assert!(ps[0].uv.is_some());
        assert!(ws.iter().any(|w| w.contains("fechada")));
        assert_eq!(&ps[0].indices[..3], &[0, 1, 2]);
    }

    #[test]
    fn sculta_open_panel_is_valid_and_bad_index_is_error() {
        let p = temp_obj("o painel\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n");
        let (ps, ws) = load_sculta_obj(&p, 0.01).unwrap();
        assert_eq!(ps[0].positions[1].x, 0.01);
        assert!(ws.iter().any(|w| w.contains("aberta")));
        let _ = std::fs::remove_file(p);
        let p = temp_obj("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n");
        assert!(load_sculta_obj(&p, 1.0).is_err());
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn sculta_asymmetric_obj_and_glb_match_without_winding_flip() {
        let obj = temp_obj("o assimetrica\nv 0 0 0\nv 2 0 0\nv 0 3 5\nf 1 2 3\n");
        let (op, _) = load_sculta_obj(&obj, 1.0).unwrap();
        let glb = obj.with_extension("glb");
        let prim = Prim {
            name: "assimetrica".into(),
            positions: vec![DVec3::ZERO, DVec3::X * 2.0, DVec3::new(0.0, 3.0, 5.0)],
            normals_gltf: None,
            uv: None,
            indices: vec![0, 1, 2],
            material: None,
            mode: json!(4),
            joints: vec![[0; 4]; 3],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; 3],
        };
        let bone = Bone {
            name: "Hips".into(),
            parent: None,
            head: DVec3::ZERO,
            tail: DVec3::Z,
        };
        export_rigged_glb(&glb, &[prim], &[bone], None, "fixture").unwrap();
        let (_, _, gp) = load_glb(&glb).unwrap();
        assert_eq!(op[0].indices, gp[0].indices);
        for (a, b) in op[0].positions.iter().zip(&gp[0].positions) {
            assert!((*a - *b).length() < 1e-6);
        }
        assert_eq!(&gp[0].indices[..3], &[0, 1, 2]);
        let _ = std::fs::remove_file(obj);
        let _ = std::fs::remove_file(glb);
    }

    #[test]
    fn sculta_glb_invalid_index_is_rejected_without_panic() {
        let path = std::env::temp_dir().join(format!("sculta-invalid-{}.glb", std::process::id()));
        let prim = Prim {
            name: "invalid".into(),
            positions: vec![DVec3::ZERO, DVec3::X, DVec3::Y],
            normals_gltf: None,
            uv: None,
            indices: vec![0, 1, 9],
            material: None,
            mode: json!(4),
            joints: vec![[0; 4]; 3],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; 3],
        };
        let bone = Bone {
            name: "Hips".into(),
            parent: None,
            head: DVec3::ZERO,
            tail: DVec3::Z,
        };
        export_rigged_glb(&path, &[prim], &[bone], None, "invalid").unwrap();
        let (_, _, loaded) = load_glb(&path).unwrap();
        assert!(validate_sculta_prims(&loaded).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn sculta_obj_material_primitives_aggregate_topology_and_negative_indices_are_local() {
        let obj=temp_obj("mtllib sculta-regression.mtl\no body\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\nusemtl red\nf -8 -7 -6\nf -8 -6 -5\nf -4 -3 -2\nf -4 -2 -1\nf -8 -7 -3\nf -8 -3 -4\nusemtl blue\nf -7 -6 -2\nf -7 -2 -3\nf -6 -5 -1\nf -6 -1 -2\nf -5 -8 -4\nf -5 -4 -1\no panel\nv 2 0 0\nv 3 0 0\nv 2 1 0\nf -3 -2 -1\n");
        let mtl = obj.with_file_name("sculta-regression.mtl");
        std::fs::write(&mtl, "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n").unwrap();
        let (prims, warnings) = load_sculta_obj(&obj, 1.0).unwrap();
        assert_eq!(prims.len(), 3);
        assert_eq!(prims[0].name, "body");
        assert_eq!(prims[1].name, "body");
        assert!(prims[0].material.is_some() && prims[1].material.is_some());
        assert!(warnings.iter().any(|w| w.contains("peça body")
            && w.contains("12 triângulos utilizáveis")
            && w.contains("fechada")));
        assert_eq!(prims[2].name, "panel");
        assert_eq!(prims[2].positions[0], DVec3::new(2.0, 0.0, 0.0));
        let _ = std::fs::remove_file(obj);
        let _ = std::fs::remove_file(mtl);
    }

    #[test]
    fn sculta_glb_rejects_non_triangle_mode_and_copies_material_extensions() {
        let path = std::env::temp_dir().join(format!("sculta-mode-{}.glb", std::process::id()));
        let prim = Prim {
            name: "mode".into(),
            positions: vec![DVec3::ZERO, DVec3::X, DVec3::Y],
            normals_gltf: None,
            uv: None,
            indices: vec![0, 1, 2],
            material: None,
            mode: json!(1),
            joints: vec![[0; 4]; 3],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; 3],
        };
        let bone = Bone {
            name: "Hips".into(),
            parent: None,
            head: DVec3::ZERO,
            tail: DVec3::Z,
        };
        export_rigged_glb(&path, &[prim], &[bone.clone()], None, "mode").unwrap();
        assert!(load_sculta_glb(&path).err().unwrap().contains("TRIANGLES"));
        let _ = std::fs::remove_file(&path);

        let path =
            std::env::temp_dir().join(format!("sculta-extension-{}.glb", std::process::id()));
        let src = json!({"extensionsUsed":["KHR_materials_transmission"],"extensionsRequired":["KHR_materials_transmission"],"materials":[{"extensions":{"KHR_materials_transmission":{"transmissionFactor":0.5}}}]});
        let prim = Prim {
            name: "extension".into(),
            positions: vec![DVec3::ZERO, DVec3::X, DVec3::Y],
            normals_gltf: None,
            uv: None,
            indices: vec![0, 1, 2],
            material: Some(json!(0)),
            mode: json!(4),
            joints: vec![[0; 4]; 3],
            weights: vec![[1.0, 0.0, 0.0, 0.0]; 3],
        };
        export_rigged_glb(&path, &[prim], &[bone], Some((&src, &[])), "extension").unwrap();
        let (g, _, _) = load_glb(&path).unwrap();
        assert_eq!(g["extensionsUsed"][0], "KHR_materials_transmission");
        assert_eq!(g["extensionsRequired"][0], "KHR_materials_transmission");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn quat_of_identity_and_bone_frame_is_rotation() {
        assert_eq!(mat3_to_quat_xyzw(&DMat3::IDENTITY), [0.0, 0.0, 0.0, 1.0]);
        let m = bone_frame(DVec3::new(0.3, -0.2, 0.9));
        assert!((m.determinant() - 1.0).abs() < 1e-12);
        assert!((m.y_axis - DVec3::new(0.3, -0.2, 0.9).normalize()).length() < 1e-12);
    }
}
