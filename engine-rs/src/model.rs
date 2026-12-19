//! Modelo rigado lido de um .glb (pose de repouso), em eixos do armature/Blender: Z cima, personagem olha -Y.
//! Tudo que o pipeline nativo precisa: ossos (cabeça/cauda/pai), malha na pose de repouso e pesos.
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use glam::{DMat4, DVec3};
use serde_json::Value;

use crate::rig::{node_matrix, parse_glb, read_accessor};
use crate::spec::Res;

#[derive(Clone, Debug)]
pub struct RestBone {
    pub name: String,
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub head: DVec3,
    pub tail: DVec3,
    /// índice do nó no glTF de origem
    pub node: usize,
    /// matriz de mundo do nó na pose de repouso, em espaço glTF (Y cima)
    pub rest_world_gltf: DMat4,
}

pub struct Model {
    /// .glb lido (o modelo pedido pela spec pode ser .blend/.fbx: aí é o .glb ao lado)
    pub glb: PathBuf,
    pub bones: Vec<RestBone>,
    /// nome em minúsculas -> índice
    pub index: HashMap<String, usize>,
    /// ossos em ordem pai antes de filho
    pub order: Vec<usize>,
    /// vértices na pose de repouso (espaço do armature)
    pub positions: Vec<DVec3>,
    /// triângulos (índices em `positions`)
    pub triangles: Vec<[u32; 3]>,
    /// influências por vértice (JOINTS_0.., WEIGHTS_0..): (osso, peso)
    pub skin: Vec<Vec<(usize, f32)>>,
    pub gltf: Value,
    pub bin: Vec<u8>,
    /// arm.data["cloth"] do split ({hips, legs, height}), vindo do .bones.json; None = sem roupa light
    pub cloth: Option<Value>,
}

/// glTF (Y cima, +Z frente) -> armature (Z cima, -Y frente)
pub fn to_arm(p: DVec3) -> DVec3 {
    DVec3::new(p.x, -p.z, p.y)
}

/// matriz de troca de eixos glTF -> armature (e a inversa é a transposta)
pub fn gltf_to_arm_matrix() -> DMat4 {
    DMat4::from_cols(DVec3::X.extend(0.0), DVec3::Z.extend(0.0), DVec3::NEG_Y.extend(0.0), glam::DVec4::W)
}

/// Caminho do .glb para um `model` da spec: o próprio .glb, ou `<stem>.glb` ao lado de um .blend/.fbx.
pub fn glb_for(root: &Path, model: &str) -> Res<PathBuf> {
    let path = root.join(model);
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let glb = if ext == "glb" { path.clone() } else { path.with_extension("glb") };
    if glb.is_file() {
        let mtime = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
        if ext != "glb" && mtime(&path) > mtime(&glb) {
            return Err(format!("{model} mudou depois do .glb: reconverta com `mvp export-glb {model}`"));
        }
        return Ok(glb);
    }
    if ext == "glb" {
        return Err(format!("modelo não encontrado: {model}"));
    }
    Err(format!("o motor nativo lê .glb: converta uma vez com `mvp export-glb {model}` (gera {})", glb.display()))
}

impl Model {
    pub fn bone(&self, name: &str) -> Option<usize> {
        self.index.get(&name.to_lowercase()).copied()
    }

    /// Altura do personagem (como `height` do compile.py).
    pub fn height(&self) -> f64 {
        self.bones.iter().map(|b| b.head.z.max(b.tail.z)).fold(0.0, f64::max)
    }

    pub fn load(glb: &Path) -> Res<Model> {
        let raw = std::fs::read(glb).map_err(|e| format!("{}: {e}", glb.display()))?;
        let (gltf, bin) = parse_glb(&raw, glb)?;
        let nodes = gltf["nodes"].as_array().cloned().unwrap_or_default();
        // matrizes de mundo e pai de cada nó
        let mut parent_of = vec![None; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            for c in n["children"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
                if let Some(slot) = parent_of.get_mut(c as usize) {
                    *slot = Some(i);
                }
            }
        }
        let mut world = vec![None::<DMat4>; nodes.len()];
        fn world_of(i: usize, nodes: &[Value], parent_of: &[Option<usize>], world: &mut [Option<DMat4>]) -> DMat4 {
            if let Some(m) = world[i] {
                return m;
            }
            let local = node_matrix(&nodes[i]);
            let m = match parent_of[i] {
                Some(p) => world_of(p, nodes, parent_of, world) * local,
                None => local,
            };
            world[i] = Some(m);
            m
        }
        // ossos = juntas de todas as skins, na ordem
        let mut bone_of_node: HashMap<usize, usize> = HashMap::new();
        let mut bones: Vec<RestBone> = vec![];
        for skin in gltf["skins"].as_array().into_iter().flatten() {
            for j in skin["joints"].as_array().into_iter().flatten().filter_map(Value::as_u64) {
                let j = j as usize;
                if bone_of_node.contains_key(&j) || j >= nodes.len() {
                    continue;
                }
                let w = world_of(j, &nodes, &parent_of, &mut world);
                bone_of_node.insert(j, bones.len());
                bones.push(RestBone {
                    name: nodes[j]["name"].as_str().unwrap_or("osso").to_string(),
                    parent: None,
                    children: vec![],
                    head: to_arm(w.w_axis.truncate()),
                    tail: DVec3::ZERO,
                    node: j,
                    rest_world_gltf: w,
                });
            }
        }
        if bones.is_empty() {
            return Err(format!("{}: GLB sem skin/ossos; rigue antes (app/mvp com .rig.json)", glb.display()));
        }
        for b in 0..bones.len() {
            let mut up = parent_of[bones[b].node];
            while let Some(p) = up {
                if let Some(&pb) = bone_of_node.get(&p) {
                    bones[b].parent = Some(pb);
                    bones[pb].children.push(b);
                    break;
                }
                up = parent_of[p];
            }
        }
        // cauda: bones.json do export do Blender > extras.tail_gltf do rig nativo > média dos filhos > prolonga o pai
        let sidecar = glb.with_file_name(format!("{}.bones.json", glb.file_name().unwrap_or_default().to_string_lossy()));
        let tails = crate::read_json(&sidecar).ok();
        for b in 0..bones.len() {
            let node = &nodes[bones[b].node];
            let from_sidecar = tails.as_ref().and_then(|t| t[&bones[b].name]["tail"].as_array().cloned());
            let from_extras = node["extras"]["tail_gltf"].as_array().cloned();
            bones[b].tail = if let Some(t) = from_sidecar.filter(|t| t.len() == 3) {
                DVec3::new(t[0].as_f64().unwrap_or(0.0), t[1].as_f64().unwrap_or(0.0), t[2].as_f64().unwrap_or(0.0))
            } else if let Some(t) = from_extras.filter(|t| t.len() == 3) {
                to_arm(DVec3::new(t[0].as_f64().unwrap_or(0.0), t[1].as_f64().unwrap_or(0.0), t[2].as_f64().unwrap_or(0.0)))
            } else {
                let kids: Vec<DVec3> = bones[b].children.iter().filter(|&&c| !bones[c].name.starts_with("Roupa_")).map(|&c| bones[c].head).collect();
                if !kids.is_empty() && kids.iter().any(|k| (*k - bones[b].head).length() > 1e-4) {
                    kids.iter().copied().sum::<DVec3>() / kids.len() as f64
                } else {
                    // shortcut: ponta (mão, cabeça, dedo) sem cauda conhecida estende a direção do pai pela metade do comprimento
                    let dir = bones[b].parent.map(|p| bones[b].head - bones[p].head).filter(|d| d.length() > 1e-6).unwrap_or(DVec3::Z * 0.1);
                    bones[b].head + dir * 0.5
                }
            };
        }
        // malha: vértices na pose de repouso pela fórmula da skin (junta * IBM * v)
        let mut positions = vec![];
        let mut triangles = vec![];
        let mut skin_out = vec![];
        for node in nodes.iter() {
            let (Some(mesh), Some(skin_idx)) = (node["mesh"].as_u64(), node["skin"].as_u64()) else { continue };
            let skin = &gltf["skins"][skin_idx as usize];
            let joints: Vec<usize> = skin["joints"].as_array().into_iter().flatten().filter_map(Value::as_u64).map(|j| j as usize).collect();
            let ibms: Vec<DMat4> = match skin["inverseBindMatrices"].as_u64() {
                Some(a) => read_accessor(&gltf, &bin, a as usize)?.0.chunks_exact(16).map(|c| DMat4::from_cols_slice(c)).collect(),
                None => vec![DMat4::IDENTITY; joints.len()],
            };
            let bind: Vec<DMat4> = joints
                .iter()
                .zip(&ibms)
                .map(|(&j, ibm)| world_of(j, &nodes, &parent_of, &mut world) * *ibm)
                .collect();
            for prim in gltf["meshes"][mesh as usize]["primitives"].as_array().into_iter().flatten() {
                let attrs = &prim["attributes"];
                let (Some(p), Some(jt), Some(wt)) = (attrs["POSITION"].as_u64(), attrs["JOINTS_0"].as_u64(), attrs["WEIGHTS_0"].as_u64()) else {
                    continue; // shortcut: primitiva sem skin fica de fora do QA e das fotos
                };
                if prim["mode"].as_u64().unwrap_or(4) != 4 {
                    continue;
                }
                let pos = read_accessor(&gltf, &bin, p as usize)?.0;
                // Blender exporta >4 influências em JOINTS_1/WEIGHTS_1... (export_all_influences); cortar em 4 rasga a roupa
                let mut sets = vec![(read_accessor(&gltf, &bin, jt as usize)?.0, read_accessor(&gltf, &bin, wt as usize)?.0)];
                while let (Some(j), Some(w)) = (attrs[format!("JOINTS_{}", sets.len())].as_u64(), attrs[format!("WEIGHTS_{}", sets.len())].as_u64()) {
                    sets.push((read_accessor(&gltf, &bin, j as usize)?.0, read_accessor(&gltf, &bin, w as usize)?.0));
                }
                let base = positions.len() as u32;
                for (i, c) in pos.chunks_exact(3).enumerate() {
                    let v = DVec3::new(c[0], c[1], c[2]);
                    let mut rest = DVec3::ZERO;
                    let mut infl = vec![];
                    let mut total = 0.0;
                    for (jv, wv) in &sets {
                        for k in 0..4 {
                            let (j, w) = (jv[i * 4 + k] as usize, wv[i * 4 + k]);
                            if w <= 0.0 || j >= joints.len() {
                                continue;
                            }
                            rest += bind[j].transform_point3(v) * w;
                            total += w;
                            infl.push((bone_of_node[&joints[j]], w as f32));
                        }
                    }
                    positions.push(to_arm(if total > 0.0 { rest / total } else { v }));
                    skin_out.push(infl);
                }
                let count = pos.len() / 3;
                let idx: Vec<u32> = match prim["indices"].as_u64() {
                    Some(a) => read_accessor(&gltf, &bin, a as usize)?.0.into_iter().map(|v| v as u32).collect(),
                    None => (0..count as u32).collect(),
                };
                triangles.extend(idx.chunks_exact(3).map(|t| [base + t[0], base + t[1], base + t[2]]));
            }
        }
        let mut order = vec![];
        fn visit(b: usize, bones: &[RestBone], order: &mut Vec<usize>) {
            order.push(b);
            for &c in &bones[b].children {
                visit(c, bones, order);
            }
        }
        for b in 0..bones.len() {
            if bones[b].parent.is_none() {
                visit(b, &bones, &mut order);
            }
        }
        let cloth = tails.as_ref().and_then(|t| t["_cloth"].as_str()).and_then(|s| serde_json::from_str(s).ok());
        let index = bones.iter().enumerate().map(|(i, b)| (b.name.to_lowercase(), i)).collect();
        Ok(Model { glb: glb.to_path_buf(), bones, index, order, positions, triangles, skin: skin_out, gltf, bin, cloth })
    }

    /// perfil {"osso": {"dir", "x"}} igual ao do compile.py, para check_bones/semantic_rot.
    pub fn profile(&self) -> serde_json::Map<String, Value> {
        self.bones
            .iter()
            .map(|b| {
                let d = b.tail - b.head;
                (b.name.clone(), serde_json::json!({"dir": [d.x, d.y, d.z], "x": b.head.x}))
            })
            .collect()
    }
}
