//! End-to-end Sculta import -> native rig -> animation app contract.
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::Instant,
};

const BIN: &str = env!("CARGO_BIN_EXE_mvp");

struct Fixture {
    _tmp: tempfile::TempDir,
    root: PathBuf,
}
impl Fixture {
    fn new(label: &str) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join(label);
        fs::create_dir_all(root.join("models")).unwrap();
        fs::create_dir_all(root.join("specs")).unwrap();
        fs::create_dir_all(root.join("out")).unwrap();
        Self { _tmp: tmp, root }
    }
    fn command(&self, args: &[&str]) -> Output {
        Command::new(BIN)
            .args(args)
            .env("MVP_ROOT", &self.root)
            .output()
            .unwrap()
    }
}

fn base(dir: &Path, model: &Path) -> PathBuf {
    let p = dir.join("base.rig.json");
    fs::write(&p, json!({"name":"sculta_body","model":model,"template":"humano","overwrite":true,
        "points":{"quadril":[0,0,0.50],"pescoco":[0,0,0.82],"cabeca":[0,0,0.88],"topo_cabeca":[0,0,0.98],
        "ombro_e":[0.10,0,0.80],"cotovelo_e":[0.18,0,0.80],"pulso_e":[0.26,0,0.80],"ponta_mao_e":[0.33,0,0.80],
        "coxa_e":[0.06,0,0.49],"joelho_e":[0.06,-0.01,0.28],"tornozelo_e":[0.06,0,0.06],"ponta_pe_e":[0.06,-0.08,0.02]}}).to_string()).unwrap();
    p
}

// closed asymmetric body + named open garment panel (Sculta OBJ convention, Z up).
fn obj(path: &Path, bad: bool) {
    let s = "o Corpo\nv -12 -8 0\nv 12 -8 0\nv 12 8 0\nv -12 8 0\nv -8 -6 100\nv 16 -6 100\nv 16 8 100\nv -8 8 100\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\no Painel\nv 18 -10 65\nv 32 -10 65\nv 32 -10 90\nv 18 -10 90\nf 9 10 11 12\n";
    let s = if bad {
        s.replace("f 9 10 11 12", "f 9 10 999 12")
    } else {
        s.to_owned()
    };
    fs::write(path, s).unwrap();
}

fn glb_fixture(path: &Path) {
    let body: [[f32; 3]; 8] = [
        [-0.12, 0., -0.08],
        [0.12, 0., -0.08],
        [0.12, 0., 0.08],
        [-0.12, 0., 0.08],
        [-0.08, 1., -0.06],
        [0.16, 1., -0.06],
        [0.16, 1., 0.08],
        [-0.08, 1., 0.08],
    ];
    let panel: [[f32; 3]; 4] = [
        [0.18, 0.65, 0.1],
        [0.32, 0.65, 0.1],
        [0.32, 0.9, 0.1],
        [0.18, 0.9, 0.1],
    ];
    let faces: [u16; 36] = [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6,
        3, 0, 4, 3, 4, 7,
    ];
    let panel_i: [u16; 6] = [0, 1, 2, 0, 2, 3];
    let mut bin = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    fn add(
        data: &[u8],
        target: u32,
        count: usize,
        ty: &str,
        min: Option<[f32; 3]>,
        max: Option<[f32; 3]>,
        bin: &mut Vec<u8>,
        views: &mut Vec<Value>,
        acc: &mut Vec<Value>,
    ) -> usize {
        while bin.len() % 4 != 0 {
            bin.push(0)
        }
        let offset = bin.len();
        bin.extend(data);
        let vi = views.len();
        views.push(json!({"buffer":0,"byteOffset":offset,"byteLength":data.len(),"target":target}));
        let mut a = json!({"bufferView":vi,"componentType":if ty=="SCALAR"{5123}else{5126},"count":count,"type":ty});
        if let Some(v) = min {
            a["min"] = json!(v)
        }
        if let Some(v) = max {
            a["max"] = json!(v)
        }
        let ai = acc.len();
        acc.push(a);
        ai
    }
    let body_min = [-0.12, 0., -0.08];
    let body_max = [0.16, 1., 0.08];
    let bpos = add(
        &body
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        34962,
        8,
        "VEC3",
        Some(body_min),
        Some(body_max),
        &mut bin,
        &mut views,
        &mut accessors,
    );
    let bidx = add(
        &faces
            .chunks_exact(3)
            .flat_map(|tri| [tri[0], tri[2], tri[1]])
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        34963,
        36,
        "SCALAR",
        None,
        None,
        &mut bin,
        &mut views,
        &mut accessors,
    );
    let ppos = add(
        &panel
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        34962,
        4,
        "VEC3",
        Some([0.18, 0.65, 0.1]),
        Some([0.32, 0.9, 0.1]),
        &mut bin,
        &mut views,
        &mut accessors,
    );
    let pidx = add(
        &panel_i
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
        34963,
        6,
        "SCALAR",
        None,
        None,
        &mut bin,
        &mut views,
        &mut accessors,
    );
    let gltf = json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,1]}],"nodes":[{"mesh":0},{"mesh":1}],"meshes":[{"name":"Corpo","primitives":[{"attributes":{"POSITION":bpos},"indices":bidx}]},{"name":"Painel","primitives":[{"attributes":{"POSITION":ppos},"indices":pidx}]}],"buffers":[{"byteLength":bin.len()}],"bufferViews":views,"accessors":accessors});
    let mut j = serde_json::to_vec(&gltf).unwrap();
    while j.len() % 4 != 0 {
        j.push(b' ')
    }
    while bin.len() % 4 != 0 {
        bin.push(0)
    }
    let total = 12 + 8 + j.len() + 8 + bin.len();
    let mut out = Vec::new();
    out.extend(0x46546c67u32.to_le_bytes());
    out.extend(2u32.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((j.len() as u32).to_le_bytes());
    out.extend(0x4e4f534au32.to_le_bytes());
    out.extend(j);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(0x004e4942u32.to_le_bytes());
    out.extend(bin);
    fs::write(path, out).unwrap();
}

fn run_ok(f: &Fixture, input: &Path, obj_input: bool) -> (PathBuf, f64, String) {
    let b = base(&f.root, input);
    let spec = f.root.join("specs/converted.rig.json");
    let anim = f.root.join("specs/anim.json");
    fs::write(&anim, json!({"name":"smoke","model":"models/sculta_body.glb","frames":2,"fps":24,"speed":0.3,"keys":[{"frame":1,"rot":{"tronco":[0,0,0]}},{"frame":2,"rot":{"tronco":[0,0,0]},"move":{"quadril":[0,0.0125,0]}}]}).to_string()).unwrap();
    let mut args = vec![
        "import-sculta",
        input.to_str().unwrap(),
        "--rig-base",
        b.to_str().unwrap(),
        "--saida",
        spec.to_str().unwrap(),
        "--light",
        "Painel",
    ];
    if obj_input {
        args.extend(["--metros-por-unidade", "0.01"]);
    }
    let t = Instant::now();
    let imported = f.command(&args);
    assert!(
        imported.status.success(),
        "import failed: {}",
        String::from_utf8_lossy(&imported.stderr)
    );
    let warns = String::from_utf8_lossy(&imported.stderr).into_owned();
    if obj_input {
        assert!(
            warns.contains("Painel: sem UV"),
            "esperado aviso de UV: {warns}"
        );
    }
    let rig = f.command(&["app", spec.to_str().unwrap(), "--sem-blender"]);
    assert!(
        rig.status.success(),
        "rig failed: {}",
        String::from_utf8_lossy(&rig.stderr)
    );
    let app = f.command(&["app", anim.to_str().unwrap()]);
    let elapsed = t.elapsed().as_secs_f64();
    assert!(
        app.status.success(),
        "animation failed: {}",
        String::from_utf8_lossy(&app.stderr)
    );
    assert!(
        f.root.join("out/smoke/v001/anim.glb").is_file(),
        "app não escreveu anim.glb"
    );
    (
        f.root.join("models/sculta_body.glb"),
        elapsed,
        format!("{warns}{}", String::from_utf8_lossy(&app.stdout)),
    )
}

fn assert_dimensions_axes_and_winding(m: &mvp::model::Model) {
    let min = m
        .positions
        .iter()
        .fold(glam::DVec3::splat(f64::INFINITY), |a, p| a.min(*p));
    let max = m
        .positions
        .iter()
        .fold(glam::DVec3::splat(f64::NEG_INFINITY), |a, p| a.max(*p));
    let d = max - min;
    assert!((d.x - 0.44).abs() < 0.02, "dimensão/eixo X: {d}");
    assert!(
        (d.y - 0.18).abs() < 0.02,
        "dimensão/eixo Y (profundidade): {d}"
    );
    assert!((d.z - 1.0).abs() < 0.02, "dimensão/eixo Z (altura): {d}");
    let volume = m
        .triangles
        .iter()
        .filter_map(|t| {
            let [a, b, c] = t.map(|i| m.positions[i as usize]);
            (a.x < 0.17 && b.x < 0.17 && c.x < 0.17).then_some(a.dot(b.cross(c)) / 6.0)
        })
        .sum::<f64>();
    assert!(
        volume > 0.001,
        "winding do corpo deve apontar para fora (volume assinado {volume})"
    );
}

fn assert_shared_pipeline(f: &Fixture, glb: &Path) {
    assert!(glb.exists());
    let prof = glb.with_file_name("sculta_body.glb.perfil.json");
    assert!(mvp::read_json(&prof).is_ok(), "profile GLB deve carregar");
    assert!(
        mvp::spec::load_profile(&f.root, "models/sculta_body.glb").is_some(),
        "perfil GLB não carrega pela função usada no app"
    );
    let m = mvp::model::Model::load(&glb).unwrap();
    assert!(
        m.height() > 0.97 && m.height() < 0.99,
        "metros Z-up: {}",
        m.height()
    );
    assert_dimensions_axes_and_winding(&m);
    assert!(m.bones.iter().any(|b| b.name.starts_with("Roupa_")));
    let (g, bin) = mvp::rig::parse_glb(&fs::read(&glb).unwrap(), &glb).unwrap();
    let mut body_joints = Vec::new();
    let mut body_effective = Vec::new();
    let mut cloth_joints = Vec::new();
    let mut cloth_vertices = Vec::new();
    let mut vertex_offset = 0usize;
    for mesh in g["meshes"].as_array().unwrap() {
        for p in mesh["primitives"].as_array().unwrap() {
            let j = p["attributes"]["JOINTS_0"].as_u64().unwrap() as usize;
            let w = p["attributes"]["WEIGHTS_0"].as_u64().unwrap() as usize;
            let (js, _) = mvp::rig::read_accessor(&g, &bin, j).unwrap();
            let (ws, n) = mvp::rig::read_accessor(&g, &bin, w).unwrap();
            let (positions, _) = mvp::rig::read_accessor(
                &g,
                &bin,
                p["attributes"]["POSITION"].as_u64().unwrap() as usize,
            )
            .unwrap();
            for (local, ((ji, ww), xyz)) in js
                .chunks(4)
                .zip(ws.chunks(n))
                .zip(positions.chunks(3))
                .enumerate()
            {
                assert!((ww.iter().sum::<f64>() - 1.).abs() < 1e-4);
                let light = xyz[0] > 0.18;
                if light {
                    cloth_joints.extend_from_slice(ji);
                    if ww.iter().any(|w| *w > 1e-5) {
                        cloth_vertices.push(vertex_offset + local);
                    }
                } else {
                    body_joints.extend_from_slice(ji);
                    body_effective.extend(
                        ji.iter()
                            .zip(ww)
                            .filter_map(|(j, w)| (*w > 1e-5).then_some(*j)),
                    );
                }
            }
            vertex_offset += positions.len() / 3;
        }
    }
    assert!(!body_joints.is_empty() && !cloth_joints.is_empty());
    let joint_names: Vec<_> = g["skins"][0]["joints"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| {
            g["nodes"][n.as_u64().unwrap() as usize]["name"]
                .as_str()
                .unwrap_or("")
                .to_string()
        })
        .collect();
    assert!(
        body_effective.iter().all(|j| !joint_names
            .get(*j as usize)
            .unwrap_or(&String::new())
            .starts_with("Roupa_")),
        "influência de tecido contaminou corpo"
    );
    let mut source_spec =
        mvp::spec::expand_spec(&mvp::read_json(&f.root.join("specs/anim.json")).unwrap()).unwrap();
    source_spec["cloth"] = json!("off");
    let (off, _, _) = mvp::native::evaluate(&source_spec, &m, None).unwrap();
    source_spec["cloth"] = json!("medio");
    let (on, _, _) = mvp::native::evaluate(&source_spec, &m, None).unwrap();
    let plain = off.skin(&m, 1);
    let simulated = on.skin(&m, 1);
    let cloth_motion = cloth_vertices
        .iter()
        .map(|&i| (simulated[i] - plain[i]).length())
        .fold(0.0, f64::max);
    assert!(
        cloth_motion > 1e-5,
        "cloth=medio não moveu vértices de Painel em relação a cloth=off: {cloth_motion}"
    );
    let anim_path = f.root.join("out/smoke/v001/anim.glb");
    let (anim_gltf, anim_bin) =
        mvp::rig::parse_glb(&fs::read(&anim_path).unwrap(), &anim_path).unwrap();
    let mut moving_cloth_channel = false;
    for channel in anim_gltf["animations"][0]["channels"]
        .as_array()
        .expect("canais do anim.glb")
    {
        let node = channel["target"]["node"].as_u64().unwrap() as usize;
        let bone = anim_gltf["nodes"][node]["name"].as_str().unwrap_or("");
        if !bone.starts_with("Roupa_") {
            continue;
        }
        let sampler = channel["sampler"].as_u64().unwrap() as usize;
        let accessor = anim_gltf["animations"][0]["samplers"][sampler]["output"]
            .as_u64()
            .unwrap() as usize;
        let (values, components) =
            mvp::rig::read_accessor(&anim_gltf, &anim_bin, accessor).unwrap();
        moving_cloth_channel |= values
            .chunks(components)
            .next()
            .zip(values.chunks(components).last())
            .is_some_and(|(a, b)| a.iter().zip(b).any(|(x, y)| (x - y).abs() > 1e-6));
    }
    assert!(
        moving_cloth_channel,
        "anim.glb não contém canal Roupa_* com amostras temporais diferentes"
    );

    let out = f.root.join("out/smoke/v001/report.json");
    assert!(out.exists(), "QA output missing");
    let report = mvp::read_json(&out).unwrap();
    assert!(
        report["issues"].as_array().unwrap().is_empty(),
        "QA sinalizou problemas na fixture válida: {report}"
    );
}

#[test]
fn sculta_obj_pipeline() {
    let f = Fixture::new("obj");
    let input = f.root.join("source.obj");
    obj(&input, false);
    let (glb, secs, output) = run_ok(&f, &input, true);
    println!("OBJ pipeline {:0.3}s\n{}", secs, output);
    assert_shared_pipeline(&f, &glb);
}

#[test]
fn sculta_glb_pipeline() {
    let f = Fixture::new("glb");
    let input = f.root.join("sculta.glb");
    glb_fixture(&input);
    let (glb, secs, output) = run_ok(&f, &input, false);
    println!("GLB pipeline {:0.3}s\n{}", secs, output);
    assert_shared_pipeline(&f, &glb);
}

#[test]
fn sculta_invalid_mesh() {
    let f = Fixture::new("invalid");
    let input = f.root.join("bad.obj");
    obj(&input, true);
    let b = base(&f.root, &input);
    let out = f.root.join("specs/bad.rig.json");
    let p = f.command(&[
        "import-sculta",
        input.to_str().unwrap(),
        "--rig-base",
        b.to_str().unwrap(),
        "--saida",
        out.to_str().unwrap(),
        "--metros-por-unidade",
        "0.01",
    ]);
    assert!(
        !p.status.success(),
        "índice OBJ inválido aceito; stdout={} stderr={}",
        String::from_utf8_lossy(&p.stdout),
        String::from_utf8_lossy(&p.stderr)
    );
}
