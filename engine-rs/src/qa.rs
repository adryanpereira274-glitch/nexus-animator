//! QA da pose nativa: porta de qa(), stretch(), tag_origin(), a montagem do report em build() e
//! anatomy_report() do compile.py. Mesmas fórmulas, limiares e textos.
use std::collections::{HashMap, HashSet};

use glam::{DQuat, DVec2, DVec3};
use regex::Regex;
use serde_json::{json, Map, Value};

use crate::animator::Anim;
use crate::model::Model;
use crate::py::{repr, round_int, round_to};
use crate::spec::{categorize_issue, event_frames, mark_expected, past_limits, BODY};

/// Esticamento: avisos, um {bone, frame, value, count} por aviso, o centro de cada um e o calor do pior quadro.
pub struct Stretch {
    pub warnings: Vec<String>,
    pub spots: Vec<Value>,
    pub spot_points: Vec<DVec3>,
    /// razão por vértice (1 = normal) no quadro do pior aviso; vazio se não há aviso
    pub heat: Vec<f32>,
}

fn angle(a: DQuat, b: DQuat) -> f64 {
    (2.0 * a.dot(b).abs().min(1.0).acos()).to_degrees()
}

/// Nomes do corpo -> ossos, com os "aliases" da spec por cima (como o build do compile.py).
fn aliases(spec: &Value) -> HashMap<String, String> {
    let mut map: HashMap<String, String> = BODY.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    for (k, v) in spec["aliases"].as_object().into_iter().flatten() {
        map.insert(k.clone(), v.as_str().unwrap_or_default().to_string());
    }
    map
}

fn bone_of(model: &Model, aliases: &HashMap<String, String>, name: &str) -> Option<usize> {
    model.bone(aliases.get(name).map_or(name, String::as_str))
}

/// Osso de maior peso de cada entrada da pele (o primeiro empatado); None sem peso.
fn owners(model: &Model) -> Vec<Option<usize>> {
    model
        .skin
        .iter()
        .map(|infl| {
            let mut best: Option<(usize, f32)> = None;
            for &(b, w) in infl {
                if w > 0.0 && best.map_or(true, |(_, bw)| w > bw) {
                    best = Some((b, w));
                }
            }
            best.map(|x| x.0)
        })
        .collect()
}

/// Arestas únicas dos triângulos (primeira orientação encontrada) e o comprimento de cada uma no repouso.
fn edges_of(model: &Model) -> (Vec<[usize; 2]>, Vec<f64>, Vec<usize>) {
    // o GLB duplica vértices nas costuras (UV/normal); solda por posição de repouso + pesos para contar cada
    // aresta uma vez. Os pesos entram na chave: peça cortada de propósito (painel solto da perna) não volta a colar.
    let mut weld: std::collections::HashMap<([i64; 3], Vec<(usize, i64)>), usize> = std::collections::HashMap::new();
    let canon: Vec<usize> = model
        .positions
        .iter()
        .zip(&model.skin)
        .enumerate()
        .map(|(i, (p, infl))| {
            let mut w: Vec<(usize, i64)> = infl.iter().map(|&(b, w)| (b, (w as f64 * 1e3).round() as i64)).filter(|x| x.1 != 0).collect();
            w.sort_unstable();
            *weld.entry(((*p * 1e6).round().as_i64vec3().to_array(), w)).or_insert(i)
        })
        .collect();
    let mut seen = HashSet::new();
    let mut edges = vec![];
    for t in &model.triangles {
        let t = t.map(|v| canon[v as usize]);
        for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
            if seen.insert((a.min(b), a.max(b))) {
                edges.push([a, b]);
            }
        }
    }
    let rest = edges.iter().map(|[a, b]| (model.positions[*a] - model.positions[*b]).length()).collect();
    (edges, rest, canon)
}

/// Arestas que esticam mais que 2x e mais que `tiny` (regra do stretched_edges()).
fn bad_edges(posed: &[DVec3], edges: &[[usize; 2]], rest: &[f64], tiny: f64) -> (Vec<f64>, Vec<usize>) {
    let now: Vec<f64> = edges.iter().map(|[a, b]| (posed[*a] - posed[*b]).length()).collect();
    let bad = (0..edges.len()).filter(|&e| now[e] > rest[e] * 2.0 && now[e] - rest[e] > tiny).collect();
    (now, bad)
}

/// Arestas ruins agrupadas pelo osso do primeiro vértice, na ordem da primeira aresta.
fn groups(bad: &[usize], edges: &[[usize; 2]], owner: &[Option<usize>]) -> Vec<(Option<usize>, Vec<usize>)> {
    let mut out: Vec<(Option<usize>, Vec<usize>)> = vec![];
    for &e in bad {
        let key = owner[edges[e][0]];
        match out.iter_mut().find(|(k, _)| *k == key) {
            Some((_, ids)) => ids.push(e),
            None => out.push((key, vec![e])),
        }
    }
    out
}

fn median3(pts: &[DVec3]) -> DVec3 {
    let med = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let m = v.len();
        if m % 2 == 1 { v[m / 2] } else { (v[m / 2 - 1] + v[m / 2]) / 2.0 }
    };
    DVec3::new(
        med(pts.iter().map(|p| p.x).collect()),
        med(pts.iter().map(|p| p.y).collect()),
        med(pts.iter().map(|p| p.z).collect()),
    )
}

pub fn stretch(model: &Model, anim: &Anim) -> Stretch {
    let n = anim.frames;
    if model.positions.is_empty() || n == 0 {
        return Stretch { warnings: vec![], spots: vec![], spot_points: vec![], heat: vec![] };
    }
    let (edges, rest, canon) = edges_of(model);
    let owner = owners(model);
    // shortcut: tiny usa o bbox da malha no último quadro (o compile mede o bbox do quadro atual, que é o último)
    let (lo, hi) = anim
        .skin(model, n - 1)
        .iter()
        .fold((DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
    let tiny = (hi - lo).max_element() * 0.002;

    struct Worst {
        bone: String,
        count: usize,
        frame: usize,
        ratio: f64,
        spot: DVec3,
    }
    let mut worst: Vec<Worst> = vec![];
    for f in 0..n {
        let posed = anim.skin(model, f);
        let (now, bad) = bad_edges(&posed, &edges, &rest, tiny);
        for (key, ids) in groups(&bad, &edges, &owner) {
            // shortcut: aresta sem osso dominante vira "(sem osso)" (o compile usa o nome do objeto de malha)
            let name = key.map_or("(sem osso)".to_string(), |k| model.bones[k].name.clone());
            let count = ids.len();
            let idx = worst.iter().position(|w| w.bone == name);
            if count > idx.map_or(0, |i| worst[i].count) {
                let ratio = ids.iter().map(|&e| now[e] / rest[e].max(1e-9)).fold(f64::MIN, f64::max);
                let pts: Vec<DVec3> = ids.iter().map(|&e| posed[edges[e][0]]).collect();
                let w = Worst { bone: name, count, frame: f + 1, ratio, spot: median3(&pts) };
                match idx {
                    Some(i) => worst[i] = w,
                    None => worst.push(w),
                }
            }
        }
    }
    let mut top: Vec<&Worst> = worst.iter().collect();
    top.sort_by(|a, b| b.count.cmp(&a.count));
    top.retain(|w| w.count >= 10);
    top.truncate(6);

    let warnings = top
        .iter()
        .map(|w| format!("malha esticada perto de {}: {} arestas, até {:.1}x (frame {})", w.bone, w.count, w.ratio, w.frame))
        .collect();
    let spots = top
        .iter()
        .map(|w| json!({"bone": w.bone, "frame": w.frame, "value": round_to(w.ratio, 1), "count": w.count}))
        .collect();
    let spot_points = top.iter().map(|w| w.spot).collect();
    let heat = match top.first() {
        None => vec![],
        Some(w) => {
            let posed = anim.skin(model, w.frame - 1);
            let (now, bad) = bad_edges(&posed, &edges, &rest, tiny);
            let mut ratio = vec![1.0f32; model.positions.len()];
            for &e in &bad {
                let v = (now[e] / rest[e].max(1e-9)).min(100.0) as f32;
                for end in edges[e] {
                    ratio[end] = ratio[end].max(v);
                }
            }
            canon.iter().map(|&c| ratio[c]).collect()
        }
    };
    Stretch { warnings, spots, spot_points, heat }
}

/// Avisos de movimento: salto de rotação, loop, pé no chão, deslize e dobra ao contrário.
pub fn motion(spec: &Value, model: &Model, anim: &Anim) -> Vec<String> {
    let n = anim.frames;
    let height = model.height();
    let fps = anim.fps as f64;
    let events: Vec<Value> = spec["events"].as_array().cloned().unwrap_or_default();
    let quiet = event_frames(&events);
    let aliases = aliases(spec);
    let foot = Regex::new("(?i)foot|toe|paw").expect("regex válida");
    let looping = spec["loop"].as_bool().unwrap_or(false);
    let speed = spec["speed"].as_f64().unwrap_or(0.0);
    let mut out = vec![];
    for (b, bone) in model.bones.iter().enumerate() {
        let own = |f: usize| anim.own[f][b];
        let steps: Vec<(f64, i64)> = (1..n).map(|i| (angle(own(i - 1), own(i)), i as i64 + 1)).collect();
        let (special, normal): (Vec<_>, Vec<_>) = steps.into_iter().partition(|s| quiet.contains(&s.1));
        // max por (salto, quadro), como max() do Python; grupo vazio não avisa
        for group in [normal, special] {
            let best = group.into_iter().max_by(|a, c| a.0.total_cmp(&c.0).then(a.1.cmp(&c.1)));
            if let Some((jump, at)) = best {
                if jump > 30.0 {
                    out.push(format!("salto de {jump:.0}° em {} no frame {at}", bone.name));
                }
            }
        }
        let seam = angle(own(0), own(n - 1));
        let drift = (anim.point(0, b, bone.head) - anim.point(n - 1, b, bone.head)).length();
        if looping && (seam > 2.0 || drift > 0.01 * height) {
            out.push(format!("loop não fecha em {}: {seam:.0}°, {drift:.3}", bone.name));
        }
        if foot.is_match(&bone.name) {
            let rest_z = bone.head.z;
            let (low, at) = (0..n)
                .map(|i| (anim.point(i, b, bone.head).z, i + 1))
                .min_by(|a, c| a.0.total_cmp(&c.0).then(a.1.cmp(&c.1)))
                .unwrap_or((rest_z, 1));
            if low < rest_z - 0.02 * height {
                out.push(format!("{} atravessa o chão: {:.3} (frame {at})", bone.name, rest_z - low));
            }
            // com o pé no chão, ele só anda com o chão (speed, em +Y)
            let (mut start, mut slide, mut slide_frame): (Option<(usize, DVec3)>, f64, usize) = (None, 0.0, 0);
            for i in 0..n {
                let pos = anim.point(i, b, bone.head);
                if pos.z >= rest_z + 0.01 * height {
                    start = None;
                    continue;
                }
                let s = *start.get_or_insert((i, pos));
                let d = pos - s.1 - DVec3::new(0.0, speed / fps * (i - s.0) as f64, 0.0);
                let distance = DVec2::new(d.x, d.y).length();
                if distance > slide {
                    slide = distance;
                    slide_frame = i + 1;
                }
            }
            if slide > 0.03 * height {
                out.push(format!("{} desliza no chão: {slide:.3} (frame {slide_frame})", bone.name));
            }
        }
    }
    // IK: a dobra do joelho/cotovelo tem que ir para o lado do polo
    let mut poles: HashMap<usize, DVec3> = HashMap::new();
    for (k, v) in spec["pole"].as_object().into_iter().flatten() {
        let (Some(b), Some(p)) = (bone_of(model, &aliases, k), v.as_array()) else { continue };
        let p: Vec<f64> = p.iter().filter_map(Value::as_f64).collect();
        if let [x, y, z] = p[..] {
            poles.insert(b, DVec3::new(x, y, z));
        }
    }
    let mut ends: Vec<String> = vec![];
    for k in spec["keys"].as_array().into_iter().flatten() {
        for name in k["ik"].as_object().into_iter().flatten().map(|(n, _)| n) {
            if !ends.contains(name) {
                ends.push(name.clone());
            }
        }
    }
    for name in ends {
        let Some(end) = bone_of(model, &aliases, &name) else { continue };
        let Some(low) = model.bones[end].parent else { continue };
        let Some(up) = model.bones[low].parent else { continue };
        let pole = poles.get(&end).copied().unwrap_or(if foot.is_match(&model.bones[end].name) {
            DVec3::NEG_Y
        } else {
            DVec3::Y
        });
        let mut bad = 0;
        for i in 0..n {
            let root = anim.point(i, up, model.bones[up].head);
            let joint = anim.point(i, low, model.bones[low].head);
            let tip = anim.point(i, end, model.bones[end].head);
            let line = (tip - root).normalize_or_zero();
            let bend = (joint - root) - line * (joint - root).dot(line);
            if bend.dot(pole) < -0.005 * height {
                bad += 1;
            }
        }
        if bad > 0 {
            out.push(format!("{} dobra ao contrário em {bad} frames", model.bones[low].name));
        }
    }
    out
}

/// Vetor de rotação em graus (eixos do armature) de uma rotação própria do osso.
fn rotvec(q: DQuat) -> [f64; 3] {
    let q = if q.w < 0.0 { -q } else { q };
    let (axis, angle) = q.to_axis_angle();
    let v = axis * angle;
    [v.x.to_degrees(), v.y.to_degrees(), v.z.to_degrees()]
}

/// Esticamento: uma junta passou do limite calibrado, ou é combinação/tecido?
fn tag_origin(model: &Model, anim: &Anim, issues: &mut [Value], limits: &Value) {
    let words: HashMap<&str, &str> = BODY.iter().map(|(w, b)| (*b, *w)).collect();
    for issue in issues.iter_mut() {
        if issue["code"] != "mesh_stretch" {
            continue;
        }
        let bone = issue["bone"].as_str().unwrap_or_default().to_string();
        if bone.starts_with("Roupa_") {
            issue["origem"] = json!("tecido");
            issue["fix"] = json!("tecido simulado: reduza o movimento das pernas ou avise o usuário");
            continue;
        }
        let frame = (issue["frame"].as_u64().unwrap_or(1).max(1) as usize - 1).min(anim.frames.saturating_sub(1));
        let mut causes: Vec<(f64, String)> = vec![];
        for limit_bone in limits.as_object().into_iter().flat_map(|o| o.keys()) {
            let Some(b) = model.bone(limit_bone) else { continue };
            let label = words.get(limit_bone.as_str()).copied().unwrap_or(limit_bone.as_str());
            for (word, angle, group, ok) in past_limits(limits, limit_bone, &rotvec(anim.own[frame][b])) {
                if group == bone {
                    let ok_f = ok.as_f64().unwrap_or(0.0);
                    causes.push((angle as f64 - ok_f, format!("{label} {word} {angle}° (livre até {}°)", repr(&ok))));
                }
            }
        }
        match causes.into_iter().max_by(|a, c| a.0.total_cmp(&c.0).then(a.1.cmp(&c.1))) {
            Some((_, text)) => {
                issue["origem"] = json!("limite_rig");
                issue["causa"] = json!(text);
                issue["fix"] = json!("reduza se a pose permitir; se a pose precisa disso, é peso do rig: avise o usuário");
            }
            None => {
                issue["origem"] = json!("combinacao");
                issue["fix"] = json!("nenhuma junta sozinha explica: combinação de juntas ou roupa; ajuste a pose");
            }
        }
    }
}

/// Monta o report.json (mesmas chaves e ordem do build() do compile.py).
/// `warnings` são os avisos de movimento (motion()); unreachable e st.warnings são somados aqui.
pub fn report(spec: &Value, model: &Model, anim: &Anim, st: &Stretch, warnings: Vec<String>, limits: Option<&Value>) -> Value {
    let mut warnings = warnings;
    warnings.extend(anim.unreachable.iter().cloned());
    warnings.extend(st.warnings.iter().cloned());
    let mut issues: Vec<Value> = warnings.iter().map(|w| categorize_issue(w)).collect();
    let events: Vec<Value> = spec["events"].as_array().cloned().unwrap_or_default();
    mark_expected(&mut issues, &events);
    if let Some(l) = limits.filter(|l| l.as_object().is_some_and(|o| !o.is_empty())) {
        tag_origin(model, anim, &mut issues, l);
    }

    let keys: Vec<Value> = spec["keys"].as_array().cloned().unwrap_or_default();
    let mut key_frames: Vec<i64> = keys.iter().filter_map(|k| k["frame"].as_i64()).collect();
    key_frames.sort();
    key_frames.dedup();
    let timeline_keys: Vec<Value> = key_frames
        .iter()
        .map(|&f| {
            let ids: Vec<Value> = keys
                .iter()
                .filter(|k| k["frame"].as_i64() == Some(f))
                .filter_map(|k| k.get("id").cloned())
                .collect();
            json!({"frame": f, "ids": ids})
        })
        .collect();

    let frames = anim.frames as i64;
    let last = frames - 1;
    let preview: Vec<i64> = (0..6).map(|i| 1 + round_int(last as f64 * i as f64 / 5.0)).collect();

    // momentos rápidos: eventos primeiro (2 quadros de contexto), depois saltos fora deles
    let mut fast: Vec<i64> = vec![];
    for e in &events {
        let (s, en) = (e["start"].as_i64().unwrap_or(0), e["end"].as_i64().unwrap_or(0));
        fast.extend(s - 2..=en + 2);
    }
    for i in &issues {
        if i["code"] == "rotation_jump" {
            if let Some(f) = i["frame"].as_i64() {
                fast.extend([f - 1, f]);
            }
        }
    }
    let mut uniq: Vec<i64> = vec![];
    for f in fast {
        if (1..=frames).contains(&f) && !uniq.contains(&f) {
            uniq.push(f);
        }
    }
    let cut = uniq.len().min(12);
    let mut timeline_frames = uniq[..cut].to_vec();
    let mut timeline_omitted = uniq[cut..].to_vec();
    timeline_frames.sort();
    timeline_omitted.sort();

    let mut r = Map::new();
    r.insert("name".into(), spec["name"].clone());
    r.insert("frames".into(), json!(anim.frames));
    r.insert("fps".into(), json!(anim.fps));
    r.insert("height".into(), json!(round_to(model.height(), 3)));
    r.insert("warnings".into(), json!(warnings));
    r.insert("issues".into(), json!(issues));
    r.insert("timeline".into(), json!({"events": events, "keys": timeline_keys}));
    if spec.get("camera").is_some() {
        r.insert("camera".into(), spec["camera"].clone());  // só a tela usa (modo ult); não vai no GLB/FBX
    }
    r.insert("preview_frames".into(), json!(preview));
    r.insert("timeline_frames".into(), json!(timeline_frames));
    r.insert("timeline_omitted".into(), json!(timeline_omitted));
    r.insert("qa_not_checked".into(), json!(["mesh_intersection"]));
    r.insert("detail_spots".into(), json!(st.spots));
    r.insert("detail_frame".into(), st.spots.first().map_or(Value::Null, |s| s["frame"].clone()));
    r.insert("detail".into(), json!(!st.spots.is_empty()));
    r.insert("model".into(), spec["model"].clone());
    r.insert("rows".into(), json!(4));
    r.insert("loop".into(), json!(spec["loop"].as_bool().unwrap_or(false)));
    r.insert("cloth_sim".into(), Value::Null);
    Value::Object(r)
}

/// anatomia.json (anatomy_report do compile.py). Null quando não acha 1 quadril e 2 coxas pelo nome.
/// shortcut: sem estimativa de articulação (info None): confiança "não verificada" e sem avisos de altura.
pub fn anatomy(model: &Model, limits: Option<&Value>) -> Value {
    let hips_re = Regex::new(r"(?i)^(?:(.*:)?(hips|pelvis|quadril))$").expect("regex válida");
    let thigh_re = Regex::new(r"(?i)^(?:(.*:)?(upperleg|upleg|thigh|coxa)([._]?[lr])?|(.*:)?(left|right)_?(upperleg|upleg|thigh))$")
        .expect("regex válida");
    let pick = |re: &Regex| -> Vec<usize> {
        model.bones.iter().enumerate().filter(|(_, b)| re.is_match(&b.name)).map(|(i, _)| i).collect()
    };
    let (hips, thighs) = (pick(&hips_re), pick(&thigh_re));
    if hips.len() != 1 || thighs.len() != 2 {
        return Value::Null;
    }
    let hips = hips[0];
    let bones = &model.bones;
    let r4 = |x: f64| round_to(x, 4);
    let r3 = |x: f64| round_to(x, 3);
    let pt4 = |p: DVec3| json!([r4(p.x), r4(p.y), r4(p.z)]);
    let re_roupa = Regex::new("(?i)roupa|twist").expect("regex válida");
    let re_twist = Regex::new("(?i)twist").expect("regex válida");
    let next = |b: usize| bones[b].children.iter().copied().find(|&c| !re_twist.is_match(&bones[c].name));

    // malha por osso dominante, pelas posições de repouso (como o compile)
    let mut zs: Vec<Vec<f64>> = vec![vec![]; bones.len()];
    for (infl_owner, p) in owners(model).iter().zip(&model.positions) {
        if let Some(b) = infl_owner {
            zs[*b].push(p.z);
        }
    }

    let spine = {
        let mut best: Option<usize> = None;
        for &c in &bones[hips].children {
            if thighs.contains(&c) || re_roupa.is_match(&bones[c].name) {
                continue;
            }
            if best.map_or(true, |b| bones[c].head.z > bones[b].head.z) {
                best = Some(c);
            }
        }
        best
    };
    let left = thighs
        .iter()
        .copied()
        .fold(None, |best: Option<usize>, t| match best {
            Some(b) if bones[b].head.x >= bones[t].head.x => Some(b),
            _ => Some(t),
        })
        .unwrap_or(thighs[0]);
    let right = if thighs[0] == left { thighs[1] } else { thighs[0] };

    let mut chosen: Vec<(String, usize)> = vec![("pelve".into(), hips)];
    if let Some(s) = spine {
        chosen.push(("abdomen".into(), s));
    }
    for &t in &thighs {
        let side = if t == left { "e" } else { "d" };
        chosen.push((format!("coxa_{side}"), t));
        if let Some(k) = next(t) {
            chosen.push((format!("canela_{side}"), k));
            if let Some(p) = next(k) {
                chosen.push((format!("pe_{side}"), p));
            }
        }
    }

    let mut regions = Map::new();
    for (key, b) in &chosen {
        let bone = &bones[*b];
        let tip = if key.starts_with("coxa") || key.starts_with("canela") { next(*b) } else { None };
        let end = tip.map_or(bone.tail, |t| bones[t].head);
        let dir = (end - bone.head).normalize_or_zero();
        let z = &zs[*b];
        let zrange = if z.is_empty() {
            Value::Null
        } else {
            let lo = z.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            json!([r3(lo), r3(hi)])
        };
        let limit = limits.and_then(|l| l.get(bone.name.as_str())).cloned().unwrap_or(Value::Null);
        let children: Vec<&str> =
            bone.children.iter().map(|&c| bones[c].name.as_str()).filter(|n| !n.starts_with("Roupa_")).collect();
        regions.insert(
            key.clone(),
            json!({
                "osso": bone.name,
                "pivo": pt4(bone.head),
                "ponta": pt4(end),
                "eixo": [r3(dir.x), r3(dir.y), r3(dir.z)],
                "comprimento": r4((end - bone.head).length()),
                "pai": bone.parent.map(|p| bones[p].name.clone()),
                "filhos": children,
                "limite_graus": limit,
                "malha": {"vertices": z.len(), "z": zrange},
                "confianca": if key == "pelve" || key.starts_with("coxa") { "não verificada" } else { "do rig" },
            }),
        );
    }
    // pontos anatômicos: a articulação é o pivô do osso que começa nela
    for side in ["e", "d"] {
        for (key, region) in [("quadril", "coxa"), ("joelho", "canela")] {
            if let Some(src) = regions.get(format!("{region}_{side}").as_str()).cloned() {
                regions.insert(
                    format!("{key}_{side}"),
                    json!({"osso": src["osso"], "pivo": src["pivo"], "confianca": src["confianca"]}),
                );
            }
        }
    }
    if let Some(s) = spine {
        regions.insert("cintura".into(), json!({"osso": bones[s].name, "pivo": pt4(bones[s].head), "confianca": "do rig"}));
    }

    let mut problems: Vec<String> = vec![];
    let mut children_of_hips: Vec<usize> = thighs.clone();
    children_of_hips.extend(spine);
    for b in children_of_hips {
        if bones[b].parent != Some(hips) {
            problems.push(format!("{} não é filho direto da pelve ({})", bones[b].name, bones[hips].name));
        }
    }
    for &t in &thighs {
        if !next(t).is_some_and(|k| next(k).is_some()) {
            problems.push(format!("{}: falta cadeia coxa->canela->pé", bones[t].name));
        }
        if (bones[hips].head - bones[t].head).length() < 0.005 {
            problems.push(format!("pivô da pelve confundido com o da coxa {}", bones[t].name));
        }
    }

    let he = bones[left].head.to_array().map(r4);
    let hd = bones[right].head.to_array().map(r4);
    let pz = r4(bones[hips].head.z);
    json!({
        "regioes": regions,
        "avisos": problems,
        "estimativa": null,
        "original": null,
        "pelve": {
            "centro": [r4((he[0] + hd[0]) / 2.0), he[1], pz],
            "largura_articulacoes": r4((he[0] - hd[0]).abs()),
            "altura": null,
            "conexao_coluna": spine.map(|s| pt4(bones[s].head)),
        },
    })
}
