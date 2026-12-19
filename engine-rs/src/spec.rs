//! Porte de animation_spec.py: expande specs de autoria, revisa cópias e categoriza avisos do QA.
//! compile.py (dentro do Blender) ainda usa a versão Python; tests/spec_parity.rs garante que as duas batem.
use std::collections::HashSet;
use std::path::Path;

use regex::Regex;
use serde_json::{json, Map, Value};

use crate::py::{repr, round_int, round_to};

pub type Res<T> = Result<T, String>;

pub const CHANNELS: [&str; 6] = ["rot", "do", "move", "mover", "ik", "alvo"];

/// nomes do corpo -> ossos; "aliases" da spec tem prioridade
pub const BODY: [(&str, &str); 23] = [
    ("quadril", "Hips"), ("tronco", "Spine"), ("peito", "Chest"), ("pescoco", "Neck"), ("cabeca", "Head"),
    ("ombro_e", "Shoulder.L"), ("ombro_d", "Shoulder.R"), ("braco_e", "UpperArm.L"), ("braco_d", "UpperArm.R"),
    ("antebraco_e", "LowerArm.L"), ("antebraco_d", "LowerArm.R"), ("mao_e", "Hand.L"), ("mao_d", "Hand.R"),
    ("coxa_e", "UpperLeg.L"), ("coxa_d", "UpperLeg.R"), ("canela_e", "LowerLeg.L"), ("canela_d", "LowerLeg.R"),
    ("pe_e", "Foot.L"), ("pe_d", "Foot.R"),
    ("olho_e", "Eye.L"), ("olho_d", "Eye.R"), ("palpebra_e", "Eyelid.L"), ("palpebra_d", "Eyelid.R"),
];

/// para onde a ponta do osso vai (personagem olha -Y, esquerda dele é +X)
pub const DIRECTIONS: [(&str, [f64; 3]); 6] = [
    ("cima", [0., 0., 1.]), ("baixo", [0., 0., -1.]), ("frente", [0., -1., 0.]),
    ("tras", [0., 1., 0.]), ("esquerda", [1., 0., 0.]), ("direita", [-1., 0., 0.]),
];

const EFFECTS: [&str; 3] = ["inverter", "branco", "pb"];

fn direction(word: &str) -> Option<[f64; 3]> {
    DIRECTIONS.iter().find(|(w, _)| *w == word).map(|(_, d)| *d)
}

fn direction_names() -> String {
    DIRECTIONS.iter().map(|(w, _)| *w).collect::<Vec<_>>().join(", ")
}

/// `type(v) is int` (rejeita float e bool)
fn is_int(v: &Value) -> bool {
    v.is_i64() || v.is_u64()
}

fn obj<'a>(v: &'a Value, what: &str) -> Res<&'a Map<String, Value>> {
    v.as_object().ok_or_else(|| format!("{what} precisa ser um objeto: {}", repr(v)))
}

/// primeiro índice com o maior |valor| (como `max(range(3), key=abs)`)
fn argmax_abs(v: &[f64; 3]) -> usize {
    let mut best = 0;
    for i in 1..3 {
        if v[i].abs() > v[best].abs() {
            best = i;
        }
    }
    best
}

/// {"cima": 55} -> [x, y, z] graus. direction: osso no repouso; side: x da cabeça do osso.
pub fn semantic_rot(actions: &Map<String, Value>, d: [f64; 3], side: f64) -> Res<[f64; 3]> {
    let mut rot = [0.0; 3];
    let main_axis = argmax_abs(&d);
    for (word, degrees) in actions {
        let deg = degrees.as_f64().filter(|_| degrees.is_number()).ok_or(format!("{word}: graus precisa ser um número"))?;
        if word == "torcer" {
            let mirror = if side < -1e-3 { -1.0 } else { 1.0 };
            rot[main_axis] += mirror * if d[main_axis] > 0.0 { deg } else { -deg };
            continue;
        }
        let w = if word == "fora" || word == "dentro" {
            if side.abs() < 1e-3 {
                return Err(format!("{word}: osso no centro do corpo; use esquerda/direita"));
            }
            let out = if side > 0.0 { 1.0 } else { -1.0 };
            [if word == "fora" { out } else { -out }, 0.0, 0.0]
        } else if let Some(w) = direction(word) {
            w
        } else {
            return Err(format!("direção desconhecida: {} (use {}, fora, dentro, torcer)", repr(&json!(word)), direction_names()));
        };
        let cross: [f64; 3] = std::array::from_fn(|i| d[(i + 1) % 3] * w[(i + 2) % 3] - d[(i + 2) % 3] * w[(i + 1) % 3]);
        let axis = argmax_abs(&cross);
        if cross[axis].abs() < 0.5 * d.iter().map(|v| v * v).sum::<f64>().sqrt() {
            return Err(format!("{word}: o osso já aponta nesse eixo no repouso; use outra direção"));
        }
        rot[axis] += if cross[axis] > 0.0 { deg } else { -deg };
    }
    Ok(rot)
}

pub fn frame_at(value: Option<&Value>, last: i64) -> Res<i64> {
    match value.and_then(|v| if is_int(v) { v.as_i64() } else { None }) {
        Some(f) if (1..=last).contains(&f) => Ok(f),
        _ => Err(format!("frame {} fora de 1..{last}", value.map(repr).unwrap_or("None".into()))),
    }
}

fn frame_at_i(value: i64, last: i64) -> Res<i64> {
    frame_at(Some(&json!(value)), last)
}

/// Aceita "frame" (1..N) ou "t" em segundos.
pub fn frame_of(item: &Map<String, Value>, fps: i64, last: i64) -> Res<i64> {
    let Some(t) = item.get("t") else { return frame_at(item.get("frame"), last) };
    match t.as_f64() {
        Some(t) if !item.contains_key("frame") && t >= 0.0 => frame_at_i(round_int(t * fps as f64) + 1, last),
        _ => Err(format!("use frame ou t (segundos >= 0), não os dois: {}", repr(&Value::Object(item.clone())))),
    }
}

/// -> [{"id", "start", "end", "efeito"?}] em quadros (inclusive).
pub fn expand_events(events: &Value, fps: i64, last: i64) -> Res<Vec<Value>> {
    let mut out = vec![];
    let mut ids = HashSet::new();
    for event in events.as_array().ok_or("events precisa ser uma lista")? {
        let event = obj(event, "evento")?;
        let ident = match event.get("id") {
            Some(Value::String(s)) if !s.is_empty() && !ids.contains(s) => s.clone(),
            other => return Err(format!("id de evento inválido ou repetido: {}", other.map(repr).unwrap_or("None".into()))),
        };
        ids.insert(ident.clone());
        let (start, end) = if let Some(dur) = event.get("dur") {
            match dur.as_f64() {
                Some(d) if d * fps as f64 >= 0.95 => {
                    let start = frame_of(event, fps, last)?;
                    (start, frame_at_i(start + round_int(d * fps as f64) - 1, last)?)
                }
                _ => {
                    return Err(format!(
                        "evento {ident}: dur {}s é menor que um quadro ({:.1} ms a {fps} fps); aumente fps ou dur",
                        repr(dur), 1000.0 / fps as f64
                    ))
                }
            }
        } else {
            let start = frame_at(event.get("start"), last)?;
            (start, frame_at(Some(event.get("end").unwrap_or(&json!(start))), last)?)
        };
        if end < start {
            return Err(format!("evento {ident}: end antes de start"));
        }
        let mut done = json!({"id": ident, "start": start, "end": end});
        if let Some(effect) = event.get("efeito") {
            if !effect.as_str().is_some_and(|e| EFFECTS.contains(&e)) {
                return Err(format!("evento {ident}: efeito deve ser {}", EFFECTS.join(", ")));
            }
            done["efeito"] = effect.clone();
        }
        out.push(done);
    }
    Ok(out)
}

/// Quadros em que um salto é intencional (evento e 1 quadro de cada lado).
pub fn event_frames(events: &[Value]) -> HashSet<i64> {
    events
        .iter()
        .flat_map(|e| (e["start"].as_i64().unwrap_or(0) - 1)..(e["end"].as_i64().unwrap_or(0) + 2))
        .collect()
}

pub fn mark_expected(issues: &mut [Value], events: &[Value]) {
    let quiet = event_frames(events);
    for issue in issues.iter_mut() {
        if issue["code"] == "rotation_jump" && issue.get("frame").and_then(Value::as_i64).is_some_and(|f| quiet.contains(&f)) {
            issue["severity"] = json!("expected");
            issue["fix"] = json!("salto dentro de um evento: intencional, não suavize");
        }
    }
}

fn sidecar(root: &Path, model: &str, suffix: &str) -> Option<(std::path::PathBuf, Value)> {
    let path = root.join(model);
    let file = path.with_file_name(format!("{}{suffix}", path.file_name()?.to_string_lossy()));
    if !path.is_file() || !file.is_file() {
        return None;
    }
    let data = crate::read_json(&file).ok()?;
    Some((path, data))
}

fn fresh(path: &Path, data: &Value) -> bool {
    crate::py_mtime(path).ok().is_some_and(|m| data["mtime"].as_f64() == Some(m))
}

/// Ossos salvos pelo compile.py; None se não há perfil ou o modelo mudou.
pub fn load_profile(root: &Path, model: &str) -> Option<Map<String, Value>> {
    let (path, data) = sidecar(root, model, ".perfil.json")?;
    if fresh(&path, &data) { data["bones"].as_object().cloned() } else { None }
}

/// -> (limites do --calibrar ou None, true se existem mas o modelo mudou).
pub fn load_limits(root: &Path, model: &str) -> (Option<Value>, bool) {
    match sidecar(root, model, ".limites.json") {
        None => (None, false),
        Some((path, data)) => {
            let ok = fresh(&path, &data);
            (if ok { Some(data["limits"].clone()) } else { None }, !ok)
        }
    }
}

/// rot [x, y, z] em graus (eixos do armature) -> [(direção, ângulo, grupo que estica, livre até)].
pub fn past_limits(limits: &Value, bone: &str, rot: &[f64]) -> Vec<(String, i64, String, Value)> {
    // shortcut: projeta a rotação em cada eixo calibrado; com vários eixos juntos é aproximado
    let mut out = vec![];
    for (word, data) in limits.get(bone).and_then(Value::as_object).into_iter().flatten() {
        let axis: Vec<f64> = data["axis"].as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
        let angle: f64 = rot.iter().zip(&axis).map(|(a, b)| a * b).sum();
        for (group, found) in data["groups"].as_object().into_iter().flatten() {
            if angle > found["ok"].as_f64().unwrap_or(0.0).max(1.0) {
                out.push((word.clone(), round_int(angle), group.clone(), found["ok"].clone()));
            }
        }
    }
    out
}

fn aliases(spec: &Value) -> Map<String, Value> {
    let mut map: Map<String, Value> = BODY.iter().map(|(k, v)| (k.to_string(), json!(v))).collect();
    if let Some(extra) = spec.get("aliases").and_then(Value::as_object) {
        map.extend(extra.clone());
    }
    map
}

fn alias_of<'a>(aliases: &'a Map<String, Value>, name: &'a str) -> &'a str {
    aliases.get(name).and_then(Value::as_str).unwrap_or(name)
}

fn numbers(v: &Value) -> Res<Vec<f64>> {
    v.as_array()
        .and_then(|a| a.iter().map(Value::as_f64).collect::<Option<Vec<_>>>())
        .ok_or_else(|| format!("esperava uma lista de números: {}", repr(v)))
}

fn vec3(v: &Value) -> Res<[f64; 3]> {
    numbers(v)?.try_into().map_err(|_| format!("esperava [x, y, z]: {}", repr(v)))
}

/// Confere nomes e direções de uma spec já expandida contra o perfil; -> [(frame, osso, rot de "rot"/"do")].
pub fn check_bones(spec: &Value, bones: &Map<String, Value>) -> Res<Vec<(i64, String, Vec<f64>)>> {
    let names: std::collections::HashMap<String, &String> = bones.keys().map(|n| (n.to_lowercase(), n)).collect();
    let aliases = aliases(spec);
    let real = |name: &str| -> Res<String> {
        names.get(&alias_of(&aliases, name).to_lowercase()).map(|n| n.to_string()).ok_or_else(|| {
            let listed: Vec<&str> = bones.keys().map(String::as_str).filter(|n| !n.starts_with("Roupa_")).collect();
            format!("osso '{name}' não existe. Ossos: {}", listed.join(", "))
        })
    };
    let mut done = vec![];
    for key in spec["keys"].as_array().ok_or("'keys'")? {
        let frame = key["frame"].as_i64().unwrap_or(0);
        let ik = key.get("ik").and_then(Value::as_object).cloned().unwrap_or_default();
        for channel in ["rot", "move", "ik"] {
            for (name, value) in key.get(channel).and_then(Value::as_object).into_iter().flatten() {
                let bone = real(name)?;
                if channel == "rot" && !ik.contains_key(name) {
                    done.push((frame, bone, numbers(value)?));
                }
            }
        }
        for (name, actions) in key.get("do").and_then(Value::as_object).into_iter().flatten() {
            let bone = real(name)?;
            let info = &bones[&bone];
            let rot = vec3(&info["dir"])
                .and_then(|d| semantic_rot(obj(actions, name)?, d, info["x"].as_f64().unwrap_or(0.0)))
                .map_err(|e| format!("frame {frame}, {name}: {e}"))?;
            done.push((frame, bone, rot.to_vec()));
        }
    }
    for name in spec.get("pole").and_then(Value::as_object).into_iter().flatten().map(|(k, _)| k) {
        real(name)?;
    }
    Ok(done)
}

pub fn vector(value: Option<&Value>) -> Res<()> {
    match value.and_then(Value::as_array) {
        Some(a) if a.len() == 3 && a.iter().all(Value::is_number) => Ok(()),
        _ => Err("alvo IK deve ter três coordenadas finitas".into()),
    }
}

/// {"frente": 0.1, "cima": 0.02} -> [x, y, z] em unidades do armature (inteiros se todas as distâncias forem inteiras).
pub fn semantic_offset(words: &Map<String, Value>, side: i64) -> Res<Value> {
    let mut off = [0.0f64; 3];
    let mut float = false;
    for (word, amount) in words {
        let a = amount.as_f64().filter(|_| amount.is_number()).ok_or(format!("{word}: distância precisa ser um número"))?;
        float |= !is_int(amount);
        let w = if word == "fora" || word == "dentro" {
            if side == 0 {
                return Err(format!("{word}: só em osso de um lado (_e/_d)"));
            }
            [if word == "fora" { side } else { -side } as f64, 0.0, 0.0]
        } else {
            direction(word).ok_or(format!("direção desconhecida: {}", repr(&json!(word))))?
        };
        for i in 0..3 {
            off[i] += w[i] * a;
        }
    }
    Ok(if float { json!(off) } else { json!(off.map(|v| v as i64)) })
}

pub const CENTER_POINTS: [&str; 4] = ["quadril", "pescoco", "cabeca", "topo_cabeca"];
pub const SIDE_POINTS: [&str; 8] = ["ombro_e", "cotovelo_e", "pulso_e", "ponta_mao_e", "coxa_e", "joelho_e", "tornozelo_e", "ponta_pe_e"];

/// Juntas nomeadas -> lista "bones" da spec de rig, com os nomes que BODY usa.
pub fn humanoid_bones(points: &Value) -> Res<Vec<Value>> {
    let all: Vec<&str> = CENTER_POINTS.iter().chain(&SIDE_POINTS).copied().collect();
    let missing: Vec<&str> = all.iter().copied().filter(|n| points.get(*n).is_none()).collect();
    if !missing.is_empty() {
        return Err(format!("faltam pontos: {}", missing.join(", ")));
    }
    for n in &all {
        vector(points.get(*n))?;
    }
    let p = |n: &str| points[n].clone();
    let f = |v: &Value| vec3(v).unwrap_or_default();
    let wrong: Vec<&str> = SIDE_POINTS.iter().copied().filter(|n| f(&p(n))[0] <= 0.0).collect();
    if !wrong.is_empty() {
        return Err(format!("lado _e é +X: confira {}", wrong.join(", ")));
    }
    let mix = |a: [f64; 3], b: [f64; 3], t: f64| -> Vec<Value> { (0..3).map(|i| json!(round_to(a[i] + (b[i] - a[i]) * t, 5))).collect() };
    let (hips, neck) = (f(&p("quadril")), f(&p("pescoco")));
    let spine = Value::Array(mix(hips, neck, 0.3));
    let chest = Value::Array(mix(hips, neck, 0.62));
    let mut clavicle = mix([0.0, neck[1], neck[2]], f(&p("ombro_e")), 0.2);
    clavicle[2] = p("ombro_e")[2].clone();
    let mut ball = mix(f(&p("tornozelo_e")), f(&p("ponta_pe_e")), 0.65);
    ball[2] = p("ponta_pe_e")[2].clone();
    let (clavicle, ball) = (Value::Array(clavicle), Value::Array(ball));
    let rows: [(&str, Option<&str>, Value, Value); 13] = [
        ("Hips", None, p("quadril"), spine.clone()),
        ("Spine", Some("Hips"), spine, chest.clone()),
        ("Chest", Some("Spine"), chest, p("pescoco")),
        ("Neck", Some("Chest"), p("pescoco"), p("cabeca")),
        ("Head", Some("Neck"), p("cabeca"), p("topo_cabeca")),
        ("Shoulder.L", Some("Chest"), clavicle, p("ombro_e")),
        ("UpperArm.L", Some("Shoulder.L"), p("ombro_e"), p("cotovelo_e")),
        ("LowerArm.L", Some("UpperArm.L"), p("cotovelo_e"), p("pulso_e")),
        ("Hand.L", Some("LowerArm.L"), p("pulso_e"), p("ponta_mao_e")),
        ("UpperLeg.L", Some("Hips"), p("coxa_e"), p("joelho_e")),
        ("LowerLeg.L", Some("UpperLeg.L"), p("joelho_e"), p("tornozelo_e")),
        ("Foot.L", Some("LowerLeg.L"), p("tornozelo_e"), ball.clone()),
        ("Toe.L", Some("Foot.L"), ball, p("ponta_pe_e")),
    ];
    Ok(rows.into_iter().map(|(n, parent, head, tail)| json!({"name": n, "parent": parent, "head": head, "tail": tail})).collect())
}

fn int_field(spec: &Map<String, Value>, field: &str, default: i64, msg: &str) -> Res<i64> {
    match spec.get(field) {
        None => Ok(default),
        Some(v) if is_int(v) && v.as_i64().is_some_and(|n| n >= 1) => Ok(v.as_i64().unwrap()),
        _ => Err(msg.into()),
    }
}

/// `{**a, **b}`
fn merged(a: Option<&Value>, b: Option<&Value>) -> Value {
    let mut m = a.and_then(Value::as_object).cloned().unwrap_or_default();
    m.extend(b.and_then(Value::as_object).cloned().unwrap_or_default());
    Value::Object(m)
}

pub fn expand_spec(source: &Value) -> Res<Value> {
    crate::vision_gait::confidence(source)?;
    let mut spec = obj(source, "spec")?.clone();
    let last = match spec.get("frames") {
        Some(v) if is_int(v) && v.as_i64().is_some_and(|n| n >= 1) => v.as_i64().unwrap(),
        _ => return Err("frames precisa ser um inteiro positivo".into()),
    };
    let poses = spec.shift_remove("poses").unwrap_or(json!({}));
    let fps = int_field(&spec, "fps", 30, "fps precisa ser um inteiro positivo")?;
    if let Some(events) = spec.get("events") {
        let done = expand_events(events, fps, last)?;
        spec["events"] = Value::Array(done);
    }
    let holds = spec.shift_remove("holds").unwrap_or(json!([]));
    let mut keys: Vec<Map<String, Value>> = vec![];
    let mut ids = HashSet::new();
    for original in spec.get("keys").and_then(Value::as_array).cloned().unwrap_or_default() {
        let mut key = obj(&original, "key")?.clone();
        let interp = key.get("interp").cloned().unwrap_or(json!("suave"));
        if !interp.as_str().is_some_and(|i| ["suave", "linear", "segura"].contains(&i)) {
            return Err(format!("interp deve ser suave, linear ou segura: {}", repr(&interp)));
        }
        let frame = frame_of(&key, fps, last)?;
        key.insert("frame".into(), json!(frame));
        key.shift_remove("t");
        if let Some(ident) = key.get("id") {
            match ident.as_str() {
                Some(s) if !s.is_empty() && !ids.contains(s) => ids.insert(s.to_string()),
                _ => return Err(format!("id de key inválido ou repetido: {}", repr(ident))),
            };
        }
        if let Some(name) = key.shift_remove("pose") {
            let pose = name
                .as_str()
                .and_then(|n| poses.get(n))
                .ok_or_else(|| format!("pose desconhecida: {}", repr(&name)))?;
            for field in CHANNELS {
                if let Some(value) = pose.get(field) {
                    let m = merged(Some(value), key.get(field));
                    key.insert(field.into(), m);
                }
            }
        }
        for actions in key.get("do").and_then(Value::as_object).into_iter().flatten().map(|(_, a)| a) {
            for (word, degrees) in obj(actions, "do")? {
                if direction(word).is_none() && !["fora", "dentro", "torcer"].contains(&word.as_str()) {
                    return Err(format!("direção desconhecida: {}", repr(&json!(word))));
                }
                if !degrees.is_number() {
                    return Err(format!("{word}: graus precisa ser um número"));
                }
            }
        }
        keys.push(key);
    }
    let aliases = aliases(&Value::Object(spec.clone()));
    let bone_id = |name: &str| alias_of(&aliases, name).to_lowercase();
    for key in keys.iter_mut() {
        for (word, channel) in [("mover", "move"), ("alvo", "ik")] {
            let Some(words) = key.shift_remove(word) else { continue };
            for (name, words) in obj(&words, word)? {
                let has = key.get(channel).and_then(Value::as_object).is_some_and(|c| c.keys().any(|n| bone_id(n) == bone_id(name)));
                if has {
                    return Err(format!("frame {}: '{name}' tem {channel}/{word} duplicado", key["frame"]));
                }
                let bone = bone_id(name);
                let side = if bone.ends_with(".l") { 1 } else if bone.ends_with(".r") { -1 } else { 0 };
                let offset = semantic_offset(obj(words, name)?, side)?;
                let mut m = key.get(channel).and_then(Value::as_object).cloned().unwrap_or_default();
                m.insert(name.clone(), offset);
                key.insert(channel.into(), Value::Object(m));
            }
        }
    }
    let mut anchors: Vec<(String, i64, i64)> = vec![];
    for hold in holds.as_array().ok_or("holds precisa ser uma lista")? {
        let bone = match hold.get("bone").and_then(Value::as_str) {
            Some(b) if !b.is_empty() => b,
            _ => return Err("hold precisa do nome de um osso".into()),
        };
        let (start, end) = (frame_at(hold.get("start"), last)?, frame_at(hold.get("end"), last)?);
        if start >= end {
            return Err("hold precisa de start menor que end".into());
        }
        let target = hold.get("target").cloned().unwrap_or(json!([0, 0, 0]));
        vector(Some(&target))?;
        let id = bone_id(bone);
        let in_keys = keys.iter().any(|k| {
            let f = k["frame"].as_i64().unwrap_or(0);
            start <= f && f <= end && k.get("ik").and_then(Value::as_object).is_some_and(|ik| ik.keys().any(|n| bone_id(n) == id))
        });
        if in_keys || anchors.iter().any(|(other, a, b)| *other == id && start <= *b && *a <= end) {
            return Err(format!("conflito de IK no hold de {bone}, frames {start}..{end}"));
        }
        anchors.push((id, start, end));
        for value in [json!({"frame": start, "ik": {bone: target}, "interp": "linear"}), json!({"frame": end, "ik": {bone: target}})] {
            keys.push(value.as_object().cloned().unwrap_or_default());
        }
    }
    if keys.is_empty() {
        return Err("spec não contém keys".into());
    }
    spec.insert("keys".into(), Value::Array(keys.into_iter().map(Value::Object).collect()));
    Ok(Value::Object(spec))
}

pub fn revise_spec(source: &Value, patch: &Value) -> Res<Value> {
    let mut spec = source.clone();
    let last = spec.get("frames").and_then(Value::as_i64).ok_or("'frames'")?;
    let fps = spec.get("fps").and_then(Value::as_i64).unwrap_or(30);
    let bounds = match patch.get("range").and_then(Value::as_array) {
        Some(b) if b.len() == 2 => b.clone(),
        _ => return Err("informe o intervalo range: [início, fim]".into()),
    };
    let (start, end) = (frame_at(Some(&bounds[0]), last)?, frame_at(Some(&bounds[1]), last)?);
    if end < start {
        return Err("intervalo de revisão invertido".into());
    }
    let ids: std::collections::HashMap<String, usize> = spec["keys"]
        .as_array()
        .ok_or("'keys'")?
        .iter()
        .enumerate()
        .filter_map(|(i, k)| Some((k.get("id")?.as_str()?.to_string(), i)))
        .collect();
    expand_spec(&spec)?;
    let edits = match patch.get("edits").and_then(Value::as_array) {
        Some(e) if !e.is_empty() => e.clone(),
        _ => return Err("informe pelo menos uma edição".into()),
    };
    let mut seen = HashSet::new();
    let allowed: Vec<&str> = ["id", "frame", "t", "pose", "interp"].into_iter().chain(CHANNELS).collect();
    for edit in &edits {
        let edit = obj(edit, "edição")?;
        let ident = edit.get("id").cloned().unwrap_or(Value::Null);
        let idx = match ident.as_str().and_then(|s| ids.get(s)) {
            Some(i) if seen.insert(ident.as_str().unwrap().to_string()) => *i,
            _ => return Err(format!("id desconhecido ou repetido na revisão: {}", repr(&ident))),
        };
        let key = spec["keys"][idx].as_object_mut().ok_or("key")?;
        let old = frame_of(key, fps, last)?;
        let new = if edit.contains_key("t") || edit.contains_key("frame") { frame_of(edit, fps, last)? } else { old };
        if !(start <= old && old <= end && start <= new && new <= end) {
            return Err(format!("key {} sairia do intervalo aprovado", repr(&ident)));
        }
        let mut unexpected: Vec<&String> = edit.keys().filter(|k| !allowed.contains(&k.as_str())).collect();
        if !unexpected.is_empty() {
            unexpected.sort();
            return Err(format!("campos de edição não suportados: {}", repr(&json!(unexpected))));
        }
        for (field, value) in edit {
            if CHANNELS.contains(&field.as_str()) {
                let m = merged(key.get(field.as_str()), Some(value));
                key.insert(field.clone(), m);
            } else if field != "id" {
                if field == "t" || field == "frame" {
                    key.shift_remove("t");
                    key.shift_remove("frame");
                }
                key.insert(field.clone(), value.clone());
            }
        }
    }
    expand_spec(&spec)?;
    Ok(spec)
}

const RULES: [(&str, &str, &str, Option<&str>); 8] = [
    (r"malha esticada perto de (?P<bone>.+): (?P<count>\d+) arestas, até (?P<value>[\d.]+)x \(frame (?P<frame>\d+)\)", "mesh_stretch", "rig", Some("ratio")),
    (r"salto de (?P<value>\d+)° em (?P<bone>.+) no frame (?P<frame>\d+)", "rotation_jump", "motion", Some("degrees")),
    (r"loop não fecha em (?P<bone>.+): (?P<value>\d+)°, (?P<distance>[\d.]+)", "loop_seam", "motion", Some("degrees")),
    (r"(?P<bone>.+) atravessa o chão: (?P<value>[\d.]+)(?: \(frame (?P<frame>\d+)\))?", "ground_penetration", "contact", Some("scene_units")),
    (r"(?P<bone>.+) desliza no chão: (?P<value>[\d.]+)(?: \(frame (?P<frame>\d+)\))?", "foot_slide", "contact", Some("scene_units")),
    (r"alvo IK fora do alcance em (?P<bone>.+): (?P<count>\d+) frames \(primeiro (?P<frame>\d+)\)", "ik_unreachable", "contact", None),
    (r"(?P<bone>.+) dobra ao contrário em (?P<count>\d+) frames", "joint_inversion", "motion", None),
    (r"(?P<object>.+): topologia muda na animação; esticamento não medido", "stretch_unmeasured", "rig", None),
];

fn fix(code: &str) -> &'static str {
    match code {
        "mesh_stretch" => "reduza o ângulo perto do osso; se não sumir, é peso do rig: avise o usuário",
        "rotation_jump" => "adicione uma key intermediária ou afaste as keys",
        "loop_seam" => "repita no último frame os mesmos valores do primeiro",
        "ground_penetration" => "suba o alvo do pé (alvo cima) ou o quadril",
        "foot_slide" => "fixe o pé com holds no apoio; em walk use speed e interp linear",
        "ik_unreachable" => "aproxime o alvo ou abaixe o quadril (mover baixo)",
        "joint_inversion" => "ajuste pole da ponta (pé -Y, mão +Y)",
        _ => "confira as fotos manualmente",
    }
}

pub fn categorize_issue(message: &str) -> Value {
    let mut issue = json!({"code": "other", "severity": "warning", "message": message});
    for (pattern, code, category, unit) in RULES {
        let re = Regex::new(&format!("^(?:{pattern})$")).expect("regra válida");
        let Some(caps) = re.captures(message) else { continue };
        issue["code"] = json!(code);
        issue["category"] = json!(category);
        for name in re.capture_names().flatten() {
            let Some(m) = caps.name(name) else { continue };
            issue[name] = match name {
                "count" | "frame" => json!(m.as_str().parse::<i64>().unwrap_or(0)),
                "value" | "distance" => json!(m.as_str().parse::<f64>().unwrap_or(0.0)),
                _ => json!(m.as_str()),
            };
        }
        if let Some(unit) = unit {
            issue["unit"] = json!(unit);
        }
        let value = issue.get("value").and_then(Value::as_f64).unwrap_or(0.0);
        if ["joint_inversion", "ground_penetration", "ik_unreachable"].contains(&code)
            || (code == "mesh_stretch" && value >= 4.0)
            || (code == "rotation_jump" && value >= 60.0)
        {
            issue["severity"] = json!("high");
        }
        issue["fix"] = json!(fix(code));
        break;
    }
    issue
}

#[cfg(test)]
mod tests {
    use super::*;

    fn demo() -> Value {
        json!({
            "name": "demo", "frames": 40,
            "poses": {"impacto": {"rot": {"Spine": [0, 20, 0]}, "move": {"Hips": [0, 0, -0.1]}}},
            "keys": [{"frame": 1, "rot": {"Spine": [0, 0, 0]}},
                     {"id": "impacto", "frame": 20, "pose": "impacto", "rot": {"Spine": [0, 25, 0]}},
                     {"id": "fim", "frame": 40, "rot": {"Spine": [0, 0, 0]}}],
            "holds": [{"bone": "Foot.L", "start": 4, "end": 14, "target": [0, 0, 0]}],
        })
    }

    fn err(r: Res<impl std::fmt::Debug>, needle: &str) {
        let e = r.expect_err("esperava erro");
        assert!(e.contains(needle), "{e:?} não contém {needle:?}");
    }

    fn m(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn pose_override_and_foot_anchors() {
        let keys = expand_spec(&demo()).unwrap()["keys"].as_array().unwrap().clone();
        assert_eq!(keys.iter().find(|k| k["frame"] == 20).unwrap()["rot"]["Spine"], json!([0, 25, 0]));
        assert!(keys.contains(&json!({"frame": 4, "ik": {"Foot.L": [0, 0, 0]}, "interp": "linear"})));
        assert!(keys.contains(&json!({"frame": 14, "ik": {"Foot.L": [0, 0, 0]}})));
    }

    #[test]
    fn revision_retains_other_keys_and_source() {
        let spec = demo();
        let original = spec.clone();
        let result = revise_spec(&spec, &json!({"range": [15, 25], "edits": [{"id": "impacto", "frame": 17}]})).unwrap();
        assert_eq!(spec, original);
        assert_eq!(result["keys"][1]["frame"], 17);
        assert_eq!(result["keys"][0], original["keys"][0]);
        assert_eq!(result["keys"][2], original["keys"][2]);
        assert_eq!(result["holds"], original["holds"]);
    }

    #[test]
    fn revision_rejects_frame_outside_range() {
        err(revise_spec(&demo(), &json!({"range": [15, 25], "edits": [{"id": "impacto", "frame": 26}]})), "intervalo");
    }

    #[test]
    fn hold_rejects_conflicting_ik() {
        let mut spec = demo();
        spec["keys"].as_array_mut().unwrap().push(json!({"frame": 10, "ik": {"Foot.L": [1, 0, 0]}}));
        err(expand_spec(&spec), "conflito");
    }

    #[test]
    fn hold_conflict_seen_through_body_name() {
        let mut spec = demo();
        spec["keys"].as_array_mut().unwrap().push(json!({"frame": 10, "ik": {"pe_e": [1, 0, 0]}}));
        err(expand_spec(&spec), "conflito");
    }

    #[test]
    fn semantic_target_inside_hold_conflicts() {
        let mut spec = demo();
        spec["keys"].as_array_mut().unwrap().push(json!({"frame": 10, "alvo": {"pe_e": {"frente": 0.1}}}));
        err(expand_spec(&spec), "conflito");
    }

    #[test]
    fn structured_issues() {
        let issue = categorize_issue("malha esticada perto de UpperArmTwist.L: 18 arestas, até 6.2x (frame 1)");
        assert_eq!(
            (issue["code"].clone(), issue["severity"].clone(), issue["bone"].clone(), issue["frame"].clone(), issue["value"].clone()),
            (json!("mesh_stretch"), json!("high"), json!("UpperArmTwist.L"), json!(1), json!(6.2))
        );
        let issue = categorize_issue("Foot.L desliza no chão: 0.035 (frame 17)");
        assert_eq!((issue["code"].clone(), issue["frame"].clone(), issue["value"].clone()), (json!("foot_slide"), json!(17), json!(0.035)));
        let issue = categorize_issue("algo novo");
        assert_eq!((issue["message"].clone(), issue["code"].clone()), (json!("algo novo"), json!("other")));
    }

    #[test]
    fn semantic_directions_follow_bone_side() {
        let (right, left) = ([-0.99, 0.09, -0.08], [0.99, 0.09, -0.08]);
        assert_eq!(semantic_rot(&m(json!({"cima": 55})), right, -0.1).unwrap(), [0., 55., 0.]);
        assert_eq!(semantic_rot(&m(json!({"cima": 55})), left, 0.1).unwrap(), [0., -55., 0.]);
        assert_eq!(semantic_rot(&m(json!({"frente": 30})), [0., 0., 1.], 0.).unwrap(), [30., 0., 0.]);
        assert_eq!(semantic_rot(&m(json!({"frente": 30})), [0., 0., -1.], 0.06).unwrap(), [-30., 0., 0.]);
        assert_eq!(semantic_rot(&m(json!({"fora": 10})), [0., 0., -1.], 0.06).unwrap(), [0., -10., 0.]);
        for bad in [json!({"cima": 10}), json!({"voar": 1})] {
            assert!(semantic_rot(&m(bad), [0., 0., 1.], 0.).is_err());
        }
    }

    #[test]
    fn twist_mirrors_and_typo_fails_without_blender() {
        let twist = |d, side| semantic_rot(&m(json!({"torcer": 20})), d, side).unwrap();
        assert_eq!(twist([0.99, 0., 0.], 0.1)[0], twist([-0.99, 0., 0.], -0.1)[0]);
        assert_eq!(twist([0., 0., -1.], 0.06)[2], -twist([0., 0., -1.], -0.06)[2]);
        let mut spec = demo();
        spec["keys"][0]["do"] = json!({"tronco": {"voar": 1}});
        err(expand_spec(&spec), "desconhecida");
    }

    #[test]
    fn humanoid_template_chains_and_names() {
        let mut points = Map::new();
        for (i, n) in CENTER_POINTS.iter().enumerate() {
            points.insert(n.to_string(), json!([0, 0, (i + 5) as f64 / 10.0]));
        }
        for n in SIDE_POINTS {
            points.insert(n.into(), json!([0.1, 0, 0.5]));
        }
        let bones = humanoid_bones(&Value::Object(points.clone())).unwrap();
        let by: std::collections::HashMap<&str, &Value> = bones.iter().map(|b| (b["name"].as_str().unwrap(), b)).collect();
        for (name, b) in &by {
            let r = name.replace(".L", ".R");
            assert!(BODY.iter().any(|(_, v)| *v == r) || r == "Toe.R", "{name}");
            if let Some(parent) = b["parent"].as_str() {
                if !name.starts_with("Shoulder") && !name.starts_with("UpperLeg") {
                    assert_eq!(b["head"], by[parent]["tail"], "{name}");
                }
            }
        }
        points.shift_remove("joelho_e");
        err(humanoid_bones(&Value::Object(points)), "joelho_e");
    }

    #[test]
    fn seconds_and_events_become_frames() {
        let spec = expand_spec(&json!({"frames": 61, "fps": 60, "events": [{"id": "hit", "t": 0.4, "dur": 0.034}],
                                       "keys": [{"t": 0.4, "rot": {"Spine": [0, 0, 0]}}]})).unwrap();
        assert_eq!(spec["keys"][0]["frame"], 25);
        assert_eq!(spec["events"], json!([{"id": "hit", "start": 25, "end": 26}]));
        let cam = json!([{"t": 0, "pos": [0, -2, 1], "alvo": "Hips"}]);
        let with_cam = expand_spec(&json!({"frames": 2, "camera": cam, "keys": [{"frame": 1}]})).unwrap();
        assert_eq!(with_cam["camera"], cam);  // câmera da ult passa intacta para o report
        let revised = revise_spec(&json!({"frames": 61, "fps": 60, "keys": [{"id": "a", "t": 0.4}]}),
                                  &json!({"range": [20, 30], "edits": [{"id": "a", "frame": 27}]})).unwrap();
        assert_eq!(revised["keys"][0], json!({"id": "a", "frame": 27}));
    }

    #[test]
    fn event_shorter_than_a_frame_is_rejected() {
        let mut spec = demo();
        spec["events"] = json!([{"id": "hit", "t": 0.4, "dur": 0.0002}]);
        err(expand_spec(&spec), "menor que um quadro");
    }

    #[test]
    fn jump_inside_event_is_expected_only_there() {
        let mut jumps: Vec<Value> = [25, 61].iter().map(|f| json!({"code": "rotation_jump", "severity": "high", "frame": f})).collect();
        mark_expected(&mut jumps, &[json!({"id": "hit", "start": 25, "end": 26})]);
        assert_eq!(jumps.iter().map(|i| i["severity"].clone()).collect::<Vec<_>>(), [json!("expected"), json!("high")]);
    }

    #[test]
    fn profile_check_without_blender() {
        let bones = m(json!({"UpperArm.R": {"dir": [-0.08, 0.008, -0.007], "x": -0.09},
                             "LowerArm.R": {"dir": [-0.08, -0.005, -0.005], "x": -0.18}}));
        let mut wave = expand_spec(&json!({"name": "synthetic_wave", "model": "models/synthetic.glb", "frames": 2, "fps": 24, "keys": [{"frame": 1, "rot": {"UpperArm.R": [0, 55, 0]}}]})).unwrap();
        assert_eq!(check_bones(&wave, &bones).unwrap()[0], (1, "UpperArm.R".to_string(), vec![0., 55., 0.]));
        let tip = json!({"keys": [{"frame": 1, "rot": {"UpperArm.R": [9, 0, 0]}, "ik": {"UpperArm.R": [0, 0, 0]}}]});
        assert!(check_bones(&tip, &bones).unwrap().is_empty());
        wave["keys"][0]["rot"] = json!({"Brasso": [0, 0, 0]});
        err(check_bones(&wave, &bones), "Brasso");
    }

    #[test]
    fn past_limits_uses_the_calibrated_direction() {
        let limits = json!({"UpperArm.R": {"baixo": {"axis": [0, -1, 0], "groups": {"Twist.R": {"ok": 40, "alto": 70}}}}});
        assert_eq!(past_limits(&limits, "UpperArm.R", &[0., -72., 28.]), [("baixo".into(), 72, "Twist.R".into(), json!(40))]);
        assert!(past_limits(&limits, "UpperArm.R", &[0., 72., 0.]).is_empty());
        assert!(past_limits(&limits, "UpperArm.R", &[0., -40., 0.]).is_empty());
    }
}
