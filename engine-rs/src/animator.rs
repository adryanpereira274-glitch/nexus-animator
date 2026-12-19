//! Avaliador de animação nativo (substitui keyframes + solve_ik do compile.py).
//! Trabalha em espaço do armature com "deltas": D[osso] leva a pose de repouso à pose do quadro
//! (skinning = D * vértice de repouso). Não depende dos eixos locais dos ossos.
use std::collections::HashMap;

use glam::{DMat4, DQuat, DVec3};
use regex::Regex;
use serde_json::Value;

use crate::model::Model;
use crate::spec::{semantic_rot, Res, BODY};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Interp {
    Suave,
    Linear,
    Segura,
}

/// uma key de uma curva: (quadro, valores, interpolação do trecho que começa nela)
#[derive(Clone, Debug)]
pub struct Key<const N: usize> {
    pub frame: f64,
    pub value: [f64; N],
    pub interp: Interp,
}

/// Curva estilo Blender: BEZIER auto-clamped (Hermite com tangente zero nos extremos e nas pontas),
/// LINEAR ou CONSTANT, extrapolação constante.
pub fn eval_curve<const N: usize>(keys: &[Key<N>], f: f64) -> [f64; N] {
    let n = keys.len();
    if n == 0 {
        return [0.0; N];
    }
    if f <= keys[0].frame {
        return keys[0].value;
    }
    if f >= keys[n - 1].frame {
        return keys[n - 1].value;
    }
    let i = keys.windows(2).position(|w| w[0].frame <= f && f < w[1].frame).unwrap_or(0);
    let (a, b) = (&keys[i], &keys[i + 1]);
    let dt = b.frame - a.frame;
    let s = (f - a.frame) / dt;
    match a.interp {
        Interp::Segura => a.value,
        Interp::Linear => std::array::from_fn(|c| a.value[c] + (b.value[c] - a.value[c]) * s),
        Interp::Suave => {
            let slope = |k: usize, c: usize| -> f64 {
                if k == 0 || k == n - 1 {
                    return 0.0;
                }
                let (p, x, q) = (keys[k - 1].value[c], keys[k].value[c], keys[k + 1].value[c]);
                if (x >= p && x >= q) || (x <= p && x <= q) {
                    0.0 // clamped: extremo local fica plano
                } else {
                    (q - p) / (keys[k + 1].frame - keys[k - 1].frame)
                }
            };
            let (h00, h10, h01, h11) = (2.0 * s.powi(3) - 3.0 * s * s + 1.0, s.powi(3) - 2.0 * s * s + s, -2.0 * s.powi(3) + 3.0 * s * s, s.powi(3) - s * s);
            std::array::from_fn(|c| h00 * a.value[c] + h10 * dt * slope(i, c) + h01 * b.value[c] + h11 * dt * slope(i + 1, c))
        }
    }
}

/// Euler XYZ em graus (eixos do armature) -> quaternion, como `Euler(..., 'XYZ').to_quaternion()`.
pub fn euler_deg(v: [f64; 3]) -> DQuat {
    let r = v.map(f64::to_radians);
    DQuat::from_rotation_z(r[2]) * DQuat::from_rotation_y(r[1]) * DQuat::from_rotation_x(r[0])
}

fn about(pivot: DVec3, q: DQuat) -> DMat4 {
    DMat4::from_translation(pivot) * DMat4::from_quat(q) * DMat4::from_translation(-pivot)
}

fn rot_of(m: &DMat4) -> DQuat {
    DQuat::from_mat3(&glam::DMat3::from_mat4(*m)).normalize()
}

#[derive(Default)]
struct Tracks {
    rot: Vec<Key<4>>,
    loc: Vec<Key<3>>,
}

struct IkTrack {
    end: usize,
    low: usize,
    up: usize,
    pole: DVec3,
    loc: Vec<Key<3>>,
    euler: Vec<Key<3>>,
}

pub struct Anim {
    pub frames: usize,
    pub fps: i64,
    /// deltas[quadro 0..frames][osso] (espaço do armature)
    pub deltas: Vec<Vec<DMat4>>,
    /// rotação própria de cada osso (relativa ao pai já posado), para salto/loop
    pub own: Vec<Vec<DQuat>>,
    /// avisos de IK fora do alcance (texto igual ao compile.py)
    pub unreachable: Vec<String>,
    /// ossos com key (rot/move/IK), na ordem em que aparecem
    pub animated: Vec<usize>,
}

impl Anim {
    /// posição de um ponto de repouso do osso no quadro (0-based)
    pub fn point(&self, frame: usize, bone: usize, rest: DVec3) -> DVec3 {
        self.deltas[frame][bone].transform_point3(rest)
    }

    /// vértices posados (linear blend skinning)
    pub fn skin(&self, model: &Model, frame: usize) -> Vec<DVec3> {
        let d = &self.deltas[frame];
        model
            .positions
            .iter()
            .zip(&model.skin)
            .map(|(p, infl)| {
                let (mut out, mut total) = (DVec3::ZERO, 0.0);
                for &(b, w) in infl.iter().filter(|(_, w)| *w > 0.0) {
                    out += d[b].transform_point3(*p) * w as f64;
                    total += w as f64;
                }
                if total > 0.0 { out / total } else { *p }
            })
            .collect()
    }
}

fn interp_of(key: &Value) -> Option<Interp> {
    match key.get("interp").and_then(Value::as_str) {
        Some("linear") => Some(Interp::Linear),
        Some("segura") => Some(Interp::Segura),
        Some(_) => Some(Interp::Suave),
        None => None,
    }
}

/// regra do Blender: sem interp explícita, a key copia a anterior, mas "segura" não vaza
fn next_interp(explicit: Option<Interp>, prev: Option<Interp>) -> Interp {
    explicit.unwrap_or(match prev {
        Some(Interp::Linear) => Interp::Linear,
        _ => Interp::Suave,
    })
}

fn vec3(v: &Value, what: &str) -> Res<[f64; 3]> {
    let n: Vec<f64> = v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect();
    n.try_into().map_err(|_| format!("{what}: esperava [x, y, z]"))
}

/// Avalia a spec expandida em todos os quadros.
pub fn animate(spec: &Value, model: &Model) -> Res<Anim> {
    let frames = spec["frames"].as_u64().ok_or("frames")? as usize;
    let fps = spec["fps"].as_i64().unwrap_or(30);
    let mut aliases: HashMap<String, String> = BODY.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
    for (k, v) in spec["aliases"].as_object().into_iter().flatten() {
        aliases.insert(k.clone(), v.as_str().unwrap_or_default().to_string());
    }
    let bone = |n: &str| -> Res<usize> {
        let real = aliases.get(n).map(String::as_str).unwrap_or(n);
        model.bone(real).ok_or_else(|| {
            let names: Vec<&str> = model.bones.iter().map(|b| b.name.as_str()).collect();
            format!("osso '{n}' não existe. Ossos: {}", names.join(", "))
        })
    };
    let mut keys: Vec<Value> = spec["keys"].as_array().cloned().unwrap_or_default();
    keys.sort_by_key(|k| k["frame"].as_i64().unwrap_or(0)); // estável, como sorted()
    let mut poles: HashMap<usize, DVec3> = HashMap::new();
    for (n, v) in spec["pole"].as_object().into_iter().flatten() {
        let p = vec3(v, "pole")?;
        poles.insert(bone(n)?, DVec3::from_array(p));
    }
    // "do" vira "rot"
    for k in keys.iter_mut() {
        let Some(actions) = k.as_object_mut().and_then(|o| o.shift_remove("do")) else { continue };
        let frame = k["frame"].clone();
        for (n, act) in actions.as_object().into_iter().flatten() {
            let b = bone(n)?;
            let rots = k.as_object_mut().unwrap().entry("rot").or_insert(serde_json::json!({}));
            if rots.as_object().into_iter().flatten().any(|(m, _)| bone(m).ok() == Some(b)) {
                return Err(format!("frame {frame}: '{n}' tem rot/do duplicado"));
            }
            let rb = &model.bones[b];
            let deg = semantic_rot(act.as_object().ok_or("do precisa ser objeto")?, (rb.tail - rb.head).to_array(), rb.head.x)
                .map_err(|e| format!("frame {frame}, {n}: {e}"))?;
            rots[n] = serde_json::json!(deg);
        }
    }
    // IK: ponta -> cadeia
    let foot = Regex::new("(?i)foot|toe|paw").unwrap();
    let mut iks: Vec<IkTrack> = vec![];
    for k in &keys {
        for n in k["ik"].as_object().into_iter().flatten().map(|(n, _)| n) {
            let end = bone(n)?;
            if iks.iter().any(|t| t.end == end) {
                continue;
            }
            let low = model.bones[end].parent.ok_or(format!("ik em '{n}' precisa de 2 ossos acima"))?;
            let up = model.bones[low].parent.ok_or(format!("ik em '{n}' precisa de 2 ossos acima"))?;
            let default = if foot.is_match(&model.bones[end].name) { DVec3::NEG_Y } else { DVec3::Y };
            iks.push(IkTrack { end, low, up, pole: *poles.get(&end).unwrap_or(&default), loc: vec![], euler: vec![] });
        }
    }
    let chain: Vec<usize> = iks.iter().flat_map(|t| [t.end, t.low, t.up]).collect();
    let mut tracks: HashMap<usize, Tracks> = HashMap::new();
    let mut animated: Vec<usize> = vec![];
    let mark = |b: usize, animated: &mut Vec<usize>| {
        if !animated.contains(&b) {
            animated.push(b);
        }
    };
    for k in &keys {
        let f = k["frame"].as_i64().unwrap_or(0);
        if f < 1 || f as usize > frames {
            return Err(format!("frame {f} fora de 1..{frames}"));
        }
        let f = f as f64;
        let explicit = interp_of(k);
        for (n, off) in k["ik"].as_object().into_iter().flatten() {
            let end = bone(n)?;
            let t = iks.iter_mut().find(|t| t.end == end).unwrap();
            let target = model.bones[end].head + DVec3::from_array(vec3(off, "ik")?);
            let rot = match k["rot"].get(n) {
                Some(r) => vec3(r, "rot")?.map(f64::to_radians),
                None => [0.0; 3],
            };
            let interp = next_interp(explicit, t.loc.last().map(|k| k.interp));
            t.loc.push(Key { frame: f, value: target.to_array(), interp });
            t.euler.push(Key { frame: f, value: rot, interp });
            mark(end, &mut animated);
        }
        for (n, deg) in k["rot"].as_object().into_iter().flatten() {
            let b = bone(n)?;
            if iks.iter().any(|t| t.end == b) {
                if k["ik"].get(n).is_none() {
                    return Err(format!("frame {f}: rot de '{n}' (ponta de IK) precisa de ik na mesma key"));
                }
                continue;
            }
            if chain.contains(&b) {
                return Err(format!("'{n}' é controlado pelo IK, não aceita rot"));
            }
            let tr = tracks.entry(b).or_default();
            let mut q = euler_deg(vec3(deg, "rot")?);
            if let Some(prev) = tr.rot.last() {
                if q.dot(DQuat::from_xyzw(prev.value[1], prev.value[2], prev.value[3], prev.value[0])) < 0.0 {
                    q = -q; // make_compatible: evita flip
                }
            }
            let interp = next_interp(explicit, tr.rot.last().map(|k| k.interp));
            tr.rot.push(Key { frame: f, value: [q.w, q.x, q.y, q.z], interp });
            mark(b, &mut animated);
        }
        for (n, off) in k["move"].as_object().into_iter().flatten() {
            let b = bone(n)?;
            let tr = tracks.entry(b).or_default();
            let interp = next_interp(explicit, tr.loc.last().map(|k| k.interp));
            tr.loc.push(Key { frame: f, value: vec3(off, "move")?, interp });
            mark(b, &mut animated);
        }
    }
    if tracks.is_empty() && iks.is_empty() {
        return Err("nenhuma key".into());
    }
    let nb = model.bones.len();
    let mut deltas = Vec::with_capacity(frames);
    let mut own = Vec::with_capacity(frames);
    let mut missed: Vec<(usize, Vec<usize>)> = vec![];
    for fi in 0..frames {
        let f = (fi + 1) as f64;
        let mut local = vec![DMat4::IDENTITY; nb];
        for (&b, tr) in &tracks {
            let head = model.bones[b].head;
            let q = if tr.rot.is_empty() {
                DQuat::IDENTITY
            } else {
                let [w, x, y, z] = eval_curve(&tr.rot, f);
                DQuat::from_xyzw(x, y, z, w).normalize()
            };
            let off = if tr.loc.is_empty() { DVec3::ZERO } else { DVec3::from_array(eval_curve(&tr.loc, f)) };
            local[b] = DMat4::from_translation(off) * about(head, q);
        }
        let mut d = vec![DMat4::IDENTITY; nb];
        let fk = |b: usize, d: &mut Vec<DMat4>, local: &Vec<DMat4>| {
            d[b] = model.bones[b].parent.map_or(DMat4::IDENTITY, |p| d[p]) * local[b];
        };
        for &b in &model.order {
            fk(b, &mut d, &local);
        }
        for t in &iks {
            for b in [t.up, t.low, t.end] {
                local[b] = DMat4::IDENTITY;
            }
            fk(t.up, &mut d, &local);
            fk(t.low, &mut d, &local);
            let bones = &model.bones;
            let root = d[t.up].transform_point3(bones[t.up].head);
            let goal = DVec3::from_array(eval_curve(&t.loc, f));
            let a = (bones[t.low].head - bones[t.up].head).length();
            let b = (bones[t.end].head - bones[t.low].head).length();
            let mut line = goal - root;
            let dist = line.length().max((a - b).abs() + 1e-4).min(a + b - 1e-5);
            if (line.length() - dist).abs() > 0.005 * (a + b) {
                match missed.iter_mut().find(|(n, _)| *n == t.end) {
                    Some((_, fs)) => fs.push(fi + 1),
                    None => missed.push((t.end, vec![fi + 1])),
                }
            }
            line = line.normalize_or_zero();
            let mut side = t.pole - line * t.pole.dot(line);
            if side.length_squared() < 1e-8 {
                let fb = if line.x.abs() < 0.9 { DVec3::X } else { DVec3::Z };
                side = fb - line * fb.dot(line);
            }
            side = side.normalize();
            let cos = ((a * a + dist * dist - b * b) / (2.0 * a * dist)).clamp(-1.0, 1.0);
            let joint = root + (line * cos + side * (1.0 - cos * cos).sqrt()) * a;
            // up: gira em torno da própria cabeça até o joelho/cotovelo cair em `joint`
            let low_head = d[t.low].transform_point3(bones[t.low].head);
            let swing = DQuat::from_rotation_arc((low_head - root).normalize(), (joint - root).normalize());
            d[t.up] = about(root, swing) * d[t.up];
            fk(t.low, &mut d, &local);
            let low_head = d[t.low].transform_point3(bones[t.low].head);
            let end_head = d[t.low].transform_point3(bones[t.end].head);
            let want = root + line * dist;
            let swing = DQuat::from_rotation_arc((end_head - low_head).normalize(), (want - low_head).normalize());
            d[t.low] = about(low_head, swing) * d[t.low];
            // ponta: orientação absoluta (rot do alvo) na nova posição
            let end_head = d[t.low].transform_point3(bones[t.end].head);
            let e = eval_curve(&t.euler, f);
            let q = DQuat::from_rotation_z(e[2]) * DQuat::from_rotation_y(e[1]) * DQuat::from_rotation_x(e[0]);
            d[t.end] = DMat4::from_translation(end_head - bones[t.end].head) * about(bones[t.end].head, q);
            // descendentes da cadeia seguem
            fn rest_of(b: usize, model: &Model, d: &mut Vec<DMat4>, local: &Vec<DMat4>, skip: &[usize]) {
                for &c in &model.bones[b].children {
                    if !skip.contains(&c) {
                        d[c] = d[b] * local[c];
                    }
                    rest_of(c, model, d, local, skip);
                }
            }
            let skip = [t.up, t.low, t.end];
            for b in skip {
                rest_of(b, model, &mut d, &local, &skip);
            }
        }
        let q: Vec<DQuat> = (0..nb)
            .map(|b| {
                let parent = model.bones[b].parent.map_or(DQuat::IDENTITY, |p| rot_of(&d[p]));
                (parent.inverse() * rot_of(&d[b])).normalize()
            })
            .collect();
        deltas.push(d);
        own.push(q);
    }
    for t in &iks {
        for b in [t.low, t.up] {
            if !animated.contains(&b) {
                animated.push(b);
            }
        }
    }
    let unreachable = missed
        .into_iter()
        .map(|(b, fs)| format!("alvo IK fora do alcance em {}: {} frames (primeiro {})", model.bones[b].name, fs.len(), fs[0]))
        .collect();
    Ok(Anim { frames, fps, deltas, own, unreachable, animated })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(frame: f64, v: f64, interp: Interp) -> Key<1> {
        Key { frame, value: [v], interp }
    }

    #[test]
    fn curves_behave_like_blender() {
        let keys = [k(1.0, 0.0, Interp::Suave), k(11.0, 10.0, Interp::Suave)];
        assert_eq!(eval_curve(&keys, 6.0)[0], 5.0); // ease in/out simétrico
        assert!(eval_curve(&keys, 2.0)[0] < 1.0); // sai devagar
        let lin = [k(1.0, 0.0, Interp::Linear), k(11.0, 10.0, Interp::Suave)];
        assert!((eval_curve(&lin, 2.0)[0] - 1.0).abs() < 1e-12);
        let hold = [k(1.0, 0.0, Interp::Segura), k(11.0, 10.0, Interp::Suave)];
        assert_eq!(eval_curve(&hold, 10.9)[0], 0.0);
        assert_eq!(eval_curve(&hold, 11.0)[0], 10.0);
        assert_eq!(eval_curve(&keys, 50.0)[0], 10.0);
        assert_eq!(next_interp(None, Some(Interp::Linear)), Interp::Linear);
        assert_eq!(next_interp(None, Some(Interp::Segura)), Interp::Suave);
    }

    #[test]
    fn euler_matches_blender_order() {
        // Blender: Euler((90, 0, 90), 'XYZ') leva +Y para +Z... checa composição Z*Y*X
        let q = euler_deg([90.0, 0.0, 90.0]);
        let v = q * DVec3::Y;
        assert!((v - DVec3::Z).length() < 1e-9, "{v}");
    }
}
