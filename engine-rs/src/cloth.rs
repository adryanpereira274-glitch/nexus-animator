//! Física de roupa "light" (ossos Roupa_*): port de sim_cloth do compile.py (molas a ~120 passos/s,
//! colisão com cápsulas das pernas, vento pela velocidade do chão, loop fechado). Grava nos deltas da animação.
use glam::{DMat4, DQuat, DVec3, EulerRot};
use serde_json::Value;

use crate::animator::Anim;
use crate::model::Model;
use crate::spec::Res;

// Os mesmos números estão em compile.py e unity/RoupaFisica.cs
const TURN: f64 = 3.5 * std::f64::consts::PI / 180.0;
const CHAINS: usize = 12;
const LINKS: usize = 3;
const FABRICS: [(&str, (f64, f64, f64)); 3] = [("leve", (0.015, 0.07, 0.12)), ("medio", (0.02, 0.07, 0.08)), ("couro", (0.07, 0.18, 0.04))];

fn closest(p: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let ab = b - a;
    a + ab * ((p - a).dot(ab) / ab.length_squared().max(1e-12)).clamp(0.0, 1.0)
}

/// Valida `cloth` e os Roupa_* na spec (vale mesmo sem simular).
pub fn check(spec: &Value) -> Res<()> {
    let kind = spec.get("cloth").and_then(Value::as_str).unwrap_or("medio");
    if kind != "off" && !FABRICS.iter().any(|(k, _)| *k == kind) {
        return Err("cloth deve ser leve, medio, couro ou off".into());
    }
    let keyed = spec["keys"].as_array().into_iter().flatten().any(|k| {
        ["rot", "move"].iter().any(|f| k[*f].as_object().is_some_and(|o| o.keys().any(|n| n.starts_with("Roupa_"))))
    });
    if kind != "off" && keyed {
        return Err("ossos Roupa_* são automáticos; para animar à mão use \"cloth\": \"off\"".into());
    }
    Ok(())
}

/// Simula e escreve os deltas dos Roupa_*. Devolve se simulou.
pub fn simulate(spec: &Value, model: &Model, anim: &mut Anim) -> Res<bool> {
    check(spec)?;
    let kind = spec.get("cloth").and_then(Value::as_str).unwrap_or("medio");
    if kind == "off" {
        return Ok(false);
    }
    let Some(info) = model.cloth.as_ref() else {
        if model.bones.iter().any(|b| b.name.starts_with("Roupa_")) {
            return Err(format!("{} sem dados da roupa (GLB antigo): reconverta com `mvp export-glb` o .blend de origem", model.glb.display()));
        }
        return Ok(false);
    };
    let (stiff, drag, lag) = FABRICS.iter().find(|(k, _)| *k == kind).unwrap().1;
    let bone = |n: &str| model.bone(n).ok_or(format!("osso {n} da roupa não está no modelo"));
    let hips = bone(info["hips"].as_str().ok_or("cloth.hips")?)?;
    let mut chains = vec![];
    for c in 0..CHAINS {
        chains.push((0..LINKS).map(|j| bone(&format!("Roupa_{c:02}_{j}"))).collect::<Res<Vec<_>>>()?);
    }
    let b = &model.bones;
    let rest: Vec<Vec<DVec3>> = chains.iter().map(|ch| std::iter::once(b[ch[0]].head).chain(ch.iter().map(|&n| b[n].tail)).collect()).collect();
    let center = b[hips].head;
    let mut legs: Vec<(usize, usize, f64)> = vec![];
    if spec.get("cloth_collision").and_then(Value::as_bool).unwrap_or(true) {
        for l in info["legs"].as_array().into_iter().flatten() {
            legs.push((bone(l[0].as_str().unwrap_or(""))?, bone(l[1].as_str().unwrap_or(""))?, l[2].as_f64().unwrap_or(0.0)));
        }
    }
    let count = anim.frames;
    let frames: Vec<(DMat4, Vec<(DVec3, DVec3)>)> = (0..count)
        .map(|f| (anim.deltas[f][hips], legs.iter().map(|&(a, z, _)| (anim.point(f, a, b[a].head), anim.point(f, z, b[z].head))).collect()))
        .collect();

    // só giro vertical e posição do quadril: o tecido continua caindo para baixo
    let follow = |delta: &DMat4| {
        let yaw = DQuat::from_mat4(delta).to_euler(EulerRot::ZYX).0; // Blender XYZ = Rz·Ry·Rx
        DMat4::from_translation(delta.transform_point3(center)) * DMat4::from_rotation_z(yaw) * DMat4::from_translation(-center)
    };
    let outward = |q: DVec3| {
        let o = DVec3::new(q.x - center.x, q.y - center.y, 0.0);
        if o.length() > 1e-5 { o.normalize() } else { DVec3::NEG_Y }
    };
    let rest_caps: Vec<(DVec3, DVec3)> = legs.iter().map(|&(a, z, _)| (b[a].head, b[z].head)).collect();
    // ponto que já está por dentro da perna no repouso não colide (senão seria jogado para fora)
    let limits: Vec<Vec<Vec<f64>>> = rest
        .iter()
        .map(|chain| {
            chain
                .iter()
                .map(|&q| {
                    legs.iter()
                        .zip(&rest_caps)
                        .map(|(&(_, _, r), &(a, z))| {
                            let d = q - closest(q, a, z);
                            if d.dot(outward(q)) < 0.0 { 0.0 } else { r.min(d.length()) }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    let lengths: Vec<Vec<f64>> = rest.iter().map(|q| (0..LINKS).map(|j| (q[j + 1] - q[j]).length()).collect()).collect();
    let collide = |mut point: DVec3, out: DVec3, caps: &[(DVec3, DVec3)], limit: &[f64]| {
        for (&(a, z), &r) in caps.iter().zip(limit) {
            let d = point - closest(point, a, z);
            let along = d.dot(out);
            let side = (d - out * along).length();
            if side < r {
                // empurra só para fora do corpo: contínuo, não troca de lado quando a perna passa
                let need = (r * r - side * side).sqrt();
                if along < need {
                    point += out * (need - along);
                }
            }
        }
        point
    };

    let fps = anim.fps.max(1);
    let sub = ((120.0 / fps as f64).round_ties_even() as usize).max(1);
    let looped = spec.get("loop").is_some_and(|v| crate::app::truthy(Some(v))) && count > 2;
    let period = if looped { count - 1 } else { count };
    let wind = DVec3::new(0.0, spec.get("speed").and_then(Value::as_f64).unwrap_or(0.0) * lag, 0.0);
    let moves: Vec<DMat4> = frames.iter().map(|(h, _)| follow(h)).collect();
    let order: Vec<usize> = if looped { (0..period * 6).map(|i| i % period).collect() } else { std::iter::repeat_n(0, fps as usize).chain(0..count).collect() };
    let first = order.len() - period;
    let mut pos: Vec<Vec<DVec3>> = rest.iter().map(|ch| ch.iter().map(|&q| moves[0].transform_point3(q)).collect()).collect();
    let mut prev = pos.clone();
    let mut record: Vec<Vec<Vec<DVec3>>> = vec![];
    let mut last = order[0];
    for (step, &f) in order.iter().enumerate() {
        let (m0, m1) = (moves[last], moves[f]);
        let (q0, q1) = (DQuat::from_mat4(&m0), DQuat::from_mat4(&m1));
        for k in 1..=sub {
            let t = k as f64 / sub as f64;
            let caps: Vec<(DVec3, DVec3)> = frames[last].1.iter().zip(&frames[f].1).map(|(&(a0, b0), &(a1, b1))| (a0.lerp(a1, t), b0.lerp(b1, t))).collect();
            let turn = q0.slerp(q1, t);
            for (c, chain) in rest.iter().enumerate() {
                pos[c][0] = m0.transform_point3(chain[0]).lerp(m1.transform_point3(chain[0]), t);
                let out = turn * outward(chain[1]);
                for j in 1..=LINKS {
                    let (p, head, length) = (pos[c][j], pos[c][j - 1], lengths[c][j - 1]);
                    let shape = head + turn * (chain[j] - chain[j - 1]) + wind / LINKS as f64;
                    let mut new = p + (p - prev[c][j]) * (1.0 - drag) + (shape - p) * stiff;
                    prev[c][j] = p;
                    for _ in 0..2 {
                        new = head + (new - head).normalize_or_zero() * length;
                        let middle = (head + new) / 2.0;
                        new += collide(middle, out, &caps, &limits[c][j]) - middle;
                        new = collide(new, out, &caps, &limits[c][j]);
                    }
                    // giro máximo por passo: sem isso o osso chicoteia quando a perna bate
                    let (old, mut want) = ((p - head).normalize_or_zero(), (new - head).normalize_or_zero());
                    let angle = if old == DVec3::ZERO || want == DVec3::ZERO { 0.0 } else { old.angle_between(want) };
                    if angle > TURN {
                        let axis = old.cross(want).normalize_or_zero();
                        if axis != DVec3::ZERO {
                            want = DQuat::from_axis_angle(axis, TURN) * old;
                        }
                    }
                    pos[c][j] = head + want * length;
                }
            }
        }
        last = f;
        if step >= first {
            record.push(pos.clone());
        }
    }
    if looped {
        // espalha a sobra da emenda pela volta inteira para o loop fechar exato
        let (r0, rl) = (record[0].clone(), record[record.len() - 1].clone());
        record.push(r0.clone());
        for i in 1..period {
            for c in 0..CHAINS {
                for j in 0..=LINKS {
                    record[i][c][j] += (r0[c][j] - rl[c][j]) * (i as f64 / period as f64);
                }
            }
        }
    }

    // pontos -> deltas: cada osso parte do pai posado e gira (pela cabeça) até apontar para o ponto
    for (f, points) in record.iter().enumerate().take(count) {
        for (c, chain) in chains.iter().enumerate() {
            let mut parent = anim.deltas[f][hips];
            for (j, &n) in chain.iter().enumerate() {
                let head = parent.transform_point3(b[n].head);
                let dir = parent.transform_vector3(b[n].tail - b[n].head).normalize_or_zero();
                let want = (points[c][j + 1] - head).normalize_or_zero();
                let swing = if dir == DVec3::ZERO || want == DVec3::ZERO { DQuat::IDENTITY } else { DQuat::from_rotation_arc(dir, want) };
                let d = DMat4::from_translation(head) * DMat4::from_quat(swing) * DMat4::from_translation(-head) * parent;
                anim.deltas[f][n] = d;
                anim.own[f][n] = DQuat::from_mat4(&parent).inverse() * DQuat::from_mat4(&d);
                parent = d;
            }
        }
    }
    Ok(true)
}
