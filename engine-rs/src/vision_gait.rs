//! Authored frontal walk, with a continuous confidence layer before Foot IK.
use crate::spec::Res;
use serde_json::{json, Value};
use std::f64::consts::{PI, TAU};

const N: usize = 30;

pub fn confidence(spec: &Value) -> Res<Option<f64>> {
    spec.get("VisionConfidence")
        .map(|v| {
            v.as_f64()
                .filter(|n| (0.0..=1.0).contains(n))
                .ok_or_else(|| "VisionConfidence deve ser um número entre 0 e 1".into())
        })
        .transpose()
}

fn mix(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}
fn ease(t: f64) -> f64 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}
fn vec(v: &Value) -> Res<[f64; 3]> {
    let msg = "VisionConfidence requer a base da caminhada frontal de referência";
    Ok([
        v[0].as_f64().ok_or(msg)?,
        v[1].as_f64().ok_or(msg)?,
        v[2].as_f64().ok_or(msg)?,
    ])
}

struct Foot {
    target: [f64; 3],
    pitch: f64,
}
fn foot(i: f64, right: bool, c: f64, step: f64) -> Foot {
    let contact = if right { mix(15.8, 15.28, c) } else { 0. };
    let stance = if right {
        mix(18.0, 16.45, c)
    } else {
        mix(17.9, 16.25, c)
    };
    let p = (i - contact).rem_euclid(N as f64);
    let lead = -step
        * (7.5
            + if right {
                mix(-0.31, -0.12, c)
            } else {
                mix(0.31, 0.12, c)
            });
    let side = if right { 1. } else { -1. };
    let anchor_x = side * mix(0.008, 0.0121, c);
    let heel = -mix(4.4, 6.7, c);
    let toe = mix(7.2, 9.6, c);
    let (x, mut y, mut z, pitch) = if p <= stance {
        let roll =
            heel * (1. - ease(p / mix(4.6, 4.1, c))) + toe * ease((p - (stance - 4.7)) / 4.7);
        (anchor_x, lead + p * step, 0., roll)
    } else {
        let t = (p - stance) / (N as f64 - stance);
        let lift = (PI * t).sin().powf(1.35);
        // Equal contact velocity and zero vertical velocity at both ends.
        (
            anchor_x - side * mix(0.010, 0.017, c) * (PI * t).sin().powi(2),
            lead + p * step - N as f64 * step * ease((t - 0.14) / 0.72),
            lift * mix(if right { 0.046 } else { 0.048 }, 0.054, c),
            mix(toe, heel, ease(t)),
        )
    };
    // Rock about a fixed point on the boot, in the same actor space as Foot IK.
    let (s, co) = pitch.to_radians().sin_cos();
    let py = if pitch < 0. { 0.025 } else { -0.05897 };
    let pz = -0.08736;
    y += py - (py * co - pz * s);
    z += pz - (py * s + pz * co);
    Foot {
        target: [x, y, z],
        pitch,
    }
}

pub fn generate(spec: &Value) -> Res<Option<Value>> {
    let Some(c) = confidence(spec)? else {
        return Ok(None);
    };
    let base = spec["keys"]
        .as_array()
        .ok_or("VisionConfidence requer as keys da base")?;
    if spec["frames"].as_u64() != Some(31)
        || base.len() != N + 1
        || spec["loop"] != true
        || base
            .iter()
            .enumerate()
            .any(|(i, k)| k["frame"].as_u64() != Some(i as u64 + 1))
    {
        return Err("VisionConfidence requer a base frontal de 31 quadros em loop".into());
    }
    let fps = spec["fps"].as_f64().unwrap_or(30.);
    let speed = mix(0.627, 0.759, c);
    let mut driven = spec.clone();
    driven["speed"] = json!(speed);
    if driven.get("body_physics").is_some() {
        driven["body_physics"]["velocity"] = json!([[1, 0, speed, 0]]);
    }
    for (i, source) in base[..N].iter().enumerate() {
        let frame = i as f64;
        let angle = frame * TAU / N as f64;
        let shy = 1. - c;
        // An asymmetric delay before settling over the right leg; feet never pause/slip.
        let near_right = ((angle - 3.15).cos() * 0.5 + 0.5).powi(9);
        let phase = (frame - (0.22 + 0.93 * shy) * near_right).rem_euclid(N as f64);
        let before = phase.floor() as usize;
        let after = (before + 1) % N;
        let blend = phase.fract();
        let lo = vec(&base[before]["move"]["Hips"])?;
        let hi = vec(&base[after]["move"]["Hips"])?;
        let mut hip = std::array::from_fn::<_, 3, _>(|j| mix(lo[j], hi[j], blend));
        hip[0] *= mix(0.82, 0.95, c);
        hip[1] += shy * (0.008 * near_right - 0.002);
        hip[2] += mix(0.004, 0.001, c);
        let key = &mut driven["keys"][i];
        key["move"]["Hips"] = json!(hip);
        for name in ["Hips", "Spine", "Chest"] {
            let mut r = vec(&source["rot"][name])?;
            r[2] *= mix(0.78, 0.98, c);
            r[0] += match name {
                "Hips" => 0.4_f64,
                "Spine" => 1.45,
                _ => 1.15,
            } * shy;
            if name == "Hips" {
                r[1] *= mix(0.87, 1., c);
            }
            key["rot"][name] = json!(r);
        }
        let mut head = vec(&source["rot"]["Head"])?;
        head[0] += mix(6.9, 2.2, c) + shy * 1.45 * near_right;
        // One restrained scan across every two steps, not head bob per footfall.
        head[2] += mix(3.7, 1.0, c) * (angle - 0.35).sin() + 0.38 * shy * (2. * angle + 0.4).sin();
        key["rot"]["Head"] = json!(head);
        for (bone, side, right) in [("Foot.L", "e", false), ("Foot.R", "d", true)] {
            let f = foot(frame, right, c, speed / fps);
            key["ik"][bone] = json!(f.target);
            key["rot"][bone] = json!([f.pitch, 0, 0]);
            let upper = format!("braco_{side}");
            let lower = format!("antebraco_{side}");
            let arm = source["do"][&upper]["frente"]
                .as_f64()
                .ok_or("VisionConfidence requer braços da base")?;
            let down = source["do"][&upper]["baixo"]
                .as_f64()
                .ok_or("VisionConfidence requer braços da base")?;
            let bend = source["do"][&lower]["frente"]
                .as_f64()
                .ok_or("VisionConfidence requer cotovelos da base")?;
            key["do"][&upper]["baixo"] = json!(down + mix(2.0, -1.25, c));
            key["do"][&upper]["frente"] = json!(mix(1.8, 1.0, c) + (arm - 1.) * mix(0.60, 0.92, c));
            key["do"][&lower]["frente"] = json!(bend + mix(1.6, 0.25, c));
        }
    }
    driven["keys"][N] = driven["keys"][0].clone();
    driven["keys"][N]["frame"] = json!(N + 1);
    Ok(Some(driven))
}

/// Cancels inherited rotation in actor space, while retaining the animated
/// head joint position. This is a walk pose, not a look-at or scan animation.
pub fn stabilize_head(
    spec: &Value,
    model: &crate::model::Model,
    anim: &mut crate::animator::Anim,
) -> Res<()> {
    match spec.get("stabilize_head") {
        None | Some(Value::Bool(false)) => return Ok(()),
        Some(Value::Bool(true)) => {}
        _ => return Err("stabilize_head precisa ser true ou false".into()),
    }
    use glam::{DMat4, DQuat};
    let c = confidence(spec)?.ok_or("stabilize_head requer VisionConfidence")?;
    let b = model
        .bone("Head")
        .ok_or("stabilize_head: osso Head ausente")?;
    let bone = &model.bones[b];
    let goal = DQuat::from_rotation_x(mix(7.0, 2.0, c).to_radians());
    let mut descendants = bone.children.clone();
    let mut i = 0;
    while i < descendants.len() {
        descendants.extend_from_slice(&model.bones[descendants[i]].children);
        i += 1;
    }
    for f in 0..anim.frames {
        let old = anim.deltas[f][b];
        let pivot = old.transform_point3(bone.head);
        let fixed = DMat4::from_rotation_translation(goal, pivot - goal * bone.head);
        let correction = fixed * old.inverse();
        anim.deltas[f][b] = fixed;
        for &d in &descendants {
            anim.deltas[f][d] = correction * anim.deltas[f][d];
        }
        let parent = bone.parent.map_or(DQuat::IDENTITY, |p| {
            anim.deltas[f][p].to_scale_rotation_translation().1
        });
        anim.own[f][b] = (parent.inverse() * goal).normalize();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contact_pivot_is_fixed_after_forward_motion_compensation() {
        for c in [0., 0.27, 0.62, 1.] {
            for right in [false, true] {
                let step = mix(0.627, 0.759, c) / 30.;
                let contact = if right { mix(15.8, 15.28, c) } else { 0. };
                let stance = if right {
                    mix(18.0, 16.45, c)
                } else {
                    mix(17.9, 16.25, c)
                };
                for frame in 0..80 {
                    let p = (frame as f64 / 80.) * stance;
                    let f = foot(contact + p, right, c, step);
                    let (s, co) = f.pitch.to_radians().sin_cos();
                    let py = if f.pitch < 0. { 0.025 } else { -0.05897 };
                    let pz = -0.08736;
                    let lead = -step
                        * (7.5
                            + if right {
                                mix(-0.31, -0.12, c)
                            } else {
                                mix(0.31, 0.12, c)
                            });
                    assert!((f.target[1] + py * co - pz * s - p * step - lead - py).abs() < 1e-10);
                    assert!((f.target[2] + py * s + pz * co - pz).abs() < 1e-10);
                }
            }
        }
    }
}
