use glam::{DMat4, DQuat, DVec3, EulerRot, Vec3};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    animator::Anim,
    model::{gltf_to_arm_matrix, Model},
    spec::Res,
};

// Both apps compile the same solver. No renderer/UI dependency.
#[allow(dead_code)]
#[path = "../../../MVP anime models/crates/forge-core/src/body_physics.rs"]
mod solver;
use solver::{BodyPhysics, Lod, Motion, Profile, Region};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Setup {
    profile: Profile,
    driver: String,
    // One-based sample frame and X/Y/Z in Forge axes (Y up, +Z forward).
    #[serde(default)]
    velocity: Vec<(usize, f32, f32, f32)>,
    #[serde(default)]
    impulses: Vec<(usize, f32, f32, f32)>,
}

fn vec(k: &(usize, f32, f32, f32)) -> Vec3 {
    Vec3::new(k.1, k.2, k.3)
}

fn external_velocity(keys: &[(usize, f32, f32, f32)], frame: usize) -> Vec3 {
    let frame = frame + 1;
    let next = keys.partition_point(|k| k.0 <= frame);
    match (
        next.checked_sub(1).and_then(|i| keys.get(i)),
        keys.get(next),
    ) {
        (Some(a), Some(b)) => vec(a).lerp(vec(b), (frame - a.0) as f32 / (b.0 - a.0) as f32),
        (Some(a), None) | (None, Some(a)) => vec(a),
        _ => Vec3::ZERO,
    }
}

fn to_forge(v: DVec3) -> Vec3 {
    DVec3::new(v.x, v.z, -v.y).as_vec3()
}
fn to_arm(v: Vec3) -> DVec3 {
    DVec3::new(v.x as f64, -v.z as f64, v.y as f64)
}
fn rotation(m: DMat4) -> DQuat {
    m.to_scale_rotation_translation().1.normalize()
}

pub fn simulate(spec: &Value, model: &Model, anim: &mut Anim) -> Res<Option<Value>> {
    let Some(raw) = spec.get("body_physics") else {
        return Ok(None);
    };
    let setup: Setup =
        serde_json::from_value(raw.clone()).map_err(|e| format!("body_physics: {e}"))?;
    let p = &setup.profile;
    if !p.valid() {
        return Err("body_physics: perfil Forge inválido".into());
    }
    if p.lod == Lod::Off {
        return Ok(Some(json!({"lod":p.lod,"bindings":[]})));
    }
    if anim.frames < 2 || anim.fps <= 0 {
        return Err("body_physics: clipe precisa de tempo e dois quadros".into());
    }
    let looping = spec["loop"].as_bool().unwrap_or(false) && anim.frames > 2;
    let period = anim.frames - 1;
    let impulses_max = if looping { period } else { anim.frames };
    for (keys, max) in [
        (&setup.velocity, anim.frames),
        (&setup.impulses, impulses_max),
    ] {
        if keys
            .iter()
            .any(|k| !(1..=max).contains(&k.0) || !vec(k).is_finite())
            || keys.windows(2).any(|w| w[0].0 >= w[1].0)
        {
            return Err(
                "body_physics: amostras devem ter quadros válidos, em ordem crescente".into(),
            );
        }
    }
    let driver = model
        .bone(&setup.driver)
        .ok_or_else(|| format!("body_physics: driver ausente: {}", setup.driver))?;
    let mut slots = vec![None; model.bones.len()];
    let mut bindings = Vec::new();
    for region in Region::ALL {
        let Some(name) = &p.regions[region as usize].binding else {
            continue;
        };
        let b = model
            .bone(name)
            .ok_or_else(|| format!("body_physics: osso ausente: {name}"))?;
        if b == driver
            || (model.bones[b].name.starts_with("Roupa_") && spec["cloth"].as_str() != Some("off"))
        {
            return Err(format!(
                "body_physics: '{name}' já controla o driver ou a simulação de roupa"
            ));
        }
        if slots[b].replace(region).is_some() {
            return Err(format!("body_physics: '{name}' usado por duas regiões"));
        }
        bindings.push(json!({"region":region, "bone":name}));
    }
    if bindings.is_empty() {
        return Err("body_physics: perfil sem ossos vinculados".into());
    }
    let mut a = Some(driver);
    while let Some(b) = a {
        if slots[b].is_some() {
            return Err("body_physics: o driver não pode herdar um osso físico".into());
        }
        a = model.bones[b].parent;
    }

    let dt = 1.0 / anim.fps as f32;
    let h = model.bones[driver].head;
    let motion: Vec<_> = (0..anim.frames)
        .map(|f| {
            let f = if looping && f == period { 0 } else { f };
            let prev = if looping && f == 0 {
                period - 1
            } else {
                f.saturating_sub(1)
            };
            let next = (f + 1).min(period);
            let span = if prev == f || next == f { dt } else { 2.0 * dt };
            let qa = rotation(anim.deltas[prev][driver]);
            let qb = rotation(anim.deltas[next][driver]);
            let mut q = (qb * qa.inverse()).normalize();
            if q.w < 0.0 {
                q = -q;
            }
            Motion {
                linear_velocity: to_forge(
                    anim.point(next, driver, h) - anim.point(prev, driver, h),
                ) / span
                    + external_velocity(&setup.velocity, f),
                angular_velocity: to_forge(q.to_scaled_axis()) / span,
                ..Motion::default()
            }
        })
        .collect();

    let mut physics = BodyPhysics::default();
    physics.reset(motion[0]);
    let advance = |sim: &mut BodyPhysics, f: usize| {
        if let Ok(i) = setup.impulses.binary_search_by_key(&f, |k| k.0) {
            sim.force_impulse(vec(&setup.impulses[i]));
        }
        // A low-FPS clip can span more than the solver's 100ms catch-up window.
        let n = (dt / 0.05).ceil() as u32;
        for k in 1..=n {
            let t = k as f32 / n as f32;
            let a = motion[f - 1];
            let b = motion[f];
            sim.advance(
                dt / n as f32,
                p,
                Motion {
                    linear_velocity: a.linear_velocity.lerp(b.linear_velocity, t),
                    angular_velocity: a.angular_velocity.lerp(b.angular_velocity, t),
                    gravity_local: b.gravity_local,
                },
            );
        }
    };
    // Warm the springs on preceding cycles instead of restarting at the seam.
    if looping {
        let cycles = (4.0 / (period as f32 * dt)).ceil().clamp(2.0, 16.0) as usize;
        for _ in 0..cycles {
            for f in 1..=period {
                advance(&mut physics, f);
            }
        }
    }

    let c = gltf_to_arm_matrix();
    let mut inherited = vec![None; model.bones.len()];
    for f in 0..anim.frames {
        if f > 0 {
            advance(&mut physics, f);
        }
        for &b in &model.order {
            let bone = &model.bones[b];
            let parent_offset: Option<DMat4> = bone.parent.and_then(|i| inherited[i]);
            let base = anim.deltas[f][b];
            let posed = parent_offset.map_or(base, |x| x * base);
            let offset = slots[b].map(|r| physics.offset(r, p));
            let Some(o) =
                offset.filter(|o| o.translation != Vec3::ZERO || o.rotation_degrees != Vec3::ZERO)
            else {
                inherited[b] = parent_offset;
                if parent_offset.is_some() {
                    anim.deltas[f][b] = posed;
                }
                continue;
            };
            let world_axes = rotation(posed * c * bone.rest_world_gltf);
            let e = o.rotation_degrees.as_dvec3() * (std::f64::consts::PI / 180.0);
            let local = DQuat::from_euler(EulerRot::XYZ, e.x, e.y, e.z);
            let swing = world_axes * local * world_axes.inverse();
            let pivot = posed.transform_point3(bone.head);
            let correction = DMat4::from_translation(pivot + to_arm(o.translation))
                * DMat4::from_quat(swing)
                * DMat4::from_translation(-pivot);
            let result = correction * posed;
            anim.deltas[f][b] = result;
            inherited[b] = Some(parent_offset.map_or(correction, |q| correction * q));
            let parent = bone
                .parent
                .map_or(DQuat::IDENTITY, |i| rotation(anim.deltas[f][i]));
            anim.own[f][b] = (parent.inverse() * rotation(result)).normalize();
        }
    }
    Ok(Some(
        json!({"lod": p.lod,"fixed_hz": p.fixed_hz,"substeps":p.substeps,"bindings":bindings}),
    ))
}
