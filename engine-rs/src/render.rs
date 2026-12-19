//! Rasterizador em CPU das folhas de fotos (frente, direita, costas, esquerda) no lugar do render do Blender.
use glam::DVec3;
use image::{Rgb, RgbImage};

const BG: Rgb<u8> = Rgb([48, 48, 48]);
const GROUND: Rgb<u8> = Rgb([90, 90, 90]);
const HEAT_RED: Rgb<u8> = Rgb([255, 0, 0]);
const HEAT_YELLOW: Rgb<u8> = Rgb([255, 191, 0]);
const EPS: f64 = 1e-9;

#[derive(Clone, Copy, Debug)]
pub struct View {
    pub center: DVec3,
    /// largura do quadro em unidades (ortográfica)
    pub width: f64,
}

/// Enquadramento padrão: centro do bbox dos vértices de repouso; width = maior lado do bbox * 1.25.
pub fn default_view(rest: &[DVec3]) -> View {
    let Some(&first) = rest.first() else {
        return View { center: DVec3::ZERO, width: 1.0 };
    };
    let (mut lo, mut hi) = (first, first);
    for &p in rest {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let size = (hi - lo).max_element();
    // shortcut: corpo de tamanho zero cai em largura 1 para não dividir por zero
    View { center: (lo + hi) * 0.5, width: if size > 0.0 { size * 1.25 } else { 1.0 } }
}

/// (direita da tela, direção do olhar) de cada linha: frente, direita, costas, esquerda.
fn cams() -> [(DVec3, DVec3); 4] {
    [
        (DVec3::X, DVec3::Y),
        (DVec3::NEG_Y, DVec3::X),
        (DVec3::NEG_X, DVec3::NEG_Y),
        (DVec3::Y, DVec3::NEG_X),
    ]
}

/// Folha: 4 linhas (frente, direita, costas, esquerda) x uma coluna por quadro, células de `px` x `px`.
pub fn sheet(
    columns: &[Vec<DVec3>],
    triangles: &[[u32; 3]],
    view: &View,
    px: u32,
    heat: Option<&[Vec<f32>]>,
) -> RgbImage {
    let views = vec![*view; columns.len()];
    sheet_views(columns, triangles, &views, px, heat)
}

/// Como `sheet`, mas cada coluna tem seu próprio View (detail: uma coluna por aviso).
pub fn sheet_views(
    columns: &[Vec<DVec3>],
    triangles: &[[u32; 3]],
    views: &[View],
    px: u32,
    heat: Option<&[Vec<f32>]>,
) -> RgbImage {
    assert_eq!(columns.len(), views.len(), "uma View por coluna");
    let mut img = RgbImage::from_pixel(columns.len() as u32 * px, 4 * px, BG);
    for (ci, (pts, view)) in columns.iter().zip(views).enumerate() {
        let heat_col = heat.and_then(|h| h.get(ci)).map(|v| v.as_slice());
        for row in 0..4 {
            let (ox, oy) = (ci as u32 * px, row as u32 * px);
            paint(&mut img, ox, oy, px, pts, triangles, view, row, heat_col);
        }
    }
    img
}

/// Desenha uma célula: fundo, linha do chão (z=0) e malha com z-buffer.
#[allow(clippy::too_many_arguments)]
fn paint(
    img: &mut RgbImage,
    ox: u32,
    oy: u32,
    px: u32,
    pts: &[DVec3],
    tris: &[[u32; 3]],
    view: &View,
    row: usize,
    heat: Option<&[f32]>,
) {
    let (right, look) = cams()[row];
    let pxf = px as f64;
    let w = view.width;

    for y in 0..px {
        for x in 0..px {
            img.put_pixel(ox + x, oy + y, BG);
        }
    }
    // linha do chão: z=0 cai na linha (0.5 - (0 - c.z)/w) * px; desenhada antes da malha
    let ground_row = ((0.5 + view.center.z / w) * pxf).floor();
    if ground_row >= 0.0 && ground_row < pxf {
        for x in 0..px {
            img.put_pixel(ox + x, oy + ground_row as u32, GROUND);
        }
    }

    // projeção: (sx, sy, profundidade) em pixels locais à célula
    let proj: Vec<[f64; 3]> = pts
        .iter()
        .map(|&p| {
            let q = p - view.center;
            [
                (q.dot(right) / w + 0.5) * pxf,
                (0.5 - q.z / w) * pxf,
                q.dot(look),
            ]
        })
        .collect();

    let mut zbuf = vec![f64::INFINITY; (px * px) as usize];
    for t in tris {
        let (ia, ib, ic) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let (a, b, c) = (proj[ia], proj[ib], proj[ic]);

        let denom = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
        if denom.abs() < 1e-12 {
            continue;
        }

        let n = (pts[ib] - pts[ia]).cross(pts[ic] - pts[ia]);
        let len = n.length();
        let facing = if len > 0.0 { (n / len).dot(look).abs() } else { 0.0 };
        let shade = (204.0 * (0.35 + 0.65 * facing)).round().clamp(0.0, 255.0) as u8;
        let hv = heat.map_or(0.0f32, |h| {
            t.iter().map(|&i| h.get(i as usize).copied().unwrap_or(0.0)).fold(0.0f32, f32::max)
        });
        let color = if hv >= 4.0 {
            HEAT_RED
        } else if hv > 1.0 {
            HEAT_YELLOW
        } else {
            Rgb([shade, shade, shade])
        };

        let x0 = a[0].min(b[0]).min(c[0]).floor().max(0.0) as u32;
        let y0 = a[1].min(b[1]).min(c[1]).floor().max(0.0) as u32;
        let x1 = (a[0].max(b[0]).max(c[0]).ceil().min(pxf - 1.0)).max(0.0) as u32;
        let y1 = (a[1].max(b[1]).max(c[1]).ceil().min(pxf - 1.0)).max(0.0) as u32;
        if a[0].max(b[0]).max(c[0]) < 0.0 || a[1].max(b[1]).max(c[1]) < 0.0 {
            continue;
        }
        if a[0].min(b[0]).min(c[0]) >= pxf || a[1].min(b[1]).min(c[1]) >= pxf {
            continue;
        }

        for y in y0..=y1 {
            for x in x0..=x1 {
                let (fx, fy) = (x as f64 + 0.5, y as f64 + 0.5);
                let w0 = ((b[1] - c[1]) * (fx - c[0]) + (c[0] - b[0]) * (fy - c[1])) / denom;
                let w1 = ((c[1] - a[1]) * (fx - c[0]) + (a[0] - c[0]) * (fy - c[1])) / denom;
                let w2 = 1.0 - w0 - w1;
                if w0 < -EPS || w1 < -EPS || w2 < -EPS {
                    continue;
                }
                let z = w0 * a[2] + w1 * b[2] + w2 * c[2];
                let i = (y * px + x) as usize;
                if z < zbuf[i] {
                    zbuf[i] = z;
                    img.put_pixel(ox + x, oy + y, color);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube() -> (Vec<DVec3>, Vec<[u32; 3]>) {
        let c = DVec3::new(0.0, 0.0, 0.5);
        let h = 0.25;
        let v: Vec<DVec3> = (0..8)
            .map(|i| {
                let s = |bit: i32| if i & bit != 0 { h } else { -h };
                c + DVec3::new(s(1), s(2), s(4))
            })
            .collect();
        // quads (cíclicos) das 6 faces
        let quads = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
        let mut tris = Vec::new();
        for q in quads {
            tris.push([q[0], q[1], q[2]]);
            tris.push([q[0], q[2], q[3]]);
        }
        assert_eq!(tris.len(), 12);
        (v, tris)
    }

    #[test]
    fn cubo_desenha_centro_e_fundo_nos_cantos() {
        let (v, tris) = cube();
        let view = default_view(&v);
        let img = sheet(&[v.clone(), v.clone()], &tris, &view, 64, None);
        assert_eq!(img.dimensions(), (128, 256));
        for col in 0..2u32 {
            for row in 0..4u32 {
                let (ox, oy) = (col * 64, row * 64);
                assert_ne!(*img.get_pixel(ox + 32, oy + 32), BG, "centro célula ({col},{row})");
                assert_eq!(*img.get_pixel(ox + 2, oy + 2), BG, "canto célula ({col},{row})");
            }
        }
    }

    #[test]
    fn calor_alto_pinta_vermelho() {
        let (v, tris) = cube();
        let view = default_view(&v);
        let heat = vec![vec![5.0f32; 8], vec![5.0f32; 8]];
        let img = sheet(&[v.clone(), v.clone()], &tris, &view, 64, Some(&heat));
        for col in 0..2u32 {
            for row in 0..4u32 {
                assert_eq!(*img.get_pixel(col * 64 + 32, row * 64 + 32), HEAT_RED);
            }
        }
    }
}
