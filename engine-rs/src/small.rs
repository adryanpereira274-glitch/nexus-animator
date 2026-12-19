//! Folhas reduzidas e rotuladas (`*_small.jpg`) que a IA consegue abrir; porte de `small()` do app.py.
use std::path::{Path, PathBuf};

use font8x8::UnicodeFonts;
use image::{imageops::FilterType, Rgb, RgbImage};
use serde_json::Value;

pub const ANGLES: [&str; 4] = ["frente", "direita", "costas", "esquerda"];

pub enum Label {
    Frame(i64),
    Text(String),
}

fn text(img: &mut RgbImage, x: i64, y: i64, s: &str, color: [u8; 3]) {
    for (row, line) in s.split('\n').enumerate() {
        for (col, ch) in line.chars().enumerate() {
            // shortcut: fonte bitmap 8x8 (ASCII + Latin-1; o resto vira '?'); troque por TTF se precisar de mais
            let glyph = font8x8::BASIC_FONTS.get(ch).or_else(|| font8x8::LATIN_FONTS.get(ch)).or_else(|| font8x8::BASIC_FONTS.get('?'));
            for (gy, bits) in glyph.unwrap_or_default().iter().enumerate() {
                for gx in 0..8 {
                    let (px, py) = (x + col as i64 * 7 + gx, y + row as i64 * 10 + gy as i64);
                    if bits & (1 << gx) != 0 && px >= 0 && py >= 0 && (px as u32) < img.width() && (py as u32) < img.height() {
                        img.put_pixel(px as u32, py as u32, Rgb(color));
                    }
                }
            }
        }
    }
}

fn rect(img: &mut RgbImage, x0: u32, x1: u32, color: [u8; 3]) {
    let h = img.height();
    for x in x0..=x1.min(img.width() - 1) {
        img.put_pixel(x, 0, Rgb(color));
        img.put_pixel(x, h - 1, Rgb(color));
    }
    for y in 0..h {
        img.put_pixel(x0, y, Rgb(color));
        img.put_pixel(x1.min(img.width() - 1), y, Rgb(color));
    }
}

/// Folha reduzida com ângulo e quadro escritos; número = quadro (ganha o nome do evento).
pub fn small(png: &Path, labels: &[Label], events: &[Value], cell: u32) -> Result<PathBuf, String> {
    let base = image::open(png).map_err(|e| format!("{}: {e}", png.display()))?.to_rgb8();
    let out = png.with_file_name(format!("{}_small.jpg", png.file_stem().unwrap_or_default().to_string_lossy()));
    let n = labels.len().max(1) as u32;
    // leitores de arquivo limitam por "linhas" (bytes \n); reduz até caber
    for (scale, quality) in [(1.0, 70), (1.0, 45), (0.75, 45), (0.6, 40), (0.5, 30), (0.35, 30)] {
        let size = (cell as f64 * scale) as u32;
        let mut img = image::imageops::resize(&base, size * n, size * ANGLES.len() as u32, FilterType::CatmullRom);
        for (i, label) in labels.iter().enumerate() {
            let x = i as u32 * size;
            let (s, hit) = match label {
                Label::Frame(f) => {
                    let hit: Vec<&str> = events
                        .iter()
                        .filter(|e| e["start"].as_i64().unwrap_or(0) <= *f && *f <= e["end"].as_i64().unwrap_or(0))
                        .filter_map(|e| e["id"].as_str())
                        .collect();
                    (std::iter::once(format!("f{f}")).chain(hit.iter().map(|h| h.to_string())).collect::<Vec<_>>().join(" "), !hit.is_empty())
                }
                Label::Text(t) => (t.clone(), false),
            };
            text(&mut img, x as i64 + 4, 3, &s, if hit { [255, 190, 60] } else { [255, 255, 255] });
            if hit {
                rect(&mut img, x, x + size - 1, [255, 190, 60]);
            }
        }
        for (row, name) in ANGLES.iter().enumerate() {
            text(&mut img, 4, (row as u32 * size + size) as i64 - 13, name, [140, 160, 255]);
        }
        let file = std::fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        image::codecs::jpeg::JpegEncoder::new_with_quality(std::io::BufWriter::new(file), quality)
            .encode_image(&img)
            .map_err(|e| e.to_string())?;
        if std::fs::read(&out).map_err(|e| e.to_string())?.iter().filter(|b| **b == b'\n').count() < 250 {
            break;
        }
    }
    Ok(out)
}
