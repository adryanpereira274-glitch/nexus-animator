//! Porte de app.py: compila a spec pelo Blender, resume o QA e gera as fotos pequenas e rotuladas.
//! Prefixos e mensagens seguem o app.py para a IA e as ferramentas lerem a mesma saída.
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::{json, Value};

use crate::py::{dumps, str_};
use crate::rig::rig_native;
use crate::small::{small, Label};
use crate::spec::{check_bones, expand_spec, load_limits, load_profile, past_limits, BODY};
use crate::{canon, read_json, rel_posix, root};

type Out<T> = Result<T, String>;

/// Argumentos de `mvp app`, iguais aos do app.py.
pub struct AppArgs {
    pub path: PathBuf,
    pub quadros: Option<String>,
    pub calibrar: bool,
    pub rapido: bool,
    pub anatomia: Option<String>,
    pub sem_blender: bool,
    /// spec pelo Blender (compile.py) em vez do motor nativo
    pub blender: bool,
}

const BLENDER_DEFAULT: &str = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe";

fn blender_exe() -> String {
    if let Some(path) = std::env::var_os("BLENDER_PATH").filter(|p| !p.is_empty()) {
        return path.to_string_lossy().into_owned();
    }
    if let Some(paths) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&paths) {
            for exe in ["blender.exe", "blender"] {
                let candidate = dir.join(exe);
                if candidate.is_file() {
                    return candidate.to_string_lossy().into_owned();
                }
            }
        }
    }
    BLENDER_DEFAULT.into()
}

fn blender_cmd(script: &str) -> Command {
    let mut cmd = Command::new(blender_exe());
    cmd.args(["-b", "--factory-startup", "--python-exit-code", "2", "-P"]).arg(root().join(script));
    cmd
}

/// Roda compile.py com os args e devolve as linhas do stdout; se falhar, só as linhas ERRO (ou as 15 últimas).
fn blender(args: &[&str]) -> Out<Vec<String>> {
    let done = blender_cmd("compile.py").arg("--").args(args).output().map_err(|e| format!("Blender não abriu: {e}"))?;
    let stdout = String::from_utf8_lossy(&done.stdout).into_owned();
    if !done.status.success() {
        let both = format!("{stdout}{}", String::from_utf8_lossy(&done.stderr));
        let output: Vec<&str> = both.lines().collect();
        let errors: Vec<&str> = output.iter().copied().filter(|l| l.starts_with("ERRO")).collect();
        let shown = if errors.is_empty() { &output[output.len().saturating_sub(15)..] } else { &errors[..] };
        return Err(shown.join("\n"));
    }
    Ok(stdout.lines().map(String::from).collect())
}

/// Roda um script do Blender com a saída ao vivo; devolve o código de saída.
pub fn blender_script(script: &str, extra: &[String]) -> i32 {
    let mut cmd = blender_cmd(script);
    if !extra.is_empty() {
        cmd.arg("--").args(extra);
    }
    match cmd.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            eprintln!("Blender não abriu: {e}");
            1
        }
    }
}

pub fn run(args: AppArgs) -> i32 {
    match run_inner(args) {
        Ok(()) => 0,
        Err(msg) => {
            eprintln!("{msg}");
            1
        }
    }
}

fn resolve(path: &Path) -> PathBuf {
    canon(path).unwrap_or_else(|| std::env::current_dir().unwrap_or_default().join(path))
}

/// Python: `bool(x)` para um campo opcional do JSON.
pub fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) != 0.0,
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(m)) => !m.is_empty(),
    }
}

fn fnum(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

/// `path.with_name(path.name + suffix)`.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(suffix);
    path.with_file_name(name)
}

/// Quadro número vira Frame (ganha o nome do evento); texto vira Text.
fn labels_of(v: &Value) -> Vec<Label> {
    v.as_array()
        .into_iter()
        .flatten()
        .map(|x| match x.as_i64() {
            Some(frame) => Label::Frame(frame),
            None => Label::Text(str_(x)),
        })
        .collect()
}

fn events_of(spec: &Value) -> Vec<Value> {
    spec["events"].as_array().cloned().unwrap_or_default()
}

/// Nome do corpo para o nome do osso (BODY invertido), como PARTS do app.py.
fn parts() -> HashMap<&'static str, &'static str> {
    BODY.iter().map(|(word, bone)| (*bone, *word)).collect()
}

fn print_issues(report: &Value) {
    let issues = report["issues"].as_array().cloned().unwrap_or_default();
    println!("AVISOS {}", issues.len());
    if truthy(report.get("cloth_sim")) {
        println!("ROUPA light x solid simulada só na tela (fotos, GLB, QA); no FBX o tecido vai em repouso");
    }
    for issue in &issues {
        let origin = match issue.get("origem") {
            Some(origem) => {
                let causa = issue.get("causa").map(|c| format!(": {}", str_(c))).unwrap_or_default();
                format!(" ({}{causa})", str_(origem))
            }
            None => String::new(),
        };
        let fix = issue.get("fix").map(|f| format!(" -> {}", str_(f))).unwrap_or_default();
        println!("- [{}] {}{origin}{fix}", str_(&issue["severity"]), str_(&issue["message"]));
    }
}

fn summary(out: &Path) -> Out<()> {
    let report = read_json(&out.join("report.json"))?;
    let fps = fnum(&report["fps"]);
    let timeline = &report["timeline"];
    println!(
        "OK {}: {} quadros @{} fps ({:.2} s)",
        rel_posix(out),
        str_(&report["frames"]),
        str_(&report["fps"]),
        (fnum(&report["frames"]) - 1.0) / fps
    );
    print_issues(&report);
    let keys: Vec<String> = timeline["keys"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|k| {
            let ids: String = k["ids"].as_array().into_iter().flatten().map(|i| format!(":{}", str_(i))).collect();
            format!("f{}{ids}", str_(&k["frame"]))
        })
        .collect();
    println!("KEYS {}", keys.join(" "));
    let events = timeline["events"].as_array().cloned().unwrap_or_default();
    for e in &events {
        let (start, end) = (fnum(&e["start"]), fnum(&e["end"]));
        let efeito = e.get("efeito").map(str_).unwrap_or_default();
        let line = format!(
            "EVENTO {}: f{}-f{} ({:.3} s, {:.0} ms) {efeito}",
            str_(&e["id"]),
            str_(&e["start"]),
            str_(&e["end"]),
            (start - 1.0) / fps,
            (end - start + 1.0) * 1000.0 / fps
        );
        println!("{}", line.trim_end());
    }
    for (label, name, key) in [("FOTOS", "preview", "preview_frames"), ("RAPIDOS", "timeline", "timeline_frames")] {
        if truthy(Some(&report[key])) {
            let shown = small(&out.join(format!("{name}.png")), &labels_of(&report[key]), &events, 150)?;
            println!("{label} {}", rel_posix(&shown));
        }
    }
    if truthy(report.get("timeline_omitted")) {
        println!("FORA DA FOLHA {}: use --quadros a:b", str_(&report["timeline_omitted"]));
    }
    if truthy(report.get("detail")) {
        let labels: Vec<Label> = report["detail_spots"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|s| Label::Text(format!("{}\n{}x f{}", str_(&s["bone"]), str_(&s["value"]), str_(&s["frame"]))))
            .collect();
        let close = small(&out.join("detail.png"), &labels, &[], 300)?;
        println!("CLOSE {} (uma coluna por aviso; amarelo >2x, vermelho >=4x)", rel_posix(&close));
    }
    Ok(())
}

/// Um aviso antes de compilar: o pior ângulo por (osso, direção), com os grupos que esticam.
struct Worst {
    angle: i64,
    ok: Value,
    frame: i64,
    groups: BTreeSet<String>,
}

fn limit_lines(rotations: &[(i64, String, Vec<f64>)], limits: &Value) -> Vec<String> {
    let parts = parts();
    let mut worst: Vec<((String, String), Worst)> = vec![];
    for (frame, bone, rot) in rotations {
        for (word, angle, group, ok) in past_limits(limits, bone, rot) {
            let idx = match worst.iter().position(|(k, _)| k.0 == *bone && k.1 == word) {
                Some(i) => i,
                None => {
                    worst.push((
                        (bone.clone(), word.clone()),
                        Worst { angle, ok: ok.clone(), frame: *frame, groups: BTreeSet::new() },
                    ));
                    worst.len() - 1
                }
            };
            let entry = &mut worst[idx].1;
            entry.groups.insert(group);
            // python min(a, b): fica a, troca só se b for menor
            if ok.as_f64() < entry.ok.as_f64() {
                entry.ok = ok;
            }
            if angle > entry.angle {
                entry.angle = angle;
                entry.frame = *frame;
            }
        }
    }
    worst
        .iter()
        .map(|((bone, word), e)| {
            format!(
                "LIMITE {} {word} {}° > {}° (f{}; estica {})",
                parts.get(bone.as_str()).copied().unwrap_or(bone),
                e.angle,
                str_(&e.ok),
                e.frame,
                e.groups.iter().cloned().collect::<Vec<_>>().join(", ")
            )
        })
        .collect()
}

fn limit_table(limits: &Value) {
    let parts = parts();
    for (bone, words) in limits.as_object().into_iter().flatten() {
        let mut found = vec![];
        for (word, data) in words.as_object().into_iter().flatten() {
            let groups = match data["groups"].as_object() {
                Some(g) if !g.is_empty() => g,
                _ => continue,
            };
            let mut least: Option<&Value> = None;
            for group in groups.values() {
                let ok = &group["ok"];
                if least.map_or(true, |m| ok.as_f64() < m.as_f64()) {
                    least = Some(ok);
                }
            }
            found.push(format!("{word} {}°", str_(least.unwrap_or(&Value::Null))));
        }
        let text = if found.is_empty() { "sem esticar".to_string() } else { found.join(" · ") };
        println!("{}: {text}", parts.get(bone.as_str()).copied().unwrap_or(bone));
    }
}

fn anatomia(path: &Path, region: &str) -> Out<()> {
    let ps = path.to_string_lossy().into_owned();
    blender(&[ps.as_str(), "anatomia"])?;
    let data = read_json(&with_suffix(path, ".anatomia.json"))?;
    let regions = data["regioes"].as_object().ok_or("'regioes'")?;
    if !region.is_empty() {
        let r = regions.get(region).ok_or_else(|| {
            format!("ERRO: região desconhecida; há {}", regions.keys().cloned().collect::<Vec<_>>().join(", "))
        })?;
        println!("{}", dumps(r, false));
        return Ok(());
    }
    let empty = json!({});
    let info = if truthy(Some(&data["estimativa"])) { &data["estimativa"] } else { &empty };
    let num = |k: &str| info.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let show = |k: &str| str_(info.get(k).unwrap_or(&Value::Null));
    println!(
        "quadril z {:.3} (estimado {:.3}, virilha {}, confiança {}, pistas {})",
        num("articulacao"),
        num("estimado"),
        show("virilha"),
        show("confianca"),
        show("pistas")
    );
    println!("pelve {}", dumps(&data["pelve"], true));
    for (key, r) in regions {
        println!("  {key}: {} pivô {}", str_(&r["osso"]), str_(&r["pivo"]));
    }
    if truthy(Some(&data["avisos"])) {
        for line in data["avisos"].as_array().into_iter().flatten() {
            println!("AVISO {}", str_(line));
        }
    } else {
        println!("OK hierarquia e articulações OK");
    }
    Ok(())
}

fn calibrar(path: &Path) -> Out<()> {
    let ps = path.to_string_lossy().into_owned();
    let lines = blender(&[ps.as_str(), "calibrar"])?;
    let ok: Vec<&str> = lines.iter().map(String::as_str).filter(|l| l.starts_with("OK")).collect();
    println!("{}", ok.join("\n"));
    println!("Livre até (uma junta por vez):");
    let limits = read_json(&with_suffix(path, ".limites.json"))?;
    limit_table(&limits["limits"]);
    Ok(())
}

/// Modelo (ou .rig.json/.split.json): roda o Blender e mostra as fotos da folha.
fn inspect(path: &Path, name: &str, sem_blender: bool) -> Out<()> {
    let ps = path.to_string_lossy().into_owned();
    if name.ends_with(".rig.json") {
        let rig_spec = read_json(path)?;
        if sem_blender || truthy(rig_spec.get("sem_blender")) {
            let res = rig_native(path, None).map_err(|e| format!("ERRO no rig nativo: {e}"))?;
            println!("OK {}: {} ossos; {} vértices (sem Blender)", rel_posix(&res.output), res.bones, res.vertices);
            println!("PERFIL {}", rel_posix(&res.profile));
            return Ok(());
        }
    }
    let keep = ["OK", "AVISO", "FOTOS", "BONE", "SEM", "BOUNDS"];
    let lines = blender(&[ps.as_str()])?;
    let shown: Vec<&str> = lines.iter().map(String::as_str).filter(|l| keep.iter().any(|k| l.starts_with(k))).collect();
    println!("{}", shown.join("\n"));
    let sheets: Vec<PathBuf> = if name.ends_with(".split.json") {
        let target = str_(&read_json(path)?["name"]);
        ["", "_corpo"]
            .iter()
            .map(|part| root().join("out").join("_split").join(format!("{target}{part}.png")))
            .collect()
    } else if name.ends_with(".rig.json") {
        vec![]
    } else {
        let stem = path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        vec![root().join("out").join("_inspect").join(format!("{stem}.png"))]
    };
    for png in sheets {
        let label = png.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let shown = small(&png, &[Label::Text(label)], &[], 300)?;
        println!("PEQUENA {}", rel_posix(&shown));
    }
    Ok(())
}

/// Quadros pedidos com --quadros: início e fim dentro da spec, no máximo 12.
fn parse_range(q: &str, frames: i64) -> Out<(i64, i64)> {
    let (a, b) = q.split_once(':').ok_or("not enough values to unpack (expected 2, got 1)")?;
    let a: i64 = a.trim().parse().map_err(|_| format!("invalid literal for int() with base 10: '{a}'"))?;
    let b: i64 = b.trim().parse().map_err(|_| format!("invalid literal for int() with base 10: '{b}'"))?;
    if !(1 <= a && a <= b && b <= frames && b - a < 12) {
        return Err(format!("--quadros é início:fim dentro de 1..{frames}, máx. 12 quadros"));
    }
    Ok((a, b))
}

struct Prep {
    spec: Value,
    range: Option<(i64, i64)>,
    rotations: Vec<(i64, String, Vec<f64>)>,
    limits: Option<Value>,
    stale: bool,
    bones_nonempty: bool,
    /// modelo .glb carregado (motor nativo)
    model: Option<crate::model::Model>,
}

/// Tudo que o app.py faz dentro do `try` da spec. Erros saem com "ERRO na spec: ...".
fn prepare(path: &Path, quadros: Option<&str>, native: bool) -> Out<Prep> {
    let root = root();
    let spec = expand_spec(&read_json(path)?)?;
    let frames = spec["frames"].as_i64().ok_or("'frames'")?;
    let range = match quadros {
        Some(q) => Some(parse_range(q, frames)?),
        None => None,
    };
    let model = spec["model"].as_str().ok_or("'model'")?.to_string();
    let loaded = if native { Some(crate::model::Model::load(&crate::model::glb_for(&root, &model)?)?) } else { None };
    let bones = load_profile(&root, &model).or_else(|| loaded.as_ref().map(|m| m.profile()));
    let bones_nonempty = bones.as_ref().is_some_and(|b| !b.is_empty());
    // erro de osso sai na hora, sem abrir o Blender
    let rotations = match &bones {
        Some(b) if !b.is_empty() => check_bones(&spec, b)?,
        _ => vec![],
    };
    let (limits, stale) = load_limits(&root, &model);
    Ok(Prep { spec, range, rotations, limits, stale, bones_nonempty, model: loaded })
}

fn spec_flow(path: &Path, args: &AppArgs) -> Out<()> {
    let ps = path.to_string_lossy().into_owned();
    let prep = prepare(path, args.quadros.as_deref(), !args.blender).map_err(|e| format!("ERRO na spec: {e}"))?;
    if let Some(model) = &prep.model {
        return native_flow(path, &prep, model, args);
    }
    if prep.spec.get("VisionConfidence").is_some() {
        return Err("VisionConfidence requer o motor nativo; remova --blender".into());
    }
    if prep.spec.get("body_physics").is_some() {
        return Err("Body Physics requer o motor nativo; remova --blender".into());
    }
    if let Some((a, b)) = prep.range {
        let range = format!("{a}:{b}");
        let png = blender(&[ps.as_str(), range.as_str()])?
            .iter()
            .find_map(|l| l.strip_prefix("ZOOM ").map(String::from))
            .ok_or("nenhuma linha ZOOM do Blender")?;
        let labels: Vec<Label> = (a..=b).map(Label::Frame).collect();
        let out = small(Path::new(&png), &labels, &events_of(&prep.spec), 150)?;
        println!("ZOOM {}", rel_posix(&out));
        return Ok(());
    }
    if prep.stale {
        println!("AVISO limites desatualizados: rode app.py no modelo com --calibrar");
    } else if prep.bones_nonempty && prep.limits.is_none() {
        println!("AVISO sem limites: rode python app.py {} --calibrar", str_(&prep.spec["model"]));
    }
    let empty = json!({});
    for line in limit_lines(&prep.rotations, prep.limits.as_ref().unwrap_or(&empty)) {
        println!("{line}");
    }
    if args.rapido {
        let qa = blender(&[ps.as_str(), "rapido"])?
            .iter()
            .find_map(|l| l.strip_prefix("QA ").map(String::from))
            .ok_or("nenhuma linha QA do Blender")?;
        let report: Value = serde_json::from_str(&qa).map_err(|e| e.to_string())?;
        print_issues(&report);
        println!("RAPIDO nada salvo; antes de entregar, rode sem --rapido e olhe as fotos");
        return Ok(());
    }
    let done = blender(&[ps.as_str()])?;
    let out = done.iter().find_map(|l| l.strip_prefix("OK ")).ok_or("nenhuma linha OK do Blender")?;
    summary(Path::new(out))
}

fn warn_limits(prep: &Prep) {
    if prep.stale {
        println!("AVISO limites desatualizados: rode mvp app no modelo com --calibrar");
    } else if prep.bones_nonempty && prep.limits.is_none() {
        println!("AVISO sem limites: rode mvp app {} --calibrar (Blender, uma vez por modelo)", str_(&prep.spec["model"]));
    }
    let empty = json!({});
    for line in limit_lines(&prep.rotations, prep.limits.as_ref().unwrap_or(&empty)) {
        println!("{line}");
    }
}

/// Mesmo fluxo e mesma saída, mas tudo em Rust (milissegundos, sem abrir o Blender).
fn native_flow(path: &Path, prep: &Prep, model: &crate::model::Model, args: &AppArgs) -> Out<()> {
    let err = |e: String| format!("ERRO na spec: {e}");
    if let Some((a, b)) = prep.range {
        let png = crate::native::zoom(&prep.spec, model, a, b).map_err(err)?;
        let labels: Vec<Label> = (a..=b).map(Label::Frame).collect();
        let out = small(&png, &labels, &events_of(&prep.spec), 150)?;
        println!("ZOOM {}", rel_posix(&out));
        return Ok(());
    }
    warn_limits(prep);
    if args.rapido {
        let (_, _, report) = crate::native::evaluate(&prep.spec, model, prep.limits.as_ref()).map_err(err)?;
        print_issues(&report);
        println!("RAPIDO nada salvo; antes de entregar, rode sem --rapido e olhe as fotos");
        return Ok(());
    }
    let out = crate::native::build(path, &prep.spec, model, prep.limits.as_ref()).map_err(err)?;
    summary(&out)
}

fn run_inner(args: AppArgs) -> Out<()> {
    let path = resolve(&args.path);
    let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
    if let Some(region) = &args.anatomia {
        if name.ends_with(".json") {
            return Err("ERRO: --anatomia recebe o modelo (.blend/.fbx), não a spec".into());
        }
        return anatomia(&path, region);
    }
    if args.calibrar {
        if name.ends_with(".json") {
            return Err("ERRO: --calibrar recebe o modelo (.blend/.fbx), não a spec".into());
        }
        return calibrar(&path);
    }
    if !name.ends_with(".json") || name.ends_with(".rig.json") || name.ends_with(".split.json") {
        return inspect(&path, &name, args.sem_blender);
    }
    spec_flow(&path, &args)
}
