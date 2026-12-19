//! CLI `mvp`: compila specs, valida e revisa specs, sobe a tela e chama os scripts do Blender.
use std::io::Write;
use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};

use mvp::app::{self, AppArgs};
use mvp::py::str_;
use mvp::spec::{check_bones, expand_spec, load_profile, revise_spec};
use mvp::{read_json, root};

#[derive(Parser)]
#[command(name = "mvp", about = "Nexus Animator | motor de animação 3D")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Compila uma spec, inspeciona um modelo ou cria o rig
    App {
        path: PathBuf,
        #[arg(long, value_name = "A:B")]
        quadros: Option<String>,
        #[arg(long)]
        calibrar: bool,
        #[arg(long)]
        rapido: bool,
        #[arg(long, value_name = "REGIAO", num_args = 0..=1, default_missing_value = "")]
        anatomia: Option<String>,
        #[arg(long)]
        sem_blender: bool,
        /// compila a spec pelo Blender (compile.py: FBX para a Unity, render do Blender) em vez do motor nativo
        #[arg(long)]
        blender: bool,
    },
    /// Converte um .blend/.fbx em .glb (uma vez por modelo) para o motor nativo
    ExportGlb { model: PathBuf },
    /// Importa OBJ/GLB do Sculta, converte OBJ para metros e prepara uma spec de rig
    ImportSculta {
        /// Malha de entrada (.obj ou .glb)
        arquivo: PathBuf,
        /// Receita de rig-base (.rig.json)
        #[arg(long = "rig-base", value_name = "BASE.RIG.JSON")]
        rig_base: PathBuf,
        /// Caminho da spec de rig gerada (.rig.json)
        #[arg(long, value_name = "X.RIG.JSON")]
        saida: PathBuf,
        /// Fator positivo e finito para converter unidades do OBJ em metros (obrigatório para OBJ)
        #[arg(long, value_name = "FATOR")]
        metros_por_unidade: Option<f64>,
        /// Peça a tratar como light (pode ser repetida)
        #[arg(long = "light", value_name = "PECA", action = clap::ArgAction::Append)]
        light: Vec<String>,
    },
    /// Sobe a tela em http://127.0.0.1:8765
    Serve {
        #[arg(long, default_value = "127.0.0.1:8765")]
        addr: String,
    },
    /// Valida ou revisa uma spec
    Spec {
        #[command(subcommand)]
        cmd: SpecCmd,
    },
    /// Roda compile.py no Blender (args depois de --)
    Compile {
        #[arg(last = true)]
        args: Vec<String>,
    },

}

#[derive(Subcommand)]
enum SpecCmd {
    /// Confere a spec (e os ossos, se o modelo tem perfil)
    Check { spec: PathBuf },
    /// Grava uma cópia revisada da spec (nunca sobrescreve)
    Revise { spec: PathBuf, patch: PathBuf, output: PathBuf },
}

fn spec_check(spec: &Path) -> Result<String, String> {
    let expanded = expand_spec(&read_json(spec)?)?;
    let profile = expanded["model"].as_str().and_then(|m| load_profile(&root(), m));
    if let Some(bones) = &profile {
        check_bones(&expanded, bones)?;
    }
    let suffix = if profile.is_some() { "" } else { " (ossos não conferidos: rode app.py no modelo)" };
    let keys = expanded["keys"].as_array().map_or(0, Vec::len);
    Ok(format!("Spec OK: {keys} keys, {} frames{suffix}", str_(&expanded["frames"])))
}

fn spec_revise(spec: &Path, patch: &Path, output: &Path) -> Result<String, String> {
    let revised = revise_spec(&read_json(spec)?, &read_json(patch)?)?;
    let text = serde_json::to_string_pretty(&revised).map_err(|e| e.to_string())? + "\n";
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)
        .map_err(|e| format!("{}: {e}", output.display()))?;
    file.write_all(text.as_bytes()).map_err(|e| format!("{}: {e}", output.display()))?;
    Ok(format!("Revisão salva em {}", output.display()))
}

fn run_spec(cmd: SpecCmd) -> i32 {
    let result = match cmd {
        SpecCmd::Check { spec } => spec_check(&spec),
        SpecCmd::Revise { spec, patch, output } => spec_revise(&spec, &patch, &output),
    };
    match result {
        Ok(msg) => {
            println!("{msg}");
            0
        }
        Err(msg) => {
            eprintln!("Erro: {msg}");
            2
        }
    }
}

fn run_serve(addr: &str) -> i32 {
    let runtime = tokio::runtime::Runtime::new().expect("tokio runtime");
    match runtime.block_on(mvp::server::serve(addr)) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("Erro: {e}");
            1
        }
    }
}

fn run_import_sculta(arquivo: &Path, rig_base: &Path, saida: &Path, metros_por_unidade: Option<f64>, light: &[String]) -> i32 {
    match mvp::sculta_import::prepare(arquivo, rig_base, saida, metros_por_unidade, light) {
        Ok(warnings) => {
            for warning in warnings { eprintln!("Aviso: {warning}"); }
            println!("Rig preparado em {}", saida.display());
            0
        }
        Err(error) => { eprintln!("Erro ao importar Sculta: {error}"); 1 }
    }
}

fn main() {
    let code = match Cli::parse().cmd {
        Cmd::App { path, quadros, calibrar, rapido, anatomia, sem_blender, blender } => app::run(AppArgs {
            path,
            quadros,
            calibrar,
            rapido,
            anatomia,
            sem_blender,
            blender,
        }),
        Cmd::ExportGlb { model } => {
            app::blender_script("engine-rs/blender/export_glb.py", &[model.to_string_lossy().replace('\\', "/")])
        }
        Cmd::ImportSculta { arquivo, rig_base, saida, metros_por_unidade, light } => run_import_sculta(&arquivo, &rig_base, &saida, metros_por_unidade, &light),
        Cmd::Serve { addr } => run_serve(&addr),
        Cmd::Spec { cmd } => run_spec(cmd),
        Cmd::Compile { args } => app::blender_script("compile.py", &args),
    };
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn importa_sculta_parseia_argumentos_e_light_repetido() {
        let cli = Cli::try_parse_from(["mvp", "import-sculta", "x.obj", "--rig-base", "base.rig.json", "--saida", "x.rig.json", "--metros-por-unidade", "0.01", "--light", "saia", "--light", "capa"]).unwrap();
        match cli.cmd {
            Cmd::ImportSculta { arquivo, rig_base, saida, metros_por_unidade, light } => {
                assert_eq!(arquivo, PathBuf::from("x.obj"));
                assert_eq!(rig_base, PathBuf::from("base.rig.json"));
                assert_eq!(saida, PathBuf::from("x.rig.json"));
                assert_eq!(metros_por_unidade, Some(0.01));
                assert_eq!(light, ["saia", "capa"]);
            }
            _ => panic!("subcomando incorreto"),
        }
    }

    #[test]
    fn import_sculta_rejeita_opcoes_obrigatorias_ausentes() {
        assert!(Cli::try_parse_from(["mvp", "import-sculta", "x.obj"]).is_err());
    }
}
