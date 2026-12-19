# Nexus Animator

Ferramenta local para criar, revisar e visualizar animações 3D descritas em JSON.
O motor Rust suporta rig, animação, física secundária, validação e exportação GLB.
O pipeline opcional com Blender usa Python e inclui exportação FBX.

## Rodar

1. Instale Rust e Cargo. Para o pipeline Blender, instale também Blender e
   informe o executável pela variável BLENDER_PATH se ele não estiver no PATH.
2. Na raiz do repositório:

       cargo run --locked --manifest-path engine-rs/Cargo.toml -- serve

3. Abra http://127.0.0.1:8765. O visualizador baixa Three.js do CDN. Ele começa
   vazio até haver animações exportadas em out/.

Para compilar o executável no Windows, rode:

    cargo build --release --locked --manifest-path engine-rs/Cargo.toml

Em seguida, execute Abrir Nexus Animator.ps1 para abrir o visualizador.
O nome interno do executável continua sendo mvp por compatibilidade.

## Integração com o Sculta

O Nexus Animator importa malhas **GLB** ou **OBJ** exportadas pelo Sculta e
prepara o rig nativo **sem Blender**. A integração é pela linha de comando;
não é um botão do viewer.

Na raiz do repositório, coloque a malha exportada em `models/` e uma receita
de rig-base compatível com ela em `specs/base.rig.json`. A receita precisa
definir os ossos (`bones`) ou usar um template com pontos anatômicos
(`template` e `points`).

```sh
cargo run --locked --manifest-path engine-rs/Cargo.toml -- import-sculta models/personagem.glb --rig-base specs/base.rig.json --saida specs/personagem-sculta.rig.json
cargo run --locked --manifest-path engine-rs/Cargo.toml -- app specs/personagem-sculta.rig.json --sem-blender
```

O primeiro comando valida a malha e gera uma receita de rig. O segundo gera
o GLB rigado e seu perfil de ossos. Para **OBJ**, troque a extensão da entrada
e acrescente `--metros-por-unidade` ao primeiro comando (por exemplo, `0.01`
se cada unidade do OBJ corresponde a 1 cm).

Os testes do repositório cobrem importação de OBJ e GLB, geração do rig e
exportação de uma animação, com malhas sintéticas.

## Uso e testes

    cargo run --locked --manifest-path engine-rs/Cargo.toml -- --help
    cargo run --locked --manifest-path engine-rs/Cargo.toml -- spec check specs/exemplo.json
    cargo run --locked --manifest-path engine-rs/Cargo.toml -- app specs/exemplo.json
    cargo test --locked --manifest-path engine-rs/Cargo.toml

Os dois comandos que usam exemplo.json pressupõem uma spec criada por você.
Guarde modelos próprios em models/ e suas specs em specs/. Os resultados
são gravados em out/. O teste de integração usa geometria sintética.

Este repositório contém a ferramenta, sem os personagens, modelos, animações,
texturas ou outros arquivos privados do jogo Nexus Zero. O servidor é para
uso local: mantenha-o em 127.0.0.1, não o exponha diretamente à internet.
