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
