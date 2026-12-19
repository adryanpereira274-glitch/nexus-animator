"""Um comando para a IA: compila, resume o QA e gera fotos pequenas e rotuladas.

python app.py specs/x.json                  compila uma versão
python app.py specs/x.json --rapido         só o QA, para ajustar (sem versão, fotos, FBX nem GLB)
python app.py specs/x.json --quadros 20:28  quadro a quadro de um trecho (sem criar versão)
python app.py models/x.blend                inspeciona o modelo (e salva o perfil de ossos)
python app.py models/x.blend --calibrar     mede até onde cada junta gira sem esticar (uma vez por modelo)
python app.py specs/x.rig.json | x.split.json
python app.py specs/x.rig.json --sem-blender cria o rig (.glb + perfil) em Python puro, sem Blender
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from animation_spec import BODY, check_bones, expand_spec, load_limits, load_profile, past_limits
from native_rig import rig_native

ROOT = Path(__file__).resolve().parent
BLENDER = os.environ.get('BLENDER_PATH') or shutil.which('blender') or r'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe'
ANGLES = ('frente', 'direita', 'costas', 'esquerda')


def small(png, labels, events=(), cell=150):
    """Folha reduzida com ângulo e quadro escritos; pequena o bastante para a IA abrir."""
    png = Path(png)
    """labels: um por coluna; número = quadro (ganha o nome do evento)."""
    base = Image.open(png).convert('RGB')
    out = png.with_name(png.stem + '_small.jpg')
    # leitores de arquivo limitam por "linhas" (bytes \n); reduz até caber
    for scale, quality in ((1, 70), (1, 45), (0.75, 45), (0.6, 40), (0.5, 30), (0.35, 30)):
        size = int(cell * scale)
        img = base.resize((size * len(labels), size * len(ANGLES)))
        draw = ImageDraw.Draw(img)  # texto depois de reduzir, para continuar legível
        for i, label in enumerate(labels):
            hit = [e['id'] for e in events if isinstance(label, int) and e['start'] <= label <= e['end']]
            text = ' '.join([f'f{label}', *hit]) if isinstance(label, int) else label
            draw.text((i * size + 4, 3), text, fill=(255, 190, 60) if hit else (255, 255, 255))
            if hit:
                draw.rectangle((i * size, 0, i * size + size - 1, img.height - 1), outline=(255, 190, 60))
        for row, name in enumerate(ANGLES):
            draw.text((4, row * size + size - 13), name, fill=(140, 160, 255))
        img.save(out, quality=quality)
        if out.read_bytes().count(b'\n') < 250:
            break
    return out


PARTS = {bone: word for word, bone in BODY.items()}


def limit_lines(rotations, limits):
    """Aviso antes de compilar: rot/do que passam do limite calibrado."""
    worst = {}
    for frame, bone, rot in rotations:
        for word, angle, group, ok in past_limits(limits, bone, rot):
            entry = worst.setdefault((bone, word), {'angle': angle, 'ok': ok, 'frame': frame, 'groups': set()})
            entry['groups'].add(group)
            entry['ok'] = min(entry['ok'], ok)
            if angle > entry['angle']:
                entry.update(angle=angle, frame=frame)
    return [f"LIMITE {PARTS.get(bone, bone)} {word} {e['angle']}° > {e['ok']}° (f{e['frame']}; estica {', '.join(sorted(e['groups']))})"
            for (bone, word), e in worst.items()]


def limit_table(limits):
    for bone, words in limits.items():
        found = [f"{word} {min(g['ok'] for g in data['groups'].values())}°" for word, data in words.items() if data['groups']]
        print(f"{PARTS.get(bone, bone)}: " + (' · '.join(found) or 'sem esticar'))


def blender(*args):
    done = subprocess.run([BLENDER, '-b', '--factory-startup', '--python-exit-code', '2', '-P', str(ROOT / 'compile.py'),
                           '--', *args], capture_output=True, encoding='utf-8', errors='replace')
    if done.returncode:
        output = (done.stdout + done.stderr).splitlines()
        sys.exit('\n'.join([line for line in output if line.startswith('ERRO')] or output[-15:]))
    return done.stdout.splitlines()


def print_issues(report):
    print(f"AVISOS {len(report['issues'])}")
    if report.get('cloth_sim'):
        print('ROUPA light x solid simulada só na tela (fotos, GLB, QA); no FBX o tecido vai em repouso')
    for issue in report['issues']:
        origin = f" ({issue['origem']}{': ' + issue['causa'] if 'causa' in issue else ''})" if 'origem' in issue else ''
        print(f"- [{issue['severity']}] {issue['message']}{origin}" + (f" -> {issue['fix']}" if 'fix' in issue else ''))


def summary(out):
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    fps, frames, timeline = report['fps'], report['frames'], report['timeline']
    print(f"OK {out.relative_to(ROOT).as_posix()}: {frames} quadros @{fps} fps ({(frames - 1) / fps:.2f} s)")
    print_issues(report)
    print('KEYS ' + ' '.join(f"f{k['frame']}" + ''.join(f':{i}' for i in k['ids']) for k in timeline['keys']))
    for e in timeline['events']:
        print(f"EVENTO {e['id']}: f{e['start']}-f{e['end']} ({(e['start'] - 1) / fps:.3f} s, "
              f"{(e['end'] - e['start'] + 1) * 1000 / fps:.0f} ms) {e.get('efeito', '')}".rstrip())
    for label, name, shown in (('FOTOS', 'preview', report['preview_frames']),
                               ('RAPIDOS', 'timeline', report['timeline_frames'])):
        if shown:
            print(f"{label} {small(out / (name + '.png'), shown, timeline['events']).relative_to(ROOT).as_posix()}")
    if report['timeline_omitted']:
        print(f"FORA DA FOLHA {report['timeline_omitted']}: use --quadros a:b")
    if report['detail']:
        labels = [f"{s['bone']}\n{s['value']}x f{s['frame']}" for s in report['detail_spots']]
        close = small(out / 'detail.png', labels, cell=300)
        print(f"CLOSE {close.relative_to(ROOT).as_posix()} (uma coluna por aviso; amarelo >2x, vermelho >=4x)")


def main():
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('path', type=Path)
    parser.add_argument('--quadros', metavar='A:B')
    parser.add_argument('--calibrar', action='store_true')
    parser.add_argument('--rapido', action='store_true')
    parser.add_argument('--anatomia', nargs='?', const='', metavar='REGIAO',
                        help='pelve, quadril_e, coxa_d, ... (vazio: resumo)')
    parser.add_argument('--sem-blender', action='store_true',
                        help='cria o rig (.rig.json) direto em Python puro (.glb), sem chamar o Blender')
    args = parser.parse_args()
    path = args.path.resolve()
    name = path.name.lower()
    if args.anatomia is not None:
        if name.endswith('.json'):
            sys.exit('ERRO: --anatomia recebe o modelo (.blend/.fbx), não a spec')
        blender(str(path), 'anatomia')
        data = json.loads(path.with_name(path.name + '.anatomia.json').read_text(encoding='utf-8'))
        regions = data['regioes']
        if args.anatomia:
            if args.anatomia not in regions:
                sys.exit(f"ERRO: região desconhecida; há {', '.join(regions)}")
            print(json.dumps(regions[args.anatomia], ensure_ascii=False))
            return
        info = data['estimativa'] or {}
        print(f"quadril z {info.get('articulacao', 0):.3f} (estimado {info.get('estimado', 0):.3f}, virilha "
              f"{info.get('virilha')}, confiança {info.get('confianca')}, pistas {info.get('pistas')})")
        print('pelve', json.dumps(data['pelve']))
        for key, r in regions.items():
            print(f"  {key}: {r['osso']} pivô {r['pivo']}")
        for line in data['avisos'] or ['hierarquia e articulações OK']:
            print(('AVISO ' if data['avisos'] else 'OK ') + line)
        return
    if args.calibrar:
        if name.endswith('.json'):
            sys.exit('ERRO: --calibrar recebe o modelo (.blend/.fbx), não a spec')
        print('\n'.join(line for line in blender(str(path), 'calibrar') if line.startswith('OK')))
        print('Livre até (uma junta por vez):')
        limit_table(json.loads(path.with_name(path.name + '.limites.json').read_text(encoding='utf-8'))['limits'])
        return
    if name.endswith(('.rig.json', '.split.json')) or not name.endswith('.json'):
        if name.endswith('.rig.json'):
            rig_spec = json.loads(path.read_text(encoding='utf-8-sig'))
            if args.sem_blender or rig_spec.get('sem_blender'):
                try:
                    res = rig_native(path)
                except (ValueError, KeyError, FileNotFoundError, FileExistsError, OSError) as exc:
                    sys.exit(f'ERRO no rig nativo: {exc}')
                rel_out = res['output'].relative_to(ROOT).as_posix()
                rel_prof = res['profile'].relative_to(ROOT).as_posix()
                print(f"OK {rel_out}: {res['bones']} ossos; {res['vertices']} vértices (sem Blender)")
                print(f"PERFIL {rel_prof}")
                return
        lines = blender(str(path))
        print('\n'.join(line for line in lines if line.startswith(('OK', 'AVISO', 'FOTOS', 'BONE', 'SEM', 'BOUNDS'))))
        if name.endswith('.split.json'):
            target = json.loads(path.read_text(encoding='utf-8-sig'))['name']
            sheets = [ROOT / 'out' / '_split' / f'{target}{part}.png' for part in ('', '_corpo')]
        elif name.endswith('.rig.json'):
            sheets = []
        else:
            sheets = [ROOT / 'out' / '_inspect' / f'{path.stem}.png']
        for png in sheets:
            print(f"PEQUENA {small(png, [png.stem], cell=300).relative_to(ROOT).as_posix()}")
        return
    try:
        spec = expand_spec(json.loads(path.read_text(encoding='utf-8-sig')))
        if args.quadros:
            a, b = (int(v) for v in args.quadros.split(':'))
            if not (1 <= a <= b <= spec['frames'] and b - a < 12):
                raise ValueError(f"--quadros é início:fim dentro de 1..{spec['frames']}, máx. 12 quadros")
        bones = load_profile(spec['model'])
        # erro de osso sai na hora, sem abrir o Blender
        rotations = check_bones(spec, bones) if bones else []
        limits, stale = load_limits(spec['model'])
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        sys.exit(f'ERRO na spec: {exc}')
    if args.quadros:
        png = next(line[5:] for line in blender(str(path), f'{a}:{b}') if line.startswith('ZOOM '))
        out = small(png, list(range(a, b + 1)), spec.get('events', []))
        print(f"ZOOM {out.relative_to(ROOT).as_posix()}")
        return
    if stale:
        print('AVISO limites desatualizados: rode app.py no modelo com --calibrar')
    elif bones and limits is None:
        print(f"AVISO sem limites: rode python app.py {spec['model']} --calibrar")
    for line in limit_lines(rotations, limits or {}):
        print(line)
    if args.rapido:
        print_issues(json.loads(next(line[3:] for line in blender(str(path), 'rapido') if line.startswith('QA '))))
        print('RAPIDO nada salvo; antes de entregar, rode sem --rapido e olhe as fotos')
        return
    done = blender(str(path))
    summary(Path(next(line[3:] for line in done if line.startswith('OK '))))


if __name__ == '__main__':
    main()
