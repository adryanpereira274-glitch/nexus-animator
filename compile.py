# blender -b --factory-startup -P compile.py -- spec.json      (compila uma versão)
# blender -b --factory-startup -P compile.py -- modelo.fbx     (ossos, medidas e fotos em 4 ângulos)
# blender -b --factory-startup -P compile.py -- x.rig.json     (cria o rig e salva models/<name>.blend)
# blender -b --factory-startup -P compile.py -- x.split.json   (separa corpo/roupa/cabelo, ajusta pesos)
import bpy, bmesh, sys, os, re, json, math, shutil
import numpy as np
from mathutils import Euler, Vector, Quaternion, Matrix
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree
from bpy_extras import anim_utils

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from animation_spec import expand_spec, categorize_issue, semantic_rot, BODY, humanoid_bones, event_frames, mark_expected, semantic_rot, DIRECTIONS, load_limits, past_limits


def load(path, need_rig=True):
    path = os.path.join(ROOT, path)
    ext = os.path.splitext(path)[1].lower()
    if ext == '.blend':
        bpy.ops.wm.open_mainfile(filepath=path)
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        importers = {'.fbx': bpy.ops.import_scene.fbx, '.glb': bpy.ops.import_scene.gltf,
                     '.gltf': bpy.ops.import_scene.gltf, '.obj': bpy.ops.wm.obj_import}
        if ext not in importers:
            sys.exit(f"ERRO: formato {ext} não suportado")
        importers[ext](filepath=path)
    sc = bpy.context.scene
    arm = next((o for o in sc.objects if o.type == 'ARMATURE'), None)
    if need_rig and not arm:
        sys.exit("ERRO: modelo sem armature; crie o rig com uma spec .rig.json")
    return sc, arm


def check_name(name):
    if not re.fullmatch(r'[\w-]+', name):
        sys.exit("ERRO: name só aceita letras, números, _ e -")
    return name


def write_profile(path, arm):
    """Ossos do modelo, para conferir specs sem abrir o Blender."""
    path = os.path.join(ROOT, path)
    bones = {b.name: {'dir': list(b.tail_local - b.head_local), 'x': b.head_local.x} for b in arm.data.bones}
    with open(path + '.perfil.json', 'w', encoding='utf-8') as f:
        json.dump({'mtime': os.path.getmtime(path), 'bones': bones}, f)


def armature_quat(pb, deg):
    """Graus em eixos do armature (relativos ao repouso) -> quaternion local do osso."""
    rest = pb.bone.matrix_local.to_quaternion()
    return rest.inverted() @ Euler([math.radians(a) for a in deg], 'XYZ').to_quaternion() @ rest


def armature_rotvec(pb):
    """Inverso: rotação atual do osso como vetor eixo*graus nos eixos do armature."""
    rest = pb.bone.matrix_local.to_quaternion()
    q = rest @ pb.rotation_quaternion @ rest.inverted()
    if q.w < 0:
        q.negate()
    return [math.degrees(v) for v in q.to_exponential_map()]


def tag_origin(sc, arm, issues, limits):
    """Esticamento: uma junta passou do limite calibrado, ou é combinação/tecido?"""
    words = {bone: word for word, bone in BODY.items()}
    for issue in issues:
        if issue['code'] != 'mesh_stretch':
            continue
        if issue['bone'].startswith('Roupa_'):
            issue.update(origem='tecido', fix='tecido simulado: reduza o movimento das pernas ou avise o usuário')
            continue
        sc.frame_set(issue['frame'])
        causes = [(angle - ok, f"{words.get(bone, bone)} {word} {angle}° (livre até {ok}°)")
                  for bone in limits if bone in arm.pose.bones
                  for word, angle, group, ok in past_limits(limits, bone, armature_rotvec(arm.pose.bones[bone]))
                  if group == issue['bone']]
        if causes:
            issue.update(origem='limite_rig', causa=max(causes)[1],
                         fix='reduza se a pose permitir; se a pose precisa disso, é peso do rig: avise o usuário')
        else:
            issue.update(origem='combinacao', fix='nenhuma junta sozinha explica: combinação de juntas ou roupa; ajuste a pose')


def build(spec_path, zoom=None, quick=False):
    try:
        with open(spec_path, encoding='utf-8-sig') as file:
            spec = expand_spec(json.load(file))
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        sys.exit(f"ERRO na spec: {exc}")
    name = check_name(spec['name'])
    sc, arm = load(spec['model'])
    write_profile(spec['model'], arm)
    pivot = anatomy_warning(arm, [o for o in sc.objects if o.type == 'MESH'], spec['model'])  # ainda em repouso
    if any(abs(arm.matrix_world[i][j] - (i == j)) > 1e-3 for i in range(4) for j in range(4)):
        sys.exit("ERRO: armature com posição/rotação/escala; aplique o transform na cópia em models/")
    sc.name = name  # vira o nome do clipe no Unity
    sc.render.fps = spec.get('fps', 30)
    sc.frame_start, sc.frame_end = 1, spec['frames']
    arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.matrix_basis.identity()
        pb.rotation_mode = 'QUATERNION'

    bones = {b.name.lower(): b.name for b in arm.pose.bones}
    aliases = spec['aliases'] = {**BODY, **spec.get('aliases', {})}

    def bone(n):
        real = aliases.get(n, n).lower()
        if real not in bones:
            sys.exit(f"ERRO: osso '{n}' não existe. Ossos: {', '.join(bones.values())}")
        return arm.pose.bones[bones[real]]

    # graus em eixos do armature (X, Y, Z), relativos ao repouso; "move" em unidades do armature
    spec['pole'] = {bone(n).name: v for n, v in spec.get('pole', {}).items()}
    for k in spec['keys']:  # "do" (semântico) vira "rot"
        for n, actions in k.pop('do', {}).items():
            pb = bone(n)
            if any(bone(m) == pb for m in k.get('rot', {})):
                sys.exit(f"ERRO: frame {k['frame']}: '{n}' tem rot/do duplicado")
            try:
                deg = semantic_rot(actions, pb.bone.tail_local - pb.bone.head_local,
                                   pb.bone.head_local.x)
            except (ValueError, AttributeError) as exc:
                sys.exit(f"ERRO: frame {k['frame']}, {n}: {exc}")
            k['rot'] = {**k.get('rot', {}), n: deg}
    keys = sorted(spec['keys'], key=lambda k: k['frame'])
    used = {n for k in keys for n in k.get('rot', {})}
    moved = {n for k in keys for n in k.get('move', {})}
    previous = {}
    ik = {}  # ponta (pé/mão) -> empty animado com o alvo
    for n in dict.fromkeys(n for k in keys for n in k.get('ik', {})):
        end = bone(n)
        if not (end.parent and end.parent.parent):
            sys.exit(f"ERRO: ik em '{n}' precisa de 2 ossos acima")
        ik[end.name] = target = bpy.data.objects.new('ik_' + end.name, None)
        sc.collection.objects.link(target)
    chain = {b.name for n in ik for b in (arm.pose.bones[n], arm.pose.bones[n].parent, arm.pose.bones[n].parent.parent)}
    for k in keys:
        f = k['frame']
        if not 1 <= f <= spec['frames']:
            sys.exit(f"ERRO: frame {f} fora de 1..{spec['frames']}")
        for n, off in k.get('ik', {}).items():
            end = bone(n)
            target = ik[end.name]
            target.location = end.bone.head_local + Vector(off)
            target.rotation_euler = [math.radians(a) for a in k.get('rot', {}).get(n, (0, 0, 0))]
            target.keyframe_insert('location', frame=f)
            target.keyframe_insert('rotation_euler', frame=f)
            set_interp(target, f, k.get('interp'))  # vale para o trecho que começa nesta key
        for n, deg in k.get('rot', {}).items():
            pb = bone(n)
            if pb.name in ik:
                if n not in k.get('ik', {}):
                    sys.exit(f"ERRO: frame {f}: rot de '{n}' (ponta de IK) precisa de ik na mesma key")
                continue
            if pb.name in chain:
                sys.exit(f"ERRO: '{n}' é controlado pelo IK, não aceita rot")
            q = armature_quat(pb, deg)
            if n in previous:
                q.make_compatible(previous[n])  # evita flip
            previous[n] = pb.rotation_quaternion = q
            pb.keyframe_insert('rotation_quaternion', frame=f)
            set_interp(arm, f, k.get('interp'), f'"{pb.name}"')
        for n, off in k.get('move', {}).items():
            pb = bone(n)
            pb.location = pb.bone.matrix_local.to_3x3().inverted() @ Vector(off)
            pb.keyframe_insert('location', frame=f)
            set_interp(arm, f, k.get('interp'), f'"{pb.name}"')
    unreachable = solve_ik(sc, arm, ik, spec.get('pole', {}))
    if not used and not moved and not ik:
        sys.exit("ERRO: nenhuma key")
    simulated = bool(sim_cloth(sc, arm, spec))

    base = os.path.join(ROOT, 'out', name)
    os.makedirs(base, exist_ok=True)
    if zoom:  # quadro a quadro de um trecho, sem criar versão
        a, b = zoom
        if not (1 <= a <= b <= spec['frames'] and b - a < MAX_SHEET):
            sys.exit(f"ERRO: --quadros precisa de 1..{spec['frames']} e no máximo {MAX_SHEET} quadros")
        photos(sc, list(range(a, b + 1)), os.path.join(base, 'zoom.png'), 250)
        print(f"ZOOM {os.path.join(base, 'zoom.png')}")
        return
    if not quick:
        version = 1 + max([int(d[1:]) for d in os.listdir(base) if re.fullmatch(r'v\d+', d)], default=0)
        out = os.path.join(base, f'v{version:03}')
        os.makedirs(out)
        shutil.copy(spec_path, os.path.join(out, 'spec.json'))

    report = qa(sc, arm, spec)
    stretched, spots, heat = stretch(sc, arm)
    report['warnings'] = ([pivot] if pivot else []) + report['warnings'] + unreachable + stretched
    events = spec.get('events', [])
    report['issues'] = mark_expected([categorize_issue(warning) for warning in report['warnings']], events)
    limits = load_limits(spec['model'])[0]
    if limits:
        tag_origin(sc, arm, report['issues'], limits)
    report['timeline'] = {'events': events, 'keys': [
        {'frame': f, 'ids': [k['id'] for k in keys if k['frame'] == f and 'id' in k]}
        for f in sorted({k['frame'] for k in keys})]}
    n = sc.frame_end - sc.frame_start
    report['preview_frames'] = [sc.frame_start + round(n * i / 5) for i in range(6)]
    # momentos rápidos: eventos primeiro, depois saltos fora deles; 2 quadros de contexto
    fast = [f for e in events for f in range(e['start'] - 2, e['end'] + 3)]
    fast += [f for i in report['issues'] if i['code'] == 'rotation_jump' for f in (i['frame'] - 1, i['frame'])]
    fast = list(dict.fromkeys(f for f in fast if 1 <= f <= spec['frames']))
    report['timeline_frames'] = sorted(fast[:MAX_SHEET])
    report['timeline_omitted'] = sorted(fast[MAX_SHEET:])
    report['qa_not_checked'] = ['mesh_intersection']
    report['detail_spots'] = [{k: s[k] for k in ('bone', 'frame', 'value', 'count')} for s in spots]
    report['detail_frame'] = spots[0]['frame'] if spots else None
    report['detail'] = bool(spots)
    report.update(model=spec['model'], rows=4, loop=bool(spec.get('loop')), cloth_sim=simulated)
    if quick:  # só o QA: sem versão, fotos, FBX nem GLB
        print(f"QA {json.dumps(report, ensure_ascii=False)}")
        return
    with open(os.path.join(out, 'report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=1, ensure_ascii=False)

    stored = json.loads(arm.data.get('anatomy', 'null'))
    anatomy = anatomy_report(arm, [o for o in sc.objects if o.type == 'MESH'], stored, limits or {})
    if anatomy:  # camada de anatomia para a tela ("Ver rig")
        with open(os.path.join(out, 'anatomia.json'), 'w', encoding='utf-8') as f:
            json.dump(anatomy, f, ensure_ascii=False)

    model = os.path.splitext(os.path.basename(spec['model']))[0]
    for o in bpy.data.objects:
        o.select_set(False)
    export_fbx(arm, os.path.join(out, f'{model}@{name}.fbx'), simulated)
    bpy.ops.export_scene.gltf(filepath=os.path.join(out, 'anim.glb'), export_format='GLB',
        export_animation_mode='SCENE', export_cameras=False, export_lights=False)
    # calor só depois do export (não vai para FBX/GLB) e só quando há aviso
    heat = heat if spots else None
    if spots:  # um close por aviso de esticamento (colunas na ordem dos avisos), nos 4 ângulos
        photos(sc, [s['frame'] for s in spots], os.path.join(out, 'detail.png'), 300, width=report['height'] * 0.3,
               heat=heat, centers=[s['center'] for s in spots])
    if report['timeline_frames']:
        photos(sc, report['timeline_frames'], os.path.join(out, 'timeline.png'), 250, heat=heat)
    photos(sc, report['preview_frames'], os.path.join(out, 'preview.png'), heat=heat)  # por último: a tela espera por ela
    print(f"OK {out}\nQA {json.dumps(report, ensure_ascii=False)}")


INTERP = {'suave': 'BEZIER', 'linear': 'LINEAR', 'segura': 'CONSTANT'}
MAX_SHEET = 12  # colunas por folha de fotos


def set_interp(obj, frame, interp, path=''):
    ad = obj.animation_data
    for fc in anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot).fcurves:
        if path in fc.data_path:
            for key in fc.keyframe_points:
                if abs(key.co.x - frame) < 0.5:
                    # o Blender copia o modo da key anterior: "segura" não pode vazar para as seguintes
                    # shortcut: "linear" ainda vaza (walk atual foi ajustado assim); "suave" corta
                    if interp:
                        key.interpolation = INTERP[interp]
                    elif key.interpolation == 'CONSTANT':
                        key.interpolation = 'BEZIER'



def solve_ik(sc, arm, ik, poles):
    """IK analítico de 2 ossos, resolvido e gravado em todos os frames."""
    if not ik:
        return []
    update = bpy.context.view_layer.update
    baked, missed = {}, {}
    for f in range(sc.frame_start, sc.frame_end + 1):
        sc.frame_set(f)
        for name, target in ik.items():
            end = arm.pose.bones[name]
            low, up = end.parent, end.parent.parent
            for pb in (up, low, end):
                pb.matrix_basis.identity()
            update()
            root, goal = up.head.copy(), target.location.copy()
            a = (low.bone.head_local - up.bone.head_local).length
            b = (end.bone.head_local - low.bone.head_local).length
            line = goal - root
            d = min(max(line.length, abs(a - b) + 1e-4), a + b - 1e-5)
            if abs(line.length - d) > 0.005 * (a + b):
                missed.setdefault(name, []).append(f)
            line.normalize()
            # para onde o joelho/cotovelo aponta (personagem olha -Y)
            pole = Vector(poles.get(name, (0, -1, 0) if re.search('foot|toe|paw', name, re.I) else (0, 1, 0)))
            side = pole - line * pole.dot(line)
            if side.length_squared < 1e-8:
                fallback = Vector((1, 0, 0)) if abs(line.x) < 0.9 else Vector((0, 0, 1))
                side = fallback - line * fallback.dot(line)
            side.normalize()
            cos = max(-1, min(1, (a * a + d * d - b * b) / (2 * a * d)))
            joint = root + (line * cos + side * math.sqrt(1 - cos * cos)) * a
            for pb, child, want in ((up, low, joint), (low, end, root + line * d)):
                swing = (child.head - pb.head).rotation_difference(want - pb.head)
                m = (swing @ pb.matrix.to_quaternion()).to_matrix().to_4x4()
                m.translation = pb.head
                pb.matrix = m
                update()
            m = (target.rotation_euler.to_quaternion() @ end.bone.matrix_local.to_quaternion()).to_matrix().to_4x4()
            m.translation = end.head
            end.matrix = m
            update()
            for pb in (up, low, end):
                baked.setdefault(pb.name, []).append((f, pb.matrix_basis.to_quaternion()))
    for name, values in baked.items():
        pb, last = arm.pose.bones[name], None
        for f, q in values:
            if last:
                q.make_compatible(last)
            pb.rotation_quaternion = last = q
            pb.keyframe_insert('rotation_quaternion', frame=f)
    for target in ik.values():
        bpy.data.objects.remove(target)
    return [f"alvo IK fora do alcance em {n}: {len(fs)} frames (primeiro {fs[0]})" for n, fs in missed.items()]


# (rigidez: volta à forma por passo, arrasto, atraso em s quando há velocidade do chão); 120 passos/s
# Os mesmos números estão em unity/RoupaFisica.cs
TURN = math.radians(3.5)
FABRICS = {'leve': (0.015, 0.07, 0.12), 'medio': (0.02, 0.07, 0.08), 'couro': (0.07, 0.18, 0.04)}


def sim_cloth(sc, arm, spec):
    """Dois padrões: "light" = tecido (ossos Roupa_*, física de molas); "solid" = corpo, em que o light bate.
    Grava nos frames; só vale na tela (ver export_fbx). Devolve se simulou."""
    kind = spec.get('cloth', 'medio')
    if kind != 'off' and kind not in FABRICS:
        sys.exit(f"ERRO: cloth deve ser {', '.join(FABRICS)} ou off")
    if kind == 'off' or 'cloth' not in arm.data:
        return
    if any(n.startswith('Roupa_') for k in spec['keys'] for n in [*k.get('rot', {}), *k.get('move', {})]):
        sys.exit('ERRO: ossos Roupa_* são automáticos; para animar à mão use "cloth": "off"')
    info = json.loads(arm.data['cloth'])
    stiff, drag, lag = FABRICS[kind]
    bones = arm.data.bones
    chains = [[f'Roupa_{c:02}_{j}' for j in range(LINKS)] for c in range(CHAINS)]
    rest = [[bones[ch[0]].head_local.copy(), *(bones[n].tail_local.copy() for n in ch)] for ch in chains]
    hip_rest = bones[info['hips']].matrix_local.copy()
    center = bones[info['hips']].head_local
    # solid = cápsulas das pernas (os Roupa_* só pendem do quadril para baixo); só empurram quando encostam
    legs = info['legs'] if spec.get('cloth_collision', True) else []

    # poses do quadril e das pernas em cada frame (sem deformar a malha, para ir rápido)
    mods = [m for o in sc.objects if o.type == 'MESH' for m in o.modifiers if m.type == 'ARMATURE']
    for m in mods:
        m.show_viewport = False
    frames = []
    for f in range(sc.frame_start, sc.frame_end + 1):
        sc.frame_set(f)
        hip = arm.pose.bones[info['hips']].matrix.copy()
        caps = [(arm.pose.bones[a].head.copy(), arm.pose.bones[b].head.copy()) for a, b, _ in legs]
        frames.append((hip, caps))
    for m in mods:
        m.show_viewport = True

    def follow(hip):
        """Só giro vertical e posição do quadril: o tecido continua caindo para baixo."""
        delta = hip @ hip_rest.inverted()
        yaw = delta.to_euler('XYZ').z
        # shortcut: personagem deitado (morte, queda) mantém o tecido "em pé"; tratar gravidade quando precisar
        return Matrix.Translation(delta @ center) @ Matrix.Rotation(yaw, 4, 'Z') @ Matrix.Translation(-center)

    def outward(q):
        o = Vector((q.x - center.x, q.y - center.y, 0))
        return o.normalized() if o.length > 1e-5 else Vector((0, -1, 0))

    rest_caps = [(bones[a].head_local, bones[b].head_local) for a, b, _ in legs]

    def limit_for(q, capsule, r):
        d = q - closest(q, *capsule)
        # ponto que já está por dentro da perna no repouso não colide (senão seria jogado para fora)
        return 0.0 if d.dot(outward(q)) < 0 else min(r, d.length)

    limits = [[[limit_for(q, rest_caps[i], r) for i, (_, _, r) in enumerate(legs)] for q in chain] for chain in rest]
    lengths = [[(q[j + 1] - q[j]).length for j in range(LINKS)] for q in rest]

    def collide(point, out, caps, limit):
        for (a, b), r in zip(caps, limit):
            c = closest(point, a, b)
            d = point - c
            along = d.dot(out)
            side = (d - out * along).length
            if side < r:  # empurra só para fora do corpo: contínuo, não troca de lado quando a perna passa
                need = math.sqrt(r * r - side * side)
                if along < need:
                    point = point + out * (need - along)
        return point

    fps = sc.render.fps
    sub = max(1, round(120 / fps))  # ~120 passos/s
    count = len(frames)
    loop = bool(spec.get('loop')) and count > 2
    period = count - 1 if loop else count
    wind = Vector((0, spec.get('speed', 0) * lag, 0))  # o tecido fica para trás de quem anda
    moves = [follow(hip) for hip, _ in frames]
    order = [i % period for i in range(period * 6)] if loop else [0] * fps + list(range(count))
    first = len(order) - period
    pos = [[moves[0] @ q for q in chain] for chain in rest]
    prev = [[p.copy() for p in chain] for chain in pos]
    record, last = [], order[0]
    for step, f in enumerate(order):
        for k in range(1, sub + 1):
            t = k / sub
            m0, m1 = moves[last], moves[f]
            caps = [(a0.lerp(a1, t), b0.lerp(b1, t)) for (a0, b0), (a1, b1) in zip(frames[last][1], frames[f][1])]
            turn = m0.to_quaternion().slerp(m1.to_quaternion(), t)
            for c, chain in enumerate(rest):
                pos[c][0] = (m0 @ chain[0]).lerp(m1 @ chain[0], t)
                out = turn @ outward(chain[1])
                for j in range(1, LINKS + 1):
                    p, head, length = pos[c][j], pos[c][j - 1], lengths[c][j - 1]
                    shape = head + turn @ (chain[j] - chain[j - 1]) + wind / LINKS
                    new = p + (p - prev[c][j]) * (1 - drag) + (shape - p) * stiff
                    prev[c][j] = p
                    for _ in range(2):
                        new = head + (new - head).normalized() * length
                        middle = (head + new) / 2
                        new += collide(middle, out, caps, limits[c][j]) - middle
                        new = collide(new, out, caps, limits[c][j])
                    # giro máximo por passo: sem isso o osso chicoteia quando a perna bate
                    old, want = (p - head).normalized(), (new - head).normalized()
                    angle = old.angle(want, 0)
                    if angle > TURN:
                        want = Quaternion(old.cross(want).normalized(), TURN) @ old
                    pos[c][j] = head + want * length
        last = f
        if step >= first:
            record.append([[p.copy() for p in chain] for chain in pos])
    if loop:  # espalha a sobra da emenda pela volta inteira para o loop fechar exato
        gap = [[record[0][c][j] - record[-1][c][j] for j in range(LINKS + 1)] for c in range(CHAINS)]
        record.append([[p.copy() for p in chain] for chain in record[0]])
        for i in range(1, period):
            for c in range(CHAINS):
                for j in range(LINKS + 1):
                    record[i][c][j] += gap[c][j] * (i / period)

    previous = {}
    for i, (points, (hip, _)) in enumerate(zip(record, frames)):
        for c, chain in enumerate(chains):
            parent, parent_rest = hip, hip_rest
            for j, name in enumerate(chain):
                free = parent @ parent_rest.inverted() @ bones[name].matrix_local
                swing = free.col[1].xyz.rotation_difference(points[c][j + 1] - free.translation)
                turn = free.to_quaternion()
                q = turn.inverted() @ swing @ turn
                if name in previous:
                    q.make_compatible(previous[name])
                pb = arm.pose.bones[name]
                previous[name] = pb.rotation_quaternion = q
                pb.keyframe_insert('rotation_quaternion', frame=sc.frame_start + i)
                parent, parent_rest = free @ q.to_matrix().to_4x4(), bones[name].matrix_local
    return True


def export_fbx(arm, path, simulated):
    """A física de roupa é só da tela: no FBX os ossos Roupa_* vão em repouso (GLB e fotos mantêm a simulação)."""
    curves, cloth = [], []
    if simulated:
        data = arm.animation_data
        curves = [c for c in anim_utils.action_get_channelbag_for_slot(data.action, data.action_slot).fcurves
                  if '"Roupa_' in c.data_path]
        cloth = [pb for pb in arm.pose.bones if pb.name.startswith('Roupa_')]
    for curve in curves:
        curve.mute = True
    for pb in cloth:
        pb.rotation_quaternion = (1, 0, 0, 0)  # curva muda congela o último valor
    bpy.ops.export_scene.fbx(filepath=path, object_types={'ARMATURE', 'MESH'},
        add_leaf_bones=False, apply_scale_options='FBX_SCALE_UNITS', axis_forward='-Z', axis_up='Y',
        bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
        bake_anim_simplify_factor=0.0, path_mode='COPY', embed_textures=True)
    for curve in curves:
        curve.mute = False


def spec_ik(spec):
    return dict.fromkeys(n for k in spec['keys'] for n in k.get('ik', {}))


def qa(sc, arm, spec):
    """Mede a animação bake: saltos, emenda do loop e pés."""
    frames = []
    for f in range(sc.frame_start, sc.frame_end + 1):
        sc.frame_set(f)
        frames.append({pb.name: (pb.matrix_basis.to_quaternion(), (arm.matrix_world @ pb.head).copy())
                       for pb in arm.pose.bones})
    height = max(max(b.head_local.z, b.tail_local.z) for b in arm.data.bones) * arm.scale.z
    angle = lambda a, b: math.degrees(2 * math.acos(min(1, abs(a.dot(b)))))
    warnings = []
    quiet = event_frames(spec.get('events', []))
    for n in frames[0]:
        steps = [(angle(frames[i - 1][n][0], frames[i][n][0]), i + 1) for i in range(1, len(frames))]
        for group in ([s for s in steps if s[1] not in quiet], [s for s in steps if s[1] in quiet]):
            jump, at = max(group, default=(0, 1))
            if jump > 30:
                warnings.append(f"salto de {jump:.0f}° em {n} no frame {at}")
        seam = angle(frames[0][n][0], frames[-1][n][0])
        drift = (frames[0][n][1] - frames[-1][n][1]).length
        if spec.get('loop') and (seam > 2 or drift > 0.01 * height):
            warnings.append(f"loop não fecha em {n}: {seam:.0f}°, {drift:.3f}")
        if re.search(r'foot|toe|paw', n, re.I):
            rest_z = (arm.matrix_world @ arm.data.bones[n].head_local).z
            low, at = min((fr[n][1].z, i) for i, fr in enumerate(frames, 1))
            if low < rest_z - 0.02 * height:
                warnings.append(f"{n} atravessa o chão: {rest_z - low:.3f} (frame {at})")
            # com o pé no chão, ele só pode andar com o chão (speed, para +Y)
            step = Vector((0, spec.get('speed', 0) / sc.render.fps, 0))
            start, slide, slide_frame = None, 0, None
            for i, fr in enumerate(frames):
                pos = fr[n][1]
                if pos.z >= rest_z + 0.01 * height:
                    start = None
                    continue
                start = start or (i, pos)
                distance = (pos - start[1] - step * (i - start[0])).xy.length
                if distance > slide:
                    slide, slide_frame = distance, i + 1
            if slide > 0.03 * height:
                warnings.append(f"{n} desliza no chão: {slide:.3f} (frame {slide_frame})")
    for n in spec_ik(spec):
        end = arm.data.bones[next(b.name for b in arm.data.bones if b.name.lower() == spec.get('aliases', {}).get(n, n).lower())]
        low, up = end.parent.name, end.parent.parent.name
        pole = Vector(spec.get('pole', {}).get(end.name, (0, -1, 0) if re.search('foot|toe|paw', end.name, re.I) else (0, 1, 0)))
        bad = 0
        for fr in frames:
            root, joint, tip = fr[up][1], fr[low][1], fr[end.name][1]
            line = (tip - root).normalized()
            bend = (joint - root) - line * (joint - root).dot(line)
            bad += bend.dot(pole) < -0.005 * height
        if bad:
            warnings.append(f"{low} dobra ao contrário em {bad} frames")
    return {'name': spec['name'], 'frames': len(frames), 'fps': sc.render.fps,
            'height': round(height, 3), 'warnings': warnings}


def bounds(sc):
    pts = [o.matrix_world @ Vector(c) for o in sc.objects if o.type == 'MESH' for c in o.bound_box]
    if not pts:
        sys.exit("ERRO: modelo sem malha")
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    return lo, hi


def paint(sc, heat, frame):
    """Cinza; amarelo = aresta esticada (>2x, mesma regra do aviso); vermelho = 4x ou mais."""
    for obj in [o for o in sc.objects if o.type == 'MESH']:
        mesh = obj.data
        colors = np.tile(np.array((0.8, 0.8, 0.8, 1), dtype=np.float32), (len(mesh.vertices), 1))
        ratio = heat.get(obj, {}).get(frame)
        if ratio is not None:
            colors[ratio > 1] = (1, 0.75, 0, 1)
            colors[ratio >= 4] = (1, 0, 0, 1)
        attr = mesh.color_attributes.get('qa_calor') or mesh.color_attributes.new('qa_calor', 'FLOAT_COLOR', 'POINT')
        attr.data.foreach_set('color', colors.ravel())
        mesh.color_attributes.active_color = mesh.color_attributes['qa_calor']
        mesh.color_attributes.render_color_index = mesh.color_attributes.find('qa_calor')
        mesh.update()


def photos(sc, frames, path, px_size=300, center=None, width=None, heat=None, centers=None):
    """Folha de contato. Linhas: frente, lado direito, costas, lado esquerdo; uma coluna por frame.
    heat: pinta o esticamento (de stretch); centers: um centro por coluna."""
    lo, hi = bounds(sc)
    mid, size = center or (lo + hi) / 2, max(hi - lo)
    cam = bpy.data.objects.new('qa_cam', bpy.data.cameras.new('qa_cam'))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.type, cam.data.ortho_scale = 'ORTHO', width or size * 1.25
    cam.data.clip_end = size * 20
    r = sc.render
    r.engine, r.resolution_x, r.resolution_y, r.resolution_percentage = 'BLENDER_WORKBENCH', px_size, px_size, 100
    r.image_settings.file_format = 'PNG'
    r.film_transparent = False
    d, q = size * 5, math.pi / 2
    views = ((Vector((0, -d, 0)), 0), (Vector((-d, 0, 0)), -q), (Vector((0, d, 0)), 2 * q), (Vector((d, 0, 0)), q))
    color_type = sc.display.shading.color_type
    if heat:
        sc.display.shading.color_type = 'VERTEX'
    rows = []
    for offset, rz in views:
        cam.rotation_euler = (q, 0, rz)
        row = []
        for i, f in enumerate(frames):
            cam.location = (centers[i] if centers else mid) + offset
            sc.frame_set(f)
            if heat:
                paint(sc, heat, f)
            r.filepath = path + '.tmp.png'
            bpy.ops.render.render(write_still=True)
            img = bpy.data.images.load(r.filepath)
            row.append(np.array(img.pixels[:], dtype=np.float32).reshape(px_size, px_size, 4))
            bpy.data.images.remove(img)
        rows.append(np.hstack(row))
    sc.display.shading.color_type = color_type
    sheet = np.vstack(rows[::-1])  # pixels do Blender começam de baixo
    img = bpy.data.images.new('sheet', sheet.shape[1], sheet.shape[0], alpha=True)
    img.pixels = sheet.ravel()
    img.filepath_raw, img.file_format = path, 'PNG'
    img.save()
    os.remove(path + '.tmp.png')


def coords(obj):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get('co', co)
    edges = np.empty(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get('vertices', edges)
    ev.to_mesh_clear()
    return co.reshape(-1, 3), edges.reshape(-1, 2)


def rest_state(obj, arm):
    """Arestas, comprimentos no repouso e grupo dominante de cada vértice."""
    arm.data.pose_position = 'REST'
    bpy.context.view_layer.update()
    co, edges = coords(obj)
    arm.data.pose_position = 'POSE'
    owner = np.full(max(len(co), len(obj.data.vertices)), -1)
    for v in obj.data.vertices:
        g = max(v.groups, key=lambda g: g.weight, default=None)
        if g:
            owner[v.index] = g.group
    return edges, np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1), owner


def stretched_edges(obj, co, edges, rest, owner, tiny, limit=2.0):
    """-> (comprimentos, arestas ruins, {grupo: arestas ruins}). A regra dos avisos."""
    now = np.linalg.norm(co[edges[:, 0]] - co[edges[:, 1]], axis=1)
    bad = np.nonzero((now > rest * limit) & (now - rest > tiny))[0]
    keys = owner[edges[bad, 0]]
    found, first = np.unique(keys, return_index=True)
    groups = {obj.vertex_groups[int(g)].name if g >= 0 else obj.name: bad[keys == g]
              for g in found[np.argsort(first)]}  # ordem da primeira aresta: desempata os avisos
    return now, bad, groups


def stretch(sc, arm, limit=2.0):
    """Arestas que esticam mais que `limit` vezes em relação ao repouso, agrupadas por osso.
    Devolve (avisos, um ponto por aviso, calor {objeto: {frame: razão por vértice, 1 = normal}})."""
    lo, hi = bounds(sc)
    tiny = max(hi - lo) * 0.002  # arestas minúsculas geram razões enganosas
    worst, heat = {}, {}
    for obj in [o for o in sc.objects if o.type == 'MESH']:
        edges, rest, owner = rest_state(obj, arm)
        for f in range(sc.frame_start, sc.frame_end + 1):
            sc.frame_set(f)
            co, now_edges = coords(obj)
            if len(now_edges) != len(edges):
                return [f"{obj.name}: topologia muda na animação; esticamento não medido"], [], {}
            now, bad, by_bone = stretched_edges(obj, co, edges, rest, owner, tiny, limit)
            # shortcut: sem calor se a malha avaliada tem outro número de vértices; float16 por vértice e frame
            if len(bad) and len(co) == len(obj.data.vertices):
                ratio = np.ones(len(co), dtype=np.float16)
                values = np.minimum(now[bad] / np.maximum(rest[bad], 1e-9), 100).astype(np.float16)
                for end in (0, 1):
                    np.maximum.at(ratio, edges[bad, end], values)
                heat.setdefault(obj, {})[f] = ratio
            for bone, ids in by_bone.items():
                if len(ids) > worst.get(bone, (0,))[0]:
                    spot = Vector(np.median(co[edges[ids, 0]], axis=0).tolist())
                    worst[bone] = (len(ids), f, float((now[ids] / np.maximum(rest[ids], 1e-9)).max()), obj.matrix_world @ spot)
    top = sorted(worst.items(), key=lambda kv: -kv[1][0])
    top = [t for t in top if t[1][0] >= 10][:6]
    warnings = [f"malha esticada perto de {b}: {n} arestas, até {r:.1f}x (frame {f})" for b, (n, f, r, _) in top]
    spots = [{'bone': b, 'frame': f, 'value': round(r, 1), 'count': n, 'center': spot} for b, (n, f, r, spot) in top]
    return warnings, spots, heat


STEP, MAX_ANGLE, MAX_TWIST = 5, 120, 90


def calibrate(path):
    """Gira uma junta de cada vez e anota até onde cada grupo aguenta sem aviso. Não salva o modelo."""
    sc, arm = load(path)
    arm.animation_data_clear()
    for pb in arm.pose.bones:
        pb.matrix_basis.identity()
        pb.rotation_mode = 'QUATERNION'
    lo, hi = bounds(sc)
    tiny = max(hi - lo) * 0.002
    states = [(o, *rest_state(o, arm)) for o in sc.objects if o.type == 'MESH']
    names = {n.lower(): n for n in arm.pose.bones.keys()}
    limits, poses = {}, 0
    words = ('cima', 'baixo', 'frente', 'tras', 'fora', 'dentro', 'esquerda', 'direita', 'torcer')
    # shortcut: uma junta por vez, sem move/ik; quadril fica de fora (gira o corpo inteiro)
    for part, bone in BODY.items():
        if part == 'quadril' or bone.lower() not in names:
            continue
        pb = arm.pose.bones[names[bone.lower()]]
        done = []
        for word in words:
            try:
                axis = semantic_rot({word: 1}, pb.bone.tail_local - pb.bone.head_local, pb.bone.head_local.x)
            except ValueError:
                continue
            if axis in done:  # "esquerda" repete "fora" em osso lateral
                continue
            done.append(axis)
            found = {}
            for angle in range(STEP, (MAX_TWIST if word == 'torcer' else MAX_ANGLE) + 1, STEP):
                pb.rotation_quaternion = armature_quat(pb, [v * angle for v in axis])
                bpy.context.view_layer.update()
                poses += 1
                for obj, edges, rest, owner in states:
                    now, _, groups = stretched_edges(obj, coords(obj)[0], edges, rest, owner, tiny)
                    for group, ids in groups.items():
                        # shortcut: ossos Roupa_* dependem da simulação, que não roda aqui
                        if len(ids) < 10 or group.startswith('Roupa_'):
                            continue
                        entry = found.setdefault(group, {'ok': angle - STEP, 'alto': None})
                        if entry['alto'] is None and (now[ids] / np.maximum(rest[ids], 1e-9)).max() >= 4:
                            entry['alto'] = angle
            pb.rotation_quaternion = (1, 0, 0, 0)
            limits.setdefault(pb.name, {})[word] = {'axis': axis, 'groups': found}
    with open(path + '.limites.json', 'w', encoding='utf-8') as f:
        json.dump({'mtime': os.path.getmtime(path), 'limits': limits}, f)
    print(f"OK {path}.limites.json: {len(limits)} ossos, {poses} poses")


def inspect(path):
    sc, arm = load(path, need_rig=False)
    lo, hi = bounds(sc)
    mid, size = (lo + hi) / 2, max(hi - lo)
    out = os.path.join(ROOT, 'out', '_inspect')
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, os.path.splitext(os.path.basename(path))[0] + '.png')
    for b in arm.data.bones if arm else []:
        h = b.head_local
        print(f"BONE {b.name} parent={b.parent.name if b.parent else '-'} head=({h.x:.3f},{h.y:.3f},{h.z:.3f})")
    if arm:
        write_profile(path, arm)
        names = {b.name.lower(): b.name for b in arm.data.bones}
        print("SEMANTICO " + ", ".join(f"{w}={names[n.lower()]}" for w, n in BODY.items() if n.lower() in names))
        missing = [w for w, n in BODY.items() if n.lower() not in names]
        if missing:
            print(f"SEM NOME (use aliases): {', '.join(missing)}")
        pivot = anatomy_warning(arm, [o for o in sc.objects if o.type == 'MESH'], path, unsure=True)
        if pivot:
            print(f"AVISO {pivot}")
        arm.hide_render = True
    photos(sc, [sc.frame_current], png, 600)
    print(f"BOUNDS min=({lo.x:.3f},{lo.y:.3f},{lo.z:.3f}) max=({hi.x:.3f},{hi.y:.3f},{hi.z:.3f})")
    print(f"FOTOS {png} (de cima p/ baixo: frente, direita, costas, esquerda; "
          f"cada foto mostra {size * 1.25:.3f} unidades, centro=({mid.x:.3f},{mid.y:.3f},{mid.z:.3f})) "
          f"{'COM' if arm else 'SEM'} rig")


def keep_largest_island(mesh):
    bm = bmesh.new()
    bm.from_mesh(mesh)
    seen, islands = set(), []
    for v in bm.verts:
        if v in seen:
            continue
        island, stack = [], [v]
        seen.add(v)
        while stack:
            u = stack.pop()
            island.append(u)
            for e in u.link_edges:
                w = e.other_vert(u)
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        islands.append(island)
    largest = max(islands, key=len)
    bmesh.ops.delete(bm, geom=[v for i in islands if i is not largest for v in i], context='VERTS')
    bm.to_mesh(mesh)
    bm.free()


def auto_weights(sc, arm, meshes):
    """Pesos automáticos calculados numa cópia fechada (voxel) e copiados para a malha original:
    o cálculo direto falha em malhas abertas ou com peças soltas, comuns em modelos prontos."""
    verts, faces = [], []
    for o in meshes:
        base = len(verts)
        verts += [v.co.copy() for v in o.data.vertices]
        faces += [[base + i for i in p.vertices] for p in o.data.polygons]
    mesh = bpy.data.meshes.new('proxy')
    mesh.from_pydata(verts, [], faces)
    proxy = bpy.data.objects.new('proxy', mesh)
    sc.collection.objects.link(proxy)
    lo, hi = bounds(sc)
    mesh.remesh_voxel_size = max(hi - lo) / 150
    for o in sc.objects:
        o.select_set(o == proxy)
    bpy.context.view_layer.objects.active = proxy
    bpy.ops.object.voxel_remesh()
    keep_largest_island(proxy.data)  # casca interna e pedaços soltos fazem o cálculo falhar
    arm.select_set(True)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.parent_set(type='ARMATURE_AUTO')

    tree = KDTree(len(proxy.data.vertices))
    for v in proxy.data.vertices:
        tree.insert(v.co, v.index)
    tree.balance()
    names = [g.name for g in proxy.vertex_groups]
    for o in meshes:
        groups = {n: o.vertex_groups.new(name=n) for n in names}
        for v in o.data.vertices:
            for g in proxy.data.vertices[tree.find(v.co)[1]].groups:
                groups[names[g.group]].add([v.index], g.weight, 'REPLACE')
        o.parent = arm
        o.modifiers.new('Armature', 'ARMATURE').object = arm
    bpy.data.objects.remove(proxy)


def rig(spec_path):
    """Cria armature a partir das juntas dadas pela IA e aplica pesos automáticos."""
    spec = json.load(open(spec_path, encoding='utf-8'))
    name = check_name(spec['name'])
    sc, _ = load(spec['model'], need_rig=False)
    meshes = [o for o in sc.objects if o.type == 'MESH']
    for o in meshes:  # solta de rig antigo e aplica o transform
        world = o.matrix_world.copy()
        o.parent = None
        o.data = o.data.copy()
        o.data.transform(world)
        o.matrix_world.identity()
        for m in [m for m in o.modifiers if m.type == 'ARMATURE']:
            o.modifiers.remove(m)
        o.vertex_groups.clear()
    for o in [o for o in sc.objects if o.type != 'MESH']:
        bpy.data.objects.remove(o)

    if spec.get('template') == 'humano':
        try:
            spec['bones'] = humanoid_bones(spec.get('points', {}))
        except ValueError as exc:
            sys.exit(f"ERRO no rig: {exc}")
    elif 'template' in spec:
        sys.exit("ERRO: template desconhecido (só 'humano')")
    bones = list(spec['bones'])
    if spec.get('mirror', True):  # "X.L" gera "X.R" espelhado em X
        flip = lambda n: n[:-2] + '.R' if n and n.endswith('.L') else n
        names = {b['name'] for b in bones}
        bones += [{'name': flip(b['name']), 'parent': flip(b.get('parent')),
                   'head': [-b['head'][0], *b['head'][1:]], 'tail': [-b['tail'][0], *b['tail'][1:]]}
                  for b in bones if b['name'].endswith('.L') and flip(b['name']) not in names]

    arm = bpy.data.objects.new(name, bpy.data.armatures.new(name))
    sc.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    made = {}
    for b in bones:
        eb = made[b['name']] = arm.data.edit_bones.new(b['name'])
        eb.head, eb.tail = b['head'], b['tail']
        if (eb.tail - eb.head).length < 1e-5:
            sys.exit(f"ERRO: osso {b['name']} com comprimento zero")
    for b in bones:
        if b.get('parent'):
            if b['parent'] not in made:
                sys.exit(f"ERRO: pai '{b['parent']}' de {b['name']} não existe")
            made[b['name']].parent = made[b['parent']]
    bpy.ops.object.mode_set(mode='OBJECT')

    auto_weights(sc, arm, meshes)

    # vértice sem peso (malha aberta/solta) vai 100% para o osso mais próximo
    segs = [(b.name, np.array(b.head_local), np.array(b.tail_local)) for b in arm.data.bones]
    total = loose = 0
    for o in meshes:
        total += len(o.data.vertices)
        miss = [v.index for v in o.data.vertices if sum(g.weight for g in v.groups) < 1e-4]
        if not miss:
            continue
        loose += len(miss)
        pts = np.array([o.data.vertices[i].co for i in miss])
        dist = [np.linalg.norm(pts - h - np.clip((pts - h) @ (t - h) / ((t - h) @ (t - h)), 0, 1)[:, None] * (t - h), axis=1)
                for _, h, t in segs]
        for i, k in zip(miss, np.argmin(dist, axis=0)):
            group = o.vertex_groups.get(segs[k][0]) or o.vertex_groups.new(name=segs[k][0])
            group.add([i], 1.0, 'REPLACE')

    hips, thighs = leg_bones(arm, spec.get('hips'), spec.get('thighs'))
    if len(hips) == 1 and len(thighs) == 2 and spec.get('thigh_fix', True):
        lo, hi = bounds(sc)
        info = pelvis_estimate(arm, meshes, thighs)
        if info and info['invalido']:
            print(f"AVISO anatomia: ponto 'coxa' (z {info['articulacao']:.3f}) abaixo da virilha; use z ~{info['estimado']:.3f}")
        print(f"OK quadril/coxa pela anatomia em {sum(anatomic_thighs(arm, o, hi.z - lo.z, hips[0], thighs) for o in meshes)} vértices")

    path = os.path.join(ROOT, 'models', name + '.blend')
    if os.path.exists(path) and not spec.get('overwrite'):
        sys.exit(f"ERRO: {path} já existe; use outro name ou \"overwrite\": true")
    try:
        bpy.ops.file.pack_all()
    except RuntimeError as e:
        print(f"AVISO texturas não empacotadas: {e}")
    bpy.ops.wm.save_as_mainfile(filepath=path)
    print(f"OK {path}: {len(bones)} ossos; {loose}/{total} vértices sem peso automático (ligados ao osso mais próximo)")
    if loose > total * 0.05:
        print("AVISO muitos vértices por proximidade: confira esticamento ao animar")


PARTS = ('corpo', 'roupa', 'cabelo')
COLORS = ((0.85, 0.55, 0.4, 1), (0.15, 0.45, 0.9, 1), (0.9, 0.75, 0.1, 1))


def clamp(x):
    return max(0.0, min(1.0, x))


def smooth(values, links, times):
    for _ in range(times):
        values = [(v + sum(values[j] for j in links[i]) / len(links[i])) / 2 if links[i] else v
                  for i, v in enumerate(values)]
    return values


def classify(arm, verts, polys, links, segments, height):
    """0 corpo (segue os ossos, inclui roupa justa), 1 roupa solta, 2 cabelo.
    Solta = há outra superfície entre o osso e o ponto, ou está longe demais para ser o próprio membro."""
    tree = BVHTree.FromPolygons(verts, polys)

    # raio típico de cada membro: primeira superfície em volta do osso
    radius = {}
    for bone, parts in segments.items():
        hits = []
        for a, b in parts:
            axis = (b - a).normalized()
            side = axis.orthogonal().normalized()
            for t in (0.25, 0.5, 0.75):
                for i in range(12):
                    ray = Quaternion(axis, i * math.pi / 6) @ side
                    hit = tree.ray_cast(a.lerp(b, t), ray, height * 0.2)
                    if hit[0] is not None:
                        hits.append(hit[3])
        radius[bone] = float(np.percentile(hits, 60)) if hits else height * 0.03

    head = {b.name for b in arm.data.bones
            if any(re.search('head|cabeca', x.name, re.I) for x in [b, *b.parent_recursive])}
    nearest, loose = [], []
    for p in verts:
        d, bone, c = min(((p - c).length, bone, c) for bone, parts in segments.items()
                         for c in (closest(p, a, b) for a, b in parts))
        nearest.append(bone)
        r = radius[bone]
        layered = False
        if d > r:
            hit = tree.ray_cast(c, (p - c).normalized(), d - height * 0.012)
            layered = hit[0] is not None
        loose.append(1.0 if layered or d > r * 1.7 + height * 0.012 else 0.0)
    loose = smooth(loose, links, 3)  # tira pontos soltos isolados
    return [(2 if nearest[i] in head else 1) if v > 0.5 else 0 for i, v in enumerate(loose)], radius


def closest(p, a, b):
    ab = b - a
    return a + ab * clamp((p - a).dot(ab) / max(ab.length_squared, 1e-12))


CHAINS, LINKS = 12, 3  # correntes em volta do quadril e ossos por corrente


def hanging(arm, verts, part, links, segments, radius, height, hips, thighs, bones):
    """Por vértice: (quanto é tecido pendurado 0..1, distância a cada osso)."""
    looseness = smooth([1.0 if k == 1 else 0.0 for k in part], links, 4)  # transição sem degrau
    legs = {hips} | {b.name for t in thighs for b in [arm.data.bones[t], *arm.data.bones[t].children_recursive]}
    feet = [b for t in thighs for knee in arm.data.bones[t].children if not re.search('twist', knee.name, re.I)
            for b in knee.children if not re.search('twist', b.name, re.I)]
    foot = {x.name for f in feet for x in [f, *f.children_recursive]}
    hip_z = sum(arm.data.bones[t].head_local.z for t in thighs) / len(thighs)
    result = []
    for i, p in enumerate(verts):
        dist = {b: min((p - closest(p, a, c)).length for a, c in parts) for b, parts in segments.items()}
        near = min(dist, key=dist.get)
        # só o tecido afastado da perna: bota e enfeite colados continuam presos ao membro
        if bones:
            away = 0.0 if near in foot else clamp((dist[near] - (radius[near] + height * 0.002)) / (height * 0.015))
        else:  # sem ossos de roupa: só o tecido bem afastado, e pés ficam como estão
            away = 0.0 if near in foot else clamp((dist[near] - height * 0.05) / (height * 0.03))
        hang = looseness[i] * away * clamp((hip_z - p.z) / (height * 0.05)) if near in legs else 0.0
        result.append((hang, dist))
    return result


def add_cloth_bones(arm, points, hips, thighs):
    """Correntes de ossos em volta do quadril, seguindo o formato do tecido pendurado."""
    center = arm.data.bones[hips].head_local
    top = sum(arm.data.bones[t].head_local.z for t in thighs) / len(thighs)
    bottom = float(np.percentile([p.z for p in points], 2))
    polar = [(math.atan2(p.x - center.x, -(p.y - center.y)) % math.tau,
              math.hypot(p.x - center.x, p.y - center.y), p.z) for p in points]
    step, span = math.tau / CHAINS, (top - bottom) / LINKS
    for o in bpy.context.view_layer.objects:
        o.select_set(o == arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode='EDIT')
    for c in range(CHAINS):
        joints = []
        for j in range(LINKS + 1):
            z = top - span * j
            level = [(a, r) for a, r, h in polar if abs(h - z) < span / 2]
            near = [r for a, r in level if abs((a - c * step + math.pi) % math.tau - math.pi) < step]
            r = float(np.median(near or [r for _, r in level] or [r for _, r, _ in polar]))
            joints.append(Vector((center.x + r * math.sin(c * step), center.y - r * math.cos(c * step), z)))
        parent = arm.data.edit_bones[hips]
        for j in range(LINKS):
            bone = arm.data.edit_bones.new(f'Roupa_{c:02}_{j}')
            bone.head, bone.tail, bone.parent = joints[j], joints[j + 1], parent
            parent = bone
    bpy.ops.object.mode_set(mode='OBJECT')
    return center, top, bottom


def cloth_weights(p, center, top, bottom):
    """Peso do ponto nos ossos de roupa: mistura 2 correntes vizinhas e 2 níveis."""
    a = (math.atan2(p.x - center.x, -(p.y - center.y)) % math.tau) / (math.tau / CHAINS)
    u = max(0.0, min(LINKS - 1.0, (top - p.z) / (top - bottom) * LINKS - 0.5))
    c, j = int(a), int(u)
    result = {}
    for chain, wa in ((c % CHAINS, 1 - (a - c)), ((c + 1) % CHAINS, a - c)):
        for level, wl in ((j, 1 - (u - j)), (min(j + 1, LINKS - 1), u - j)):
            name = f'Roupa_{chain:02}_{level}'
            result[name] = result.get(name, 0) + wa * wl
    return result


def thigh_blend(arm, p, height, hips, thighs):
    """Sem ossos de roupa: o tecido segue o quadril e parte do giro das coxas."""
    hip_z = sum(arm.data.bones[t].head_local.z for t in thighs) / len(thighs)
    left, right = sorted(thighs, key=lambda t: -arm.data.bones[t].head_local.x)
    half = max(abs(arm.data.bones[t].head_local.x) for t in thighs) * 1.5
    follow = 0.55 * clamp((hip_z - p.z) / (height * 0.15))
    s = clamp((p.x + half) / (2 * half))
    s = s * s * (3 - 2 * s)  # transição suave entre as duas pernas
    return {hips: 1 - follow, left: follow * s, right: follow * (1 - s)}


def split_weights(arm, mesh, verts, links, segments, height, hang_info, cloth, hips, thighs):
    """Corpo: perde peso de ossos distantes. Tecido pendurado: passa para os ossos de roupa."""
    groups = {g.index: g.name for g in mesh.vertex_groups}
    old = [{groups[g.group]: g.weight for g in v.groups if groups[g.group] in segments} for v in mesh.data.vertices]
    deltas = []
    for i, p in enumerate(verts):
        hang, dist = hang_info[i]
        near = min(dist, key=dist.get)
        limit = dist[near] * 2 + height * 0.04
        body = {b: w * clamp(1 - (dist[b] - limit) / (height * 0.03)) for b, w in old[i].items()}
        if hang == 0 and hips in body and near != hips and p.z < sum(arm.data.bones[t].head_local.z for t in thighs) / len(thighs) + height * 0.008:
            hip_z = sum(arm.data.bones[t].head_local.z for t in thighs) / len(thighs) + height * 0.008
            body[hips] *= clamp(1 - (hip_z - p.z) / (height * 0.02))
        total = sum(body.values())
        new = {b: w / total for b, w in body.items()} if total > 1e-4 else {near: 1.0}
        if hang > 0:
            target = cloth_weights(p, *cloth) if cloth else thigh_blend(arm, p, height, hips, thighs)
            base = {hips: 1.0} if cloth and hang > 0.1 else new
            new = {b: (1 - hang) * base.get(b, 0) + hang * target.get(b, 0) for b in set(base) | set(target)}
        total = sum(old[i].values()) or 1
        deltas.append({b: new.get(b, 0) - old[i].get(b, 0) / total for b in set(new) | set(old[i])})

    for _ in range(4):  # suaviza a correção (não os pesos originais): degrau de peso rasga a malha
        previous = deltas
        deltas = []
        for i, d in enumerate(previous):
            near_by = [previous[j] for j in links[i]]
            keys = set(d).union(*near_by)
            deltas.append({b: (d.get(b, 0) + sum(n.get(b, 0) for n in near_by) / len(near_by)) / 2 for b in keys}
                          if near_by else d)

    changed = 0
    for i, d in enumerate(deltas):
        total = sum(old[i].values()) or 1
        new = {b: max(0.0, old[i].get(b, 0) / total + d.get(b, 0)) for b in set(d) | set(old[i])}
        norm = sum(new.values())
        if norm < 1e-4:
            continue
        if any(abs(w) > 0.02 for w in d.values()):
            changed += 1
        for b in old[i]:
            mesh.vertex_groups[b].remove([i])
        for b, w in new.items():
            w /= norm
            if w > 1e-4:
                (mesh.vertex_groups.get(b) or mesh.vertex_groups.new(name=b)).add([i], w, 'REPLACE')
    return changed


HIPS_RE = r'(.*:)?(hips|pelvis|quadril)'
THIGH_RE = r'(.*:)?(upperleg|upleg|thigh|coxa)([._]?[lr])?|(.*:)?(left|right)_?(upperleg|upleg|thigh)'


def leg_bones(arm, hips=None, thighs=None):
    """Quadril e as 2 coxas pelo nome (ou os informados na spec)."""
    def find(pattern, given):
        names = given or [b.name for b in arm.data.bones if re.fullmatch(pattern, b.name, re.I)]
        missing = [n for n in names if n not in arm.data.bones]
        if missing:
            sys.exit(f"ERRO: ossos não existem: {missing}")
        return names
    return find(HIPS_RE, [hips] if hips else None), find(THIGH_RE, thighs)


def anatomic_thighs(arm, mesh, height, hips, thighs):
    """Peso quadril<->coxa pela anatomia: a coxa inteira gira a partir da articulação (frente mais cedo,
    glúteo um pouco depois), não importa o peso do arquivo, o material ou a roupa justa por cima.
    shortcut: supõe personagem olhando -Y, em pé, 2 pernas; criatura precisa de outra regra."""
    def ease(x):
        x = clamp(x)
        return x * x * (3 - 2 * x)

    names = {g.index: g.name for g in mesh.vertex_groups}
    chains = []
    for t in thighs:
        bone = arm.data.bones[t]
        knee = next((c for c in bone.children if not re.search('twist', c.name, re.I)), None)
        axis = (knee.head_local if knee else bone.tail_local) - bone.head_local
        own = [t] + [c.name for c in bone.children if re.search('twist', c.name, re.I)]
        chains.append((own, bone.head_local.copy(), axis))
    center = (chains[0][1].x + chains[1][1].x) / 2
    half = abs(chains[0][1].x - chains[1][1].x) / 2
    pool_names = {hips, *chains[0][0], *chains[1][0]}
    spine = spine_bone(arm, hips, thighs)
    joint = (chains[0][1].z + chains[1][1].z) / 2
    tree = BVHTree.FromPolygons([v.co for v in mesh.data.vertices], [list(p.vertices) for p in mesh.data.polygons])

    old, delta, free = [], [], []
    for v in mesh.data.vertices:
        w = {names[g.group]: g.weight for g in v.groups if names[g.group] in arm.data.bones}
        total = sum(w.values()) or 1
        w = {b: x / total for b, x in w.items()}
        cloth = [b for b in w if b.startswith('Roupa_')]
        old.append(w)
        delta.append({})
        free.append(sum(w[b] for b in cloth) <= 0.5)  # tecido solto continua solto
        original = w
        if spine and w.get(spine.name) and spine.head_local.z > joint:
            # a coluna não manda na carne abaixo da articulação do quadril: passa para a pelve, em degradê
            give = w[spine.name] * ease((spine.head_local.z - v.co.z) / (spine.head_local.z - joint))
            w = {**w, spine.name: w[spine.name] - give, hips: w.get(hips, 0) + give}
        pool = sum(w.get(b, 0) for b in pool_names) + sum(w[b] for b in cloth)
        if not free[-1] or pool < 0.5:
            continue
        p = v.co
        own, head, axis = min(chains, key=lambda c: (p - closest(p, c[1], c[1] + c[2])).length)
        t = (p - head).dot(axis) / axis.length_squared
        foot = head + axis * clamp(t)
        dist = (p - foot).length
        if not -0.15 < t < 0.9 or dist > height * 0.09:
            continue
        # só a superfície do próprio membro (e o que está colado nela): camada por cima de um vão é roupa
        if dist > height * 0.012 and tree.ray_cast(foot, (p - foot) / dist, dist - height * 0.012)[0] is not None:
            continue
        radial = p - (head + axis * t)
        back = max(0.0, radial.normalized().y)
        start, end = -0.12 + 0.07 * back, 0.14 + 0.11 * back
        share = ease((t - start) / (end - start))
        middle = ease(abs(p.x - center) / (0.35 * half))  # o meio da pelve não pertence a nenhuma perna
        share *= middle + (1 - middle) * clamp((t - 0.2) / 0.2)
        strength = clamp((0.9 - t) / 0.2) * clamp((t + 0.15) / 0.05)  # emenda com o peso original nas pontas
        new = {b: x for b, x in w.items() if b not in pool_names and b not in cloth}
        new[hips] = pool * (1 - share)
        mine = sum(w.get(b, 0) for b in own)
        for b in own:
            ratio = w.get(b, 0) / mine if mine > 0.05 else float(b == own[0])
            new[b] = pool * share * ratio
        delta[-1] = {b: (new.get(b, 0) - original.get(b, 0)) * strength for b in set(new) | set(original)}

    links = [[] for _ in old]
    for e in mesh.data.edges:
        a, b = e.vertices
        links[a].append(b)
        links[b].append(a)
    for _ in range(2):  # sem degrau na borda do que foi alterado
        previous = delta
        delta = []
        for i, d in enumerate(previous):
            near = [previous[j] for j in links[i]]
            if not free[i] or not near:
                delta.append(d)
                continue
            delta.append({b: (d.get(b, 0) + sum(n.get(b, 0) for n in near) / len(near)) / 2
                          for b in set(d).union(*near)})

    # peça pequena ou fina e solta da malha (fivela, argola, tira) é rígida: peso único, senão ela rasga
    root = list(range(len(old)))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    seen = {}
    for v in mesh.data.vertices:  # costura de UV/normal duplica o vértice: une por posição
        root[find(v.index)] = find(seen.setdefault(tuple(round(c, 5) for c in v.co), v.index))
    for e in mesh.data.edges:
        root[find(e.vertices[0])] = find(e.vertices[1])
    islands = {}
    for i in range(len(old)):
        islands.setdefault(find(i), []).append(i)
    thigh_names = {*chains[0][0], *chains[1][0]}
    for ids in islands.values():
        size = sorted(max(mesh.data.vertices[i].co[k] for i in ids) - min(mesh.data.vertices[i].co[k] for i in ids)
                      for k in range(3))
        if size[2] > height * 0.1 or size[1] > height * 0.02 or sum(free[i] for i in ids) < len(ids) * 0.8:
            continue
        mean = {}
        for i in ids:
            for b in set(old[i]) | set(delta[i]):
                mean[b] = mean.get(b, 0) + (old[i].get(b, 0) + delta[i].get(b, 0)) / len(ids)
        if sum(mean.get(b, 0) for b in thigh_names) > 0.05:
            mean = dict(sorted(mean.items(), key=lambda x: -x[1])[:4])
            norm = sum(mean.values())
            mean = {b: x / norm for b, x in mean.items()}
            for i in ids:
                free[i] = True
                delta[i] = {b: mean.get(b, 0) - old[i].get(b, 0) for b in set(mean) | set(old[i])}

    changed = 0
    for i, d in enumerate(delta):
        if not any(abs(x) > 0.02 for x in d.values()):
            continue
        new = {b: max(0.0, old[i].get(b, 0) + d.get(b, 0)) for b in set(d) | set(old[i])}
        keep = sorted((x for x in new.items() if x[1] > 1e-4), key=lambda x: -x[1])[:4]  # Unity: 4 ossos
        norm = sum(x for _, x in keep)
        if norm < 1e-4:
            continue
        for b in old[i]:
            mesh.vertex_groups[b].remove([i])
        for b, x in keep:
            (mesh.vertex_groups.get(b) or mesh.vertex_groups.new(name=b)).add([i], x / norm, 'REPLACE')
        changed += 1
    return changed


def body_bmesh(meshes):
    """Só o corpo (sem roupa solta nem cabelo, quando o split já separou), soldado, no mundo."""
    bm = bmesh.new()
    for o in meshes:
        one = bmesh.new()
        one.from_mesh(o.data)
        layer = one.verts.layers.int.get('parte')
        if layer:
            bmesh.ops.delete(one, geom=[v for v in one.verts if v[layer]], context='VERTS')
        one.transform(o.matrix_world)
        temp = bpy.data.meshes.new('corte')
        one.to_mesh(temp)
        one.free()
        bm.from_mesh(temp)
        bpy.data.meshes.remove(temp)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return bm


def slice_loops(bm, z):
    """Contornos (pontos) do corte horizontal na altura z."""
    work = bm.copy()
    cut = bmesh.ops.bisect_plane(work, geom=work.verts[:] + work.edges[:] + work.faces[:],
                                 plane_co=(0, 0, z), plane_no=(0, 0, 1))['geom_cut']
    links = {}
    for e in cut:
        if isinstance(e, bmesh.types.BMEdge):
            a, b = e.verts
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)
    seen, loops = set(), []
    for v in links:
        if v in seen:
            continue
        stack, points = [v], []
        seen.add(v)
        while stack:
            x = stack.pop()
            points.append(x.co[:])
            for y in links[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        loops.append(np.array(points))
    work.free()
    return loops


def next_bone(bone):
    return next((c for c in bone.children if not re.search('twist', c.name, re.I)), None)


def spine_bone(arm, hips, thighs):
    up = [c for c in arm.data.bones[hips].children if c.name not in thighs and not re.search('roupa|twist', c.name, re.I)]
    return max(up, key=lambda b: b.head_local.z, default=None)


def pelvis_estimate(arm, meshes, thighs):
    """Onde a articulação do quadril deveria estar, pela malha do corpo e pelo esqueleto. Não muda nada.
    Pistas independentes: virilha (onde as pernas se juntam), largura máxima do quadril e proporção
    fêmur/tíbia. shortcut: humanoide em pé, olhando -Y; saia fechada na própria malha do corpo = sem pista."""
    world = arm.matrix_world
    bones = [arm.data.bones[t] for t in thighs]
    knees = [next_bone(b) for b in bones]
    ankles = [k and next_bone(k) for k in knees]
    if not all(ankles):
        return None
    lo, hi = bounds(bpy.context.scene)
    height = hi.z - lo.z
    heads = [world @ b.head_local for b in bones]
    joint = sum(h.z for h in heads) / 2
    knee = sum((world @ k.head_local).z for k in knees) / 2
    ankle = sum((world @ a.head_local).z for a in ankles) / 2
    cx, half = (heads[0].x + heads[1].x) / 2, abs(heads[0].x - heads[1].x) / 2
    step = height * 0.005
    bm = body_bmesh(meshes)

    def central(z):
        return [p for p in slice_loops(bm, z) if np.abs(p[:, 0] - cx).min() < half and np.ptp(p[:, 1]) > height * 0.02]

    cues = {'proporcao_femur': knee + 1.2 * (knee - ankle)}
    crotch, apart = None, False
    for z in np.arange(knee + 0.4 * (joint - knee), joint + height * 0.2, step):
        loops = central(z)
        if not loops:
            continue
        crossing = any(p[:, 0].min() < cx - height * 0.004 and p[:, 0].max() > cx + height * 0.004 for p in loops)
        if not crossing:
            apart = True
        else:
            crotch = float(z - step / 2) if apart else None  # junto desde baixo (saia): não dá para saber
            break
    if crotch is not None:
        cues['virilha'] = crotch + height * 0.03
        zs = np.arange(crotch - height * 0.02, crotch + height * 0.08, step)
        widths = [max((float(np.abs(p[:, 0] - cx).max()) for p in central(z)), default=0) for z in zs]
        best = [i for i, w in enumerate(widths) if w > max(widths) * 0.995]
        if best and 0 < best[0] and best[-1] < len(zs) - 1:
            cues['largura_quadril'] = float(np.mean(zs[best]))
    bm.free()
    estimate = float(np.median(list(cues.values())))
    agree = [k for k, v in cues.items() if abs(v - estimate) <= height * 0.02]
    return {'altura': height, 'articulacao': joint, 'virilha': crotch, 'joelho': knee, 'estimado': estimate,
            'pistas': {k: round(float(v), 4) for k, v in cues.items()}, 'concordam': agree,
            'confianca': 'baixa' if crotch is None else {3: 'alta', 2: 'media'}.get(len(agree), 'baixa'),
            # só é inválido o que é impossível: cabeça do fêmur abaixo de onde as pernas se juntam
            'invalido': bool(crotch is not None and joint < crotch - height * 0.005)}


def anatomy_warning(arm, meshes, model, unsure=False):
    """Texto quando a articulação do quadril está num lugar impossível (coxa dobra no meio); senão None.
    unsure: também avisa quando não deu para conferir."""
    hips, thighs = leg_bones(arm)
    if len(hips) != 1 or len(thighs) != 2:
        return None
    info = pelvis_estimate(arm, meshes, thighs)
    if info and info['invalido']:
        return (f"anatomia: articulação do quadril (z {info['articulacao']:.3f}) abaixo da virilha ({info['virilha']:.3f}), "
                f"a coxa vai dobrar no meio -> não ajuste pose nem peso: rode compile.py -- \"{model}\" coxas NOVO_NOME "
                f"e use o novo modelo (estimado z {info['estimado']:.3f}, confiança {info['confianca']})")
    if unsure and info and info['virilha'] is None:
        return 'anatomia: não deu para conferir o quadril (roupa junto das pernas); rode o split antes de animar'
    return None


def fix_pivots(arm, meshes, hips, thighs, z=None):
    """Sobe a articulação das coxas (e o pivô da pelve) quando o rig a pôs num lugar impossível.
    Joelhos, pés, malha e proporções não mudam. `z` força a altura (ajuste manual). Devolve se mudou."""
    info = pelvis_estimate(arm, meshes, thighs)
    if not info:
        print('AVISO anatomia: sem joelho/pé nas coxas; articulações do rig mantidas')
        return False
    height, joint = info['altura'], info['articulacao']
    sure = info['invalido'] and info['confianca'] != 'baixa' and info['estimado'] - joint > height * 0.02
    target = z if z is not None else info['estimado'] if sure else None
    spine = spine_bone(arm, hips, thighs)
    spine_z = (arm.matrix_world @ spine.head_local).z if spine else None
    if target is not None and spine and target >= spine_z - height * 0.005:
        print(f'AVISO anatomia: quadril em z {target:.3f} passaria da coluna ({spine_z:.3f}); nada movido')
        target = None
    stored = json.loads(arm.data.get('anatomy', 'null'))
    head = arm.matrix_world @ arm.data.bones[hips].head_local
    info['original'] = stored['original'] if stored else {
        'pelve': list(head), 'coxas': {t: list(arm.matrix_world @ arm.data.bones[t].head_local) for t in thighs}}
    info['aplicado'] = target is not None
    if target is not None:
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode='EDIT')
        back = arm.matrix_world.inverted()

        def raise_head(bone, to):
            point = arm.matrix_world @ bone.head
            point.z = to
            bone.use_connect = False
            bone.head = back @ point

        edit = arm.data.edit_bones
        for t in thighs:
            for bone in [edit[t]] + [c for c in edit[t].children if re.search('twist', c.name, re.I)]:
                raise_head(bone, target)
        # raízes do pano acompanham a junta: abaixo dela, a cápsula da coxa as engole e o tecido salta à frente da perna
        for bone in edit:
            if re.fullmatch(r'Roupa_\d+_0', bone.name):
                raise_head(bone, target)
        pelvis = edit[hips]
        if (arm.matrix_world @ pelvis.head).z < target:
            new = target + height * 0.01 if not spine else min(target + height * 0.01, (target + spine_z) / 2)
            tail = arm.matrix_world @ pelvis.tail
            raise_head(pelvis, new)
            if tail.z <= new + height * 0.005:
                tail.z = max(spine_z or 0, new + height * 0.01)
                pelvis.tail = back @ tail
        bpy.ops.object.mode_set(mode='OBJECT')
        info['articulacao'] = target
        info['invalido'] = bool(info['virilha'] is not None and target < info['virilha'] - height * 0.005)
        print(f"OK anatomia: articulação do quadril z {joint:.3f} -> {target:.3f} (virilha {info['virilha']}, "
              f"confiança {info['confianca'] if z is None else 'manual'})")
    elif info['invalido']:
        print(f"AVISO anatomia: quadril (z {joint:.3f}) abaixo da virilha, mas confiança {info['confianca']}; "
              f"nada movido (estimado {info['estimado']:.3f})")
    arm.data['anatomy'] = json.dumps(info)
    return target is not None


def anatomy_report(arm, meshes, info, limits):
    """Camada semântica: regiões anatômicas (não materiais nem roupas) com osso, pivô, hierarquia e malha."""
    hips, thighs = leg_bones(arm)
    if len(hips) != 1 or len(thighs) != 2:
        return None
    hips = hips[0]
    world = arm.matrix_world
    at = lambda b: [round(c, 4) for c in world @ b.head_local]
    influence = {}
    for o in meshes:
        names = [g.name for g in o.vertex_groups]
        for v in o.data.vertices:
            if v.groups:
                top = names[max(v.groups, key=lambda g: g.weight).group]
                influence.setdefault(top, []).append((o.matrix_world @ v.co).z)
    spine = spine_bone(arm, hips, thighs)
    chosen = {'pelve': arm.data.bones[hips]}
    if spine:
        chosen['abdomen'] = spine
    left = max(thighs, key=lambda t: arm.data.bones[t].head_local.x)
    for t in thighs:
        side = 'e' if t == left else 'd'
        bone = arm.data.bones[t]
        knee = next_bone(bone)
        chosen[f'coxa_{side}'] = bone
        if knee:
            chosen[f'canela_{side}'] = knee
            if next_bone(knee):
                chosen[f'pe_{side}'] = next_bone(knee)
    confidence = info['confianca'] if info else 'não verificada'
    regions = {}
    for key, bone in chosen.items():
        tip = next_bone(bone) if key.startswith(('coxa', 'canela')) else None
        end = world @ (tip.head_local if tip else bone.tail_local)
        zs = influence.get(bone.name, [])
        regions[key] = {
            'osso': bone.name, 'pivo': at(bone), 'ponta': [round(c, 4) for c in end],
            'eixo': [round(c, 3) for c in (end - world @ bone.head_local).normalized()],
            'comprimento': round((end - world @ bone.head_local).length, 4),
            'pai': bone.parent.name if bone.parent else None,
            'filhos': [c.name for c in bone.children if not c.name.startswith('Roupa_')],
            'limite_graus': limits.get(bone.name),
            'malha': {'vertices': len(zs), 'z': [round(min(zs), 3), round(max(zs), 3)] if zs else None},
            'confianca': confidence if key == 'pelve' or key.startswith('coxa') else 'do rig'}
    # pontos anatômicos: a articulação é o pivô do osso que começa nela
    for side in 'ed':
        for key, region in (('quadril', 'coxa'), ('joelho', 'canela')):
            if f'{region}_{side}' in regions:
                source = regions[f'{region}_{side}']
                regions[f'{key}_{side}'] = {'osso': source['osso'], 'pivo': source['pivo'], 'confianca': source['confianca']}
    if spine:
        regions['cintura'] = {'osso': spine.name, 'pivo': at(spine), 'confianca': 'do rig'}

    problems = []
    pelvis = arm.data.bones[hips]
    for b in [arm.data.bones[t] for t in thighs] + ([spine] if spine else []):
        if b.parent != pelvis:
            problems.append(f'{b.name} não é filho direto da pelve ({hips})')
    for t in thighs:
        knee = next_bone(arm.data.bones[t])
        if not knee or not next_bone(knee):
            problems.append(f'{t}: falta cadeia coxa->canela->pé')
        if (pelvis.head_local - arm.data.bones[t].head_local).length < (info['altura'] if info else 1) * 0.005:
            problems.append(f'pivô da pelve confundido com o da coxa {t}')
    pz = regions['pelve']['pivo'][2]
    if info and (pz < info['articulacao'] - 0.001 or (spine and pz >= at(spine)[2])):
        problems.append('pivô da pelve fora da faixa articulação..coluna')
    if info and info['invalido']:
        problems.append('articulação do quadril abaixo da virilha (anatomicamente impossível)')
    if confidence == 'baixa':
        problems.append('pelve não identificada com confiança: articulações do rig não verificadas')
    heads = [regions['coxa_e']['pivo'], regions['coxa_d']['pivo']]
    return {'regioes': regions, 'avisos': problems, 'estimativa': info,
            'original': info.get('original') if info else None,
            'pelve': {'centro': [round((heads[0][0] + heads[1][0]) / 2, 4), heads[0][1], pz],
                      'largura_articulacoes': round(abs(heads[0][0] - heads[1][0]), 4),
                      'altura': round(at(spine)[2] - info['virilha'], 4) if spine and info and info['virilha'] else None,
                      'conexao_coluna': at(spine) if spine else None}}


def anatomy_file(path):
    """`x.blend anatomia`: grava x.blend.anatomia.json (consulta; não muda o modelo)."""
    sc, arm = load(path)
    meshes = [o for o in sc.objects if o.type == 'MESH']
    hips, thighs = leg_bones(arm)
    if len(hips) != 1 or len(thighs) != 2:
        sys.exit("ERRO: quadril/coxas não identificados pelo nome")
    info = pelvis_estimate(arm, meshes, thighs)
    stored = json.loads(arm.data.get('anatomy', 'null'))
    if info and stored:
        info['original'] = stored['original']
    try:
        with open(path + '.limites.json', encoding='utf-8') as f:
            limits = json.load(f)['limits']
    except OSError:
        limits = {}
    with open(path + '.anatomia.json', 'w', encoding='utf-8') as f:
        json.dump(anatomy_report(arm, meshes, info, limits), f, ensure_ascii=False, indent=1)
    print(f"OK {path}.anatomia.json")


def fix_thighs(path, name, z=None):
    """`x.blend coxas novo_nome [z]`: corrige articulação (se impossível, ou na altura z) e pesos, numa cópia."""
    out = os.path.join(ROOT, 'models', check_name(name) + '.blend')
    sc, arm = load(path)
    if os.path.abspath(out) == os.path.abspath(path):
        sys.exit("ERRO: use outro nome; o original não é sobrescrito")
    hips, thighs = leg_bones(arm)
    if len(hips) != 1 or len(thighs) != 2:
        sys.exit("ERRO: quadril/coxas não identificados pelo nome")
    lo, hi = bounds(sc)
    meshes = [o for o in sc.objects if o.type == 'MESH']
    fix_pivots(arm, meshes, hips[0], thighs, z)
    changed = sum(anatomic_thighs(arm, o, hi.z - lo.z, hips[0], thighs) for o in meshes)
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print(f"OK {out}: quadril/coxa refeitos em {changed} vértices")


def smooth_armpits(arm, mesh, height):
    """Alarga a divisão de peso braço/tronco na axila, onde o degradê curto estica."""
    me, names = mesh.data, [g.name for g in mesh.vertex_groups]
    part = [d.value for d in me.attributes['parte'].data]
    co = [v.co for v in me.vertices]
    W = np.zeros((len(co), len(names)))
    for v in me.vertices:
        for g in v.groups:
            W[v.index, g.group] = g.weight
    cloth = W[:, [i for i, n in enumerate(names) if n.startswith('Roupa_')]].sum(1)
    tree = KDTree(len(co))
    for i, c in enumerate(co):
        tree.insert(c, i)
    tree.balance()
    # valores conferidos no modelo de referência (altura 1,0), escalados pela altura
    radius, blend, iters = 0.074 * height, 0.0127 * height, 10
    changed = set()
    for side in 'LR':
        upper = f'UpperArm.{side}'
        arm_ids = [names.index(n) for n in (upper, f'UpperArmTwist.{side}') if n in names]
        torso = [names.index(n) for n in (f'Shoulder.{side}', 'UpperChest', 'Chest') if n in names]
        if upper not in arm.data.bones or not arm_ids or not torso:
            print(f"AVISO axila {side}: faltam ossos {upper}/Shoulder/Chest; não suavizada")
            continue
        a, total = W[:, arm_ids].sum(1), W[:, arm_ids + torso].sum(1)
        ok = (total > 0.2) & (cloth < 0.01)
        head = arm.data.bones[upper].head_local
        region = [(i, d) for _, i, d in tree.find_range(head, radius) if ok[i]]
        near = {i: [j for _, j, _ in tree.find_range(co[i], blend) if ok[j]] for i, _ in region}
        share = np.where(total > 1e-6, a / np.maximum(total, 1e-6), 0)
        soft = share.copy()
        for _ in range(iters):
            soft = soft.copy()
            soft[[i for i, _ in region]] = [soft[near[i]].mean() for i, _ in region]
        for i, d in region:
            v = share[i] + (soft[i] - share[i]) * min(1.0, (radius - d) / (radius * 0.3))
            for ids, target in ((arm_ids, total[i] * v), (torso, total[i] * (1 - v))):
                now = W[i, ids].sum()
                if now > 1e-6:
                    W[i, ids] *= target / now
                else:
                    W[i, ids[0]] = target
            whole = W[i].sum()
            W[i, np.argsort(W[i])[:-4]] = 0  # Unity: no máximo 4 ossos por vértice
            W[i] *= whole / W[i].sum()
            changed.add(i)
    for i in changed:
        had = {g.group for g in me.vertices[i].groups}
        for k, group in enumerate(mesh.vertex_groups):
            if W[i, k] > 1e-5:
                group.add([i], float(W[i, k]), 'REPLACE')
            elif k in had:
                group.remove([i])
    return len(changed)


def split(spec_path):
    spec = json.load(open(spec_path, encoding='utf-8'))
    name = check_name(spec['name'])
    path = os.path.join(ROOT, 'models', name + '.blend')
    if os.path.exists(path) and not spec.get('overwrite'):
        sys.exit(f"ERRO: {path} já existe; use outro name ou \"overwrite\": true")
    sc, arm = load(spec['model'])
    if any(b.name.startswith('Roupa_') for b in arm.data.bones):
        sys.exit("ERRO: modelo já separado; use o modelo original")
    meshes = [o for o in sc.objects if o.type == 'MESH']
    for o in [arm, *meshes]:
        if any(abs(o.matrix_world[i][j] - (i == j)) > 1e-3 for i in range(4) for j in range(4)):
            sys.exit(f"ERRO: {o.name} com posição/rotação/escala; aplique o transform na cópia em models/")
    lo, hi = bounds(sc)
    height = hi.z - lo.z
    def bone_segments():
        return {b.name: [(b.head_local.copy(), c.head_local.copy()) for c in b.children
                             if (c.head_local - b.head_local).length > 1e-4]
                    or [(b.head_local.copy(), b.tail_local.copy())]
                    for b in arm.data.bones if b.use_deform}
    segments = bone_segments()

    hips, thighs = leg_bones(arm, spec.get('hips'), spec.get('thighs'))

    known = len(hips) == 1 and len(thighs) == 2
    if not known:
        print("AVISO quadril/coxas não identificados (use \"hips\" e \"thighs\"); pesos não alterados")
    use_bones = spec.get('cloth_bones', True)
    totals, fused, changed = [0, 0, 0], 0, 0
    work, radius = [], {}
    for mesh in meshes:
        verts = [v.co.copy() for v in mesh.data.vertices]
        polys = [list(p.vertices) for p in mesh.data.polygons]
        links = [set() for _ in verts]
        for e in mesh.data.edges:
            a, b = e.vertices
            links[a].add(b)
            links[b].add(a)
        part, found = classify(arm, verts, polys, links, segments, height)
        radius = radius or found
        for fix in spec.get('fixes', []):  # correções da IA/usuário: por caixa e/ou material
            wanted = {'solid': 'corpo', 'light': 'roupa'}.get(fix['part'], fix['part'])
            if wanted not in PARTS:
                sys.exit(f"ERRO: part deve ser um de {PARTS}")
            ids = set(range(len(verts)))
            if 'material' in fix:
                ids = {v for p in mesh.data.polygons
                       if mesh.data.materials[p.material_index].name == fix['material'] for v in p.vertices}
            if 'min' in fix:
                ids = {i for i in ids if all(fix['min'][k] <= verts[i][k] <= fix['max'][k] for k in range(3))}
            for i in ids:
                part[i] = PARTS.index(wanted)
        mesh.data.attributes.new('parte', 'INT', 'POINT').data.foreach_set('value', part)
        for k in range(3):
            totals[k] += part.count(k)
        fused += sum(1 for p in polys if {part[i] for i in p} >= {0, 1})
        if known:
            work.append((mesh, verts, links, part))

    if known:
        # a articulação é corrigida antes de qualquer peso ou osso de roupa depender dela (precisa de 'parte')
        if spec.get('thigh_fix', True) and fix_pivots(arm, meshes, hips[0], thighs):
            segments = bone_segments()
        work = [(mesh, verts, links, hanging(arm, verts, part, links, segments, radius, height, hips[0], thighs, use_bones))
                for mesh, verts, links, part in work]

    cloth, bones = None, 0
    points = [p for _, verts, _, info in work for p, (hang, _) in zip(verts, info) if hang > 0.3]
    if use_bones and len(points) > 100:  # pouco tecido solto: não vale criar ossos
        cloth = add_cloth_bones(arm, points, hips[0], thighs)
        bones = CHAINS * LINKS
        legs = []  # cápsulas de colisão: (osso de início, osso de fim, raio)
        for t in thighs:
            chain = [arm.data.bones[t]]
            while len(chain) < 3:
                chain.append(next(c for c in chain[-1].children if not re.search('twist', c.name, re.I)))
            legs += [(a.name, b.name, radius[a.name] + height * (0.020 if i == 0 else 0.012))
                     for i, (a, b) in enumerate(zip(chain, chain[1:]))]
        arm.data['cloth'] = json.dumps({'hips': hips[0], 'legs': legs, 'height': height})
    for mesh, verts, links, info in work:
        changed += split_weights(arm, mesh, verts, links, segments, height, info, cloth, hips[0], thighs)
    if known and spec.get('thigh_fix', True):
        print(f"OK quadril/coxa pela anatomia em {sum(anatomic_thighs(arm, m, height, hips[0], thighs) for m in meshes)} vértices")
    if spec.get('smooth_armpits'):  # depois dos pesos de roupa, para não misturar tecido
        print(f"OK axilas suavizadas em {sum(smooth_armpits(arm, m, height) for m in meshes)} vértices")

    try:
        bpy.ops.file.pack_all()
    except RuntimeError as e:
        print(f"AVISO texturas não empacotadas: {e}")
    bpy.ops.wm.save_as_mainfile(filepath=path)

    # fotos: tudo colorido por parte, depois só o corpo (o que fica escondido sob a roupa)
    out = os.path.join(ROOT, 'out', '_split')
    os.makedirs(out, exist_ok=True)
    mats = []
    for label, color in zip(PARTS, COLORS):
        m = bpy.data.materials.new(label)
        m.diffuse_color = color
        mats.append(m)
    for mesh in meshes:
        part = [d.value for d in mesh.data.attributes['parte'].data]
        mesh.data.materials.clear()
        for m in mats:
            mesh.data.materials.append(m)
        for p in mesh.data.polygons:
            ks = [part[i] for i in p.vertices]
            p.material_index = max(set(ks), key=ks.count)
    arm.hide_render = True
    sc.display.shading.color_type = 'MATERIAL'
    photos(sc, [sc.frame_current], os.path.join(out, name + '.png'), 600)
    for mesh in meshes:
        bm = bmesh.new()
        bm.from_mesh(mesh.data)
        bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.material_index != 0], context='FACES')
        bm.to_mesh(mesh.data)
        bm.free()
    photos(sc, [sc.frame_current], os.path.join(out, name + '_corpo.png'), 600)
    print(f"OK {path}: " + ", ".join(f"{n} {t}" for n, t in zip(PARTS, totals))
          + f" vértices; pesos mudados em {changed}; {fused} faces ligam corpo e roupa; {bones} ossos de roupa")
    print(f"FOTOS {out}\\{name}.png (laranja corpo, azul roupa, amarelo cabelo) e {name}_corpo.png "
          f"(de cima p/ baixo: frente, direita, costas, esquerda; cada foto mostra {max(hi - lo) * 1.25:.3f} unidades)")


arg = sys.argv[sys.argv.index('--') + 1]
if arg.lower().endswith('.split.json'):
    split(os.path.abspath(arg))
elif arg.lower().endswith('.rig.json'):
    rig(os.path.abspath(arg))
elif arg.lower().endswith('.json'):
    rest = sys.argv[sys.argv.index('--') + 2:]
    if rest == ['rapido']:
        build(os.path.abspath(arg), quick=True)
    else:
        build(os.path.abspath(arg), tuple(int(v) for v in rest[0].split(':')) if rest else None)
elif sys.argv[sys.argv.index('--') + 2:][:1] == ['coxas']:
    rest = sys.argv[sys.argv.index('--') + 3:]
    fix_thighs(os.path.abspath(arg), rest[0], float(rest[1]) if len(rest) > 1 else None)
elif sys.argv[sys.argv.index('--') + 2:] == ['anatomia']:
    anatomy_file(os.path.abspath(arg))
elif sys.argv[sys.argv.index('--') + 2:] == ['calibrar']:
    calibrate(os.path.abspath(arg))
else:
    inspect(os.path.abspath(arg))
