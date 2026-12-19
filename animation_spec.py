"""Expand agent-friendly specs to the legacy Blender keys, and revise copies."""
import argparse
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
import re

CHANNELS = ("rot", "do", "move", "mover", "ik", "alvo")

# nomes do corpo -> ossos; "aliases" da spec tem prioridade
BODY = {"quadril": "Hips", "tronco": "Spine", "peito": "Chest", "pescoco": "Neck", "cabeca": "Head"}
for _word, _bone in (("ombro", "Shoulder"), ("braco", "UpperArm"), ("antebraco", "LowerArm"), ("mao", "Hand"),
                     ("coxa", "UpperLeg"), ("canela", "LowerLeg"), ("pe", "Foot"),
                     ("olho", "Eye"), ("palpebra", "Eyelid")):
    BODY.update({_word + "_e": _bone + ".L", _word + "_d": _bone + ".R"})

# para onde a ponta do osso vai (personagem olha -Y, esquerda dele é +X)
DIRECTIONS = {"cima": (0, 0, 1), "baixo": (0, 0, -1), "frente": (0, -1, 0), "tras": (0, 1, 0),
              "esquerda": (1, 0, 0), "direita": (-1, 0, 0)}


def semantic_rot(actions, direction, side):
    """{"cima": 55} -> [x, y, z] graus. direction: osso no repouso; side: x da cabeça do osso."""
    d, rot = tuple(direction), [0, 0, 0]
    main_axis = max(range(3), key=lambda i: abs(d[i]))
    for word, degrees in actions.items():
        if type(degrees) not in (int, float) or not isfinite(degrees):
            raise ValueError(f"{word}: graus precisa ser um número")
        if word == "torcer":  # espelhado: mesmo valor = mesmo gesto em _e e _d
            mirror = -1 if side < -1e-3 else 1
            rot[main_axis] += mirror * (degrees if d[main_axis] > 0 else -degrees)
            continue
        if word in ("fora", "dentro"):
            if abs(side) < 1e-3:
                raise ValueError(f"{word}: osso no centro do corpo; use esquerda/direita")
            out = 1 if side > 0 else -1
            w = (out if word == "fora" else -out, 0, 0)
        elif word in DIRECTIONS:
            w = DIRECTIONS[word]
        else:
            raise ValueError(f"direção desconhecida: {word!r} (use {', '.join(DIRECTIONS)}, fora, dentro, torcer)")
        cross = [d[(i + 1) % 3] * w[(i + 2) % 3] - d[(i + 2) % 3] * w[(i + 1) % 3] for i in range(3)]
        axis = max(range(3), key=lambda i: abs(cross[i]))
        if abs(cross[axis]) < 0.5 * sum(v * v for v in d) ** 0.5:
            raise ValueError(f"{word}: o osso já aponta nesse eixo no repouso; use outra direção")
        rot[axis] += degrees if cross[axis] > 0 else -degrees
    return rot


def frame_at(value, last):
    if type(value) is not int or not 1 <= value <= last:
        raise ValueError(f"frame {value!r} fora de 1..{last}")
    return value


def frame_of(item, fps, last):
    """Aceita "frame" (1..N) ou "t" em segundos."""
    if "t" not in item:
        return frame_at(item.get("frame"), last)
    t = item["t"]
    if "frame" in item or type(t) not in (int, float) or not isfinite(t) or t < 0:
        raise ValueError(f"use frame ou t (segundos >= 0), não os dois: {item!r}")
    return frame_at(round(t * fps) + 1, last)


EFFECTS = ("inverter", "branco", "pb")


def expand_events(events, fps, last):
    """-> [{"id", "start", "end", "efeito"?}] em quadros (inclusive)."""
    out, ids = [], set()
    for event in events:
        ident = event.get("id")
        if not isinstance(ident, str) or not ident or ident in ids:
            raise ValueError(f"id de evento inválido ou repetido: {ident!r}")
        ids.add(ident)
        if "dur" in event:
            dur = event["dur"]
            if type(dur) not in (int, float) or not isfinite(dur) or dur * fps < 0.95:
                raise ValueError(f"evento {ident}: dur {dur!r}s é menor que um quadro "
                                 f"({1000 / fps:.1f} ms a {fps} fps); aumente fps ou dur")
            start = frame_of(event, fps, last)
            end = frame_at(start + round(dur * fps) - 1, last)
        else:
            start = frame_at(event.get("start"), last)
            end = frame_at(event.get("end", start), last)
        if end < start:
            raise ValueError(f"evento {ident}: end antes de start")
        done = {"id": ident, "start": start, "end": end}
        if "efeito" in event:
            if event["efeito"] not in EFFECTS:
                raise ValueError(f"evento {ident}: efeito deve ser {', '.join(EFFECTS)}")
            done["efeito"] = event["efeito"]
        out.append(done)
    return out


def event_frames(events):
    """Quadros em que um salto é intencional (evento e 1 quadro de cada lado)."""
    return {f for e in events for f in range(e["start"] - 1, e["end"] + 2)}


def mark_expected(issues, events):
    quiet = event_frames(events)
    for issue in issues:
        if issue["code"] == "rotation_jump" and issue.get("frame") in quiet:
            issue.update(severity="expected", fix="salto dentro de um evento: intencional, não suavize")
    return issues


def load_profile(model):
    """Ossos salvos pelo compile.py; None se não há perfil ou o modelo mudou."""
    path = Path(__file__).resolve().parent / model
    profile = path.with_name(path.name + ".perfil.json")
    if not path.is_file() or not profile.is_file():
        return None
    data = json.loads(profile.read_text(encoding="utf-8"))
    return data["bones"] if data["mtime"] == path.stat().st_mtime else None


def load_limits(model):
    """-> (limites do --calibrar ou None, True se existem mas o modelo mudou)."""
    path = Path(__file__).resolve().parent / model
    file = path.with_name(path.name + ".limites.json")
    if not path.is_file() or not file.is_file():
        return None, False
    data = json.loads(file.read_text(encoding="utf-8"))
    fresh = data["mtime"] == path.stat().st_mtime
    return (data["limits"] if fresh else None), not fresh


def past_limits(limits, bone, rot):
    """rot [x, y, z] em graus (eixos do armature) -> [(direção, ângulo, grupo que estica, livre até)]."""
    # shortcut: projeta a rotação em cada eixo calibrado; com vários eixos juntos é aproximado
    out = []
    for word, data in limits.get(bone, {}).items():
        angle = sum(a * b for a, b in zip(rot, data["axis"]))
        out += [(word, round(angle), group, found["ok"]) for group, found in data["groups"].items()
                if angle > max(found["ok"], 1)]
    return out


def check_bones(spec, bones):
    """Confere nomes e direções de uma spec já expandida contra o perfil; -> [(frame, osso, rot de "rot"/"do")]."""
    names = {n.lower(): n for n in bones}
    aliases = {**BODY, **spec.get("aliases", {})}

    def real(name):
        found = names.get(aliases.get(name, name).lower())
        if not found:
            listed = ", ".join(n for n in bones if not n.startswith("Roupa_"))
            raise ValueError(f"osso '{name}' não existe. Ossos: {listed}")
        return found

    done = []
    for key in spec["keys"]:
        for channel in ("rot", "move", "ik"):
            for name, value in key.get(channel, {}).items():
                bone = real(name)
                if channel == "rot" and name not in key.get("ik", {}):  # com ik, é orientação absoluta da ponta
                    done.append((key["frame"], bone, value))
        for name, actions in key.get("do", {}).items():
            bone = bones[real(name)]
            try:
                done.append((key["frame"], real(name), semantic_rot(actions, bone["dir"], bone["x"])))
            except ValueError as exc:
                raise ValueError(f"frame {key['frame']}, {name}: {exc}")
    for name in spec.get("pole", {}):
        real(name)
    return done


def vector(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or not all(
        type(v) in (int, float) and isfinite(v) for v in value
    ):
        raise ValueError("alvo IK deve ter três coordenadas finitas")


def semantic_offset(words, side):
    """{"frente": 0.1, "cima": 0.02} -> [x, y, z] em unidades do armature."""
    off = [0, 0, 0]
    for word, amount in words.items():
        if type(amount) not in (int, float) or not isfinite(amount):
            raise ValueError(f"{word}: distância precisa ser um número")
        if word in ("fora", "dentro"):
            if not side:
                raise ValueError(f"{word}: só em osso de um lado (_e/_d)")
            w = (side if word == "fora" else -side, 0, 0)
        elif word in DIRECTIONS:
            w = DIRECTIONS[word]
        else:
            raise ValueError(f"direção desconhecida: {word!r}")
        off = [o + v * amount for o, v in zip(off, w)]
    return off


# juntas de um humanoide: centro + lado esquerdo (+X); o direito é espelhado
CENTER_POINTS = ("quadril", "pescoco", "cabeca", "topo_cabeca")
SIDE_POINTS = ("ombro_e", "cotovelo_e", "pulso_e", "ponta_mao_e", "coxa_e", "joelho_e", "tornozelo_e", "ponta_pe_e")


def humanoid_bones(points):
    """Juntas nomeadas -> lista "bones" da spec de rig, com os nomes que BODY usa."""
    missing = [n for n in CENTER_POINTS + SIDE_POINTS if n not in points]
    if missing:
        raise ValueError(f"faltam pontos: {', '.join(missing)}")
    for name in CENTER_POINTS + SIDE_POINTS:
        vector(points[name])
    p = {n: list(points[n]) for n in CENTER_POINTS + SIDE_POINTS}
    wrong = [n for n in SIDE_POINTS if p[n][0] <= 0]
    if wrong:
        raise ValueError(f"lado _e é +X: confira {', '.join(wrong)}")

    def mix(a, b, t):
        return [round(i + (j - i) * t, 5) for i, j in zip(a, b)]

    hips, neck = p["quadril"], p["pescoco"]
    spine, chest = mix(hips, neck, 0.3), mix(hips, neck, 0.62)
    clavicle = mix([0, *neck[1:]], p["ombro_e"], 0.2)
    clavicle[2] = p["ombro_e"][2]
    ball = mix(p["tornozelo_e"], p["ponta_pe_e"], 0.65)
    ball[2] = p["ponta_pe_e"][2]
    rows = (("Hips", None, hips, spine), ("Spine", "Hips", spine, chest), ("Chest", "Spine", chest, neck),
            ("Neck", "Chest", neck, p["cabeca"]), ("Head", "Neck", p["cabeca"], p["topo_cabeca"]),
            ("Shoulder.L", "Chest", clavicle, p["ombro_e"]),
            ("UpperArm.L", "Shoulder.L", p["ombro_e"], p["cotovelo_e"]),
            ("LowerArm.L", "UpperArm.L", p["cotovelo_e"], p["pulso_e"]),
            ("Hand.L", "LowerArm.L", p["pulso_e"], p["ponta_mao_e"]),
            ("UpperLeg.L", "Hips", p["coxa_e"], p["joelho_e"]),
            ("LowerLeg.L", "UpperLeg.L", p["joelho_e"], p["tornozelo_e"]),
            ("Foot.L", "LowerLeg.L", p["tornozelo_e"], ball),
            ("Toe.L", "Foot.L", ball, p["ponta_pe_e"]))
    return [{"name": n, "parent": parent, "head": head, "tail": tail} for n, parent, head, tail in rows]


def expand_spec(source):
    spec = deepcopy(source)
    last = spec.get("frames")
    if type(last) is not int or last < 1:
        raise ValueError("frames precisa ser um inteiro positivo")
    poses, keys, ids = spec.pop("poses", {}), [], set()
    fps = spec.get("fps", 30)
    if type(fps) is not int or fps < 1:
        raise ValueError("fps precisa ser um inteiro positivo")
    if "events" in spec:
        spec["events"] = expand_events(spec["events"], fps, last)
    holds = spec.pop("holds", [])
    for original in spec.get("keys", []):
        key = dict(original)
        if key.get("interp", "suave") not in ("suave", "linear", "segura"):
            raise ValueError(f"interp deve ser suave, linear ou segura: {key['interp']!r}")
        key["frame"] = frame_of(key, fps, last)
        key.pop("t", None)
        if "id" in key:
            ident = key["id"]
            if not isinstance(ident, str) or not ident or ident in ids:
                raise ValueError(f"id de key inválido ou repetido: {ident!r}")
            ids.add(ident)
        if "pose" in key:
            name = key.pop("pose")
            if not isinstance(name, str) or name not in poses:
                raise ValueError(f"pose desconhecida: {name!r}")
            pose = poses[name]
            for field in CHANNELS:
                if field in pose:
                    key[field] = {**pose[field], **key.get(field, {})}
        for actions in key.get("do", {}).values():
            for word, degrees in actions.items():
                if word not in (*DIRECTIONS, "fora", "dentro", "torcer"):
                    raise ValueError(f"direção desconhecida: {word!r}")
                if type(degrees) not in (int, float) or not isfinite(degrees):
                    raise ValueError(f"{word}: graus precisa ser um número")
        keys.append(key)
    aliases = {**BODY, **spec.get("aliases", {})}
    def bone_id(name):
        return aliases.get(name, name).lower()

    for key in keys:
        for word, channel in (("mover", "move"), ("alvo", "ik")):
            for name, words in key.pop(word, {}).items():
                if any(bone_id(n) == bone_id(name) for n in key.get(channel, {})):
                    raise ValueError(f"frame {key['frame']}: '{name}' tem {channel}/{word} duplicado")
                bone = bone_id(name)
                side = 1 if bone.endswith(".l") else -1 if bone.endswith(".r") else 0
                key[channel] = {**key.get(channel, {}), name: semantic_offset(words, side)}

    anchors = []
    for hold in holds:
        bone = hold.get("bone")
        if not isinstance(bone, str) or not bone:
            raise ValueError("hold precisa do nome de um osso")
        start, end = (frame_at(hold.get(k), last) for k in ("start", "end"))
        if start >= end:
            raise ValueError("hold precisa de start menor que end")
        target = hold.get("target", [0, 0, 0])
        vector(target)
        if any(
            start <= key["frame"] <= end and any(bone_id(n) == bone_id(bone) for n in key.get("ik", {}))
            for key in keys
        ) or any(other == bone_id(bone) and start <= b and a <= end for other, a, b in anchors):
            raise ValueError(f"conflito de IK no hold de {bone}, frames {start}..{end}")
        anchors.append((bone_id(bone), start, end))
        keys.extend([{"frame": start, "ik": {bone: target}, "interp": "linear"},
                     {"frame": end, "ik": {bone: target}}])
    if not keys:
        raise ValueError("spec não contém keys")
    spec["keys"] = keys
    return spec


def revise_spec(source, patch):
    spec = deepcopy(source)
    last = spec["frames"]
    fps = spec.get("fps", 30)
    bounds = patch.get("range")
    if not isinstance(bounds, list) or len(bounds) != 2:
        raise ValueError("informe o intervalo range: [início, fim]")
    start, end = (frame_at(f, last) for f in bounds)
    if end < start:
        raise ValueError("intervalo de revisão invertido")
    ids = {key["id"]: key for key in spec["keys"] if "id" in key}
    expand_spec(spec)
    edits = patch.get("edits", [])
    if not isinstance(edits, list) or not edits:
        raise ValueError("informe pelo menos uma edição")
    seen = set()
    for edit in edits:
        ident = edit.get("id")
        if not isinstance(ident, str) or ident not in ids or ident in seen:
            raise ValueError(f"id desconhecido ou repetido na revisão: {ident!r}")
        seen.add(ident)
        key = ids[ident]
        old = frame_of(key, fps, last)
        new = frame_of(edit, fps, last) if "t" in edit or "frame" in edit else old
        if not (start <= old <= end and start <= new <= end):
            raise ValueError(f"key {ident!r} sairia do intervalo aprovado")
        unexpected = set(edit) - {"id", "frame", "t", "pose", "interp", *CHANNELS}
        if unexpected:
            raise ValueError(f"campos de edição não suportados: {sorted(unexpected)}")
        for field, value in edit.items():
            if field in CHANNELS:
                key[field] = {**key.get(field, {}), **deepcopy(value)}
            elif field != "id":
                if field in ("t", "frame"):
                    key.pop("t", None)
                    key.pop("frame", None)
                key[field] = deepcopy(value)
    expand_spec(spec)
    return spec


RULES = [
    (r"malha esticada perto de (?P<bone>.+): (?P<count>\d+) arestas, até (?P<value>[\d.]+)x \(frame (?P<frame>\d+)\)", "mesh_stretch", "rig", "ratio"),
    (r"salto de (?P<value>\d+)° em (?P<bone>.+) no frame (?P<frame>\d+)", "rotation_jump", "motion", "degrees"),
    (r"loop não fecha em (?P<bone>.+): (?P<value>\d+)°, (?P<distance>[\d.]+)", "loop_seam", "motion", "degrees"),
    (r"(?P<bone>.+) atravessa o chão: (?P<value>[\d.]+)(?: \(frame (?P<frame>\d+)\))?", "ground_penetration", "contact", "scene_units"),
    (r"(?P<bone>.+) desliza no chão: (?P<value>[\d.]+)(?: \(frame (?P<frame>\d+)\))?", "foot_slide", "contact", "scene_units"),
    (r"alvo IK fora do alcance em (?P<bone>.+): (?P<count>\d+) frames \(primeiro (?P<frame>\d+)\)", "ik_unreachable", "contact", None),
    (r"(?P<bone>.+) dobra ao contrário em (?P<count>\d+) frames", "joint_inversion", "motion", None),
    (r"(?P<object>.+): topologia muda na animação; esticamento não medido", "stretch_unmeasured", "rig", None),
]


FIXES = {
    "mesh_stretch": "reduza o ângulo perto do osso; se não sumir, é peso do rig: avise o usuário",
    "rotation_jump": "adicione uma key intermediária ou afaste as keys",
    "loop_seam": "repita no último frame os mesmos valores do primeiro",
    "ground_penetration": "suba o alvo do pé (alvo cima) ou o quadril",
    "foot_slide": "fixe o pé com holds no apoio; em walk use speed e interp linear",
    "ik_unreachable": "aproxime o alvo ou abaixe o quadril (mover baixo)",
    "joint_inversion": "ajuste pole da ponta (pé -Y, mão +Y)",
    "stretch_unmeasured": "confira as fotos manualmente",
}


def categorize_issue(message):
    issue = {"code": "other", "severity": "warning", "message": message}
    for pattern, code, category, unit in RULES:
        match = re.fullmatch(pattern, message)
        if not match:
            continue
        issue.update(code=code, category=category)
        for key, value in match.groupdict().items():
            if value is None:
                continue
            issue[key] = int(value) if key in {"count", "frame"} else (float(value) if key in {"value", "distance"} else value)
        if unit:
            issue["unit"] = unit
        if code in {"joint_inversion", "ground_penetration", "ik_unreachable"} or (
            code == "mesh_stretch" and issue["value"] >= 4
        ) or (code == "rotation_jump" and issue["value"] >= 60):
            issue["severity"] = "high"
        issue["fix"] = FIXES[code]
        break
    return issue


def main():
    parser = argparse.ArgumentParser(description="Valide ou revise uma spec sem abrir Blender.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").add_argument("spec", type=Path)
    p = sub.add_parser("revise")
    for field in ("spec", "patch", "output"):
        p.add_argument(field, type=Path)
    args = parser.parse_args()
    def read(path):
        return json.loads(path.read_text(encoding="utf-8-sig"))

    try:
        source = read(args.spec)
        if args.command == "check":
            spec = expand_spec(source)
            bones = load_profile(spec["model"]) if "model" in spec else None
            if bones:
                check_bones(spec, bones)
            print(f"Spec OK: {len(spec['keys'])} keys, {spec['frames']} frames"
                  + ("" if bones else " (ossos não conferidos: rode app.py no modelo)"))
        else:
            edited = revise_spec(source, read(args.patch))
            with args.output.open("x", encoding="utf-8") as file:
                json.dump(edited, file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")
            print(f"Revisão salva em {args.output}")
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        parser.exit(2, f"Erro: {exc}\n")


if __name__ == "__main__":
    main()
