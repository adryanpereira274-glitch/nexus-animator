"""Gerador de rig em Python puro (sem Blender) para .glb/.gltf e .obj.

Gera um .glb rigado (glTF 2.0 com skin, joints, inverseBindMatrices, JOINTS_0 e
WEIGHTS_0) preservando materiais/texturas de entrada, mais o .perfil.json de ossos.
"""
import json
import re
import struct
import zlib
from pathlib import Path

import numpy as np

from animation_spec import humanoid_bones

ROOT = Path(__file__).resolve().parent
MODELS_DIR = (ROOT / 'models').resolve()

GLTF_MAGIC = 0x46546C67  # b'glTF'
GLTF_VERSION = 2
CHUNK_JSON = 0x4E4F534A  # b'JSON'
CHUNK_BIN = 0x004E4942   # b'BIN\0'

COMPONENT_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
TYPE_COUNT = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}


def _check_name(name):
    if not isinstance(name, str) or not re.fullmatch(r'[\w-]+', name):
        raise ValueError("name só aceita letras, números, _ e -")
    return name


def _safe_under(path: Path, base: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(base.resolve()):
        raise ValueError(f"caminho fora da pasta permitida: {path}")
    return resolved


def _gltf_to_blender(pts: np.ndarray) -> np.ndarray:
    """glTF (Y-up, +Z frente) -> app/Blender (Z-up, -Y frente)."""
    out = np.empty_like(pts, dtype=np.float64)
    out[..., 0] = pts[..., 0]
    out[..., 1] = -pts[..., 2]
    out[..., 2] = pts[..., 1]
    return out


def _blender_to_gltf(pts: np.ndarray) -> np.ndarray:
    """app/Blender (Z-up, -Y frente) -> glTF (Y-up, +Z frente)."""
    out = np.empty_like(pts, dtype=np.float32)
    out[..., 0] = pts[..., 0]
    out[..., 1] = pts[..., 2]
    out[..., 2] = -pts[..., 1]
    return out


def _pad4(data: bytes, pad_byte: bytes = b'\x00') -> bytes:
    rem = len(data) % 4
    return data if rem == 0 else data + pad_byte * (4 - rem)


def _bone_frame(direction: np.ndarray) -> np.ndarray:
    """Matriz 3x3 ortonormal (det=+1) com eixo local +Y alinhado a `direction` (padrão Blender/glTF)."""
    y = direction / np.linalg.norm(direction)
    ref = np.array([0.0, 0.0, 1.0]) if abs(y[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    x = np.cross(y, ref)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    return np.column_stack((x, y, z))


def _mat3_to_quat_xyzw(m: np.ndarray) -> list[float]:
    """Converte matriz de rotação 3x3 em quaternion [x, y, z, w] (padrão glTF)."""
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    return [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def _node_matrix(node: dict) -> np.ndarray:
    if 'matrix' in node:
        return np.array(node['matrix'], dtype=np.float64).reshape((4, 4), order='F')
    t = np.array(node.get('translation', [0.0, 0.0, 0.0]), dtype=np.float64)
    q = np.array(node.get('rotation', [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)  # xyzw
    s = np.array(node.get('scale', [1.0, 1.0, 1.0]), dtype=np.float64)
    x, y, z, w = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot * s[None, :]
    m[:3, 3] = t
    return m


def _read_accessor(gltf: dict, bin_data: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf['accessors'][acc_idx]
    bv = gltf['bufferViews'][acc['bufferView']]
    dtype = COMPONENT_DTYPE[acc['componentType']]
    ncomp = TYPE_COUNT[acc['type']]
    count = acc['count']
    offset = bv.get('byteOffset', 0) + acc.get('byteOffset', 0)
    stride = bv.get('byteStride', 0)
    elem_bytes = np.dtype(dtype).itemsize * ncomp
    if stride and stride != elem_bytes:
        raw = np.frombuffer(bin_data, dtype=np.uint8, count=stride * count, offset=offset)
        raw = raw.reshape(count, stride)[:, :elem_bytes].copy()
        arr = raw.view(dtype)
    else:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * ncomp, offset=offset).copy()
    return arr.reshape((count, ncomp)) if ncomp > 1 else arr


def load_glb(path: Path):
    """Lê um .glb e devolve (gltf_json, bin_bytes, primitives_info)."""
    raw = path.read_bytes()
    if len(raw) < 12:
        raise ValueError(f"GLB inválido (curto demais): {path}")
    magic, version, _ = struct.unpack_from('<III', raw, 0)
    if magic != GLTF_MAGIC or version != GLTF_VERSION:
        raise ValueError(f"Arquivo não é glTF 2.0 binário (.glb): {path}")

    pos = 12
    gltf = None
    bin_data = b''
    while pos + 8 <= len(raw):
        clen, ctype = struct.unpack_from('<II', raw, pos)
        pos += 8
        chunk = raw[pos:pos + clen]
        pos += clen
        if ctype == CHUNK_JSON:
            gltf = json.loads(chunk.decode('utf-8'))
        elif ctype == CHUNK_BIN:
            bin_data = chunk
    if gltf is None:
        raise ValueError(f"GLB sem chunk JSON: {path}")

    nodes = gltf.get('nodes', [])
    world_mats = [np.eye(4, dtype=np.float64) for _ in nodes]
    visited = set()

    def walk(idx, parent_mat):
        if idx in visited:
            return
        visited.add(idx)
        mat = parent_mat @ _node_matrix(nodes[idx])
        world_mats[idx] = mat
        for child in nodes[idx].get('children', []):
            walk(child, mat)

    scenes = gltf.get('scenes', [])
    scene_idx = gltf.get('scene', 0)
    roots = scenes[scene_idx].get('nodes', []) if scenes else list(range(len(nodes)))
    for r in roots:
        walk(r, np.eye(4, dtype=np.float64))

    prims = []
    for n_idx, node in enumerate(nodes):
        if 'mesh' not in node:
            continue
        mat = world_mats[n_idx]
        normal_mat = np.linalg.inv(mat[:3, :3]).T if abs(np.linalg.det(mat[:3, :3])) > 1e-12 else np.eye(3)
        mesh = gltf['meshes'][node['mesh']]
        for prim in mesh.get('primitives', []):
            attrs = prim.get('attributes', {})
            if 'POSITION' not in attrs:
                continue
            pos_local = _read_accessor(gltf, bin_data, attrs['POSITION']).astype(np.float64)
            pos_world = pos_local @ mat[:3, :3].T + mat[:3, 3]
            pos_blender = _gltf_to_blender(pos_world)

            normals_gltf = None
            if 'NORMAL' in attrs:
                n_local = _read_accessor(gltf, bin_data, attrs['NORMAL']).astype(np.float64)
                n_world = n_local @ normal_mat.T
                norms = np.linalg.norm(n_world, axis=1, keepdims=True)
                normals_gltf = (n_world / np.where(norms > 1e-8, norms, 1.0)).astype(np.float32)

            uv = None
            if 'TEXCOORD_0' in attrs:
                uv = _read_accessor(gltf, bin_data, attrs['TEXCOORD_0']).astype(np.float32)

            if 'indices' in prim:
                indices = _read_accessor(gltf, bin_data, prim['indices']).astype(np.uint32).reshape(-1)
            else:
                indices = np.arange(len(pos_blender), dtype=np.uint32)

            prims.append({
                'name': mesh.get('name', f'mesh_{len(prims)}'),
                'positions': pos_blender,
                'normals_gltf': normals_gltf,
                'uv': uv,
                'indices': indices,
                'material': prim.get('material'),
                'mode': prim.get('mode', 4),
            })

    if not prims:
        raise ValueError(f"Nenhuma malha encontrada em {path}")
    return gltf, bin_data, prims


def load_obj(path: Path, up_axis: str = 'z'):
    """Lê um .obj simples (triângulos/quads) e devolve lista de primitivas."""
    verts = []
    uvs = []
    faces = []
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = line.split()
        if parts[0] == 'v' and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif parts[0] == 'vt' and len(parts) >= 3:
            uvs.append([float(parts[1]), 1.0 - float(parts[2])])
        elif parts[0] == 'f' and len(parts) >= 4:
            poly = []
            for tok in parts[1:]:
                segs = tok.split('/')
                vi = int(segs[0])
                vi = vi - 1 if vi > 0 else len(verts) + vi
                ti = None
                if len(segs) > 1 and segs[1]:
                    ti = int(segs[1])
                    ti = ti - 1 if ti > 0 else len(uvs) + ti
                poly.append((vi, ti))
            for k in range(1, len(poly) - 1):
                faces.append((poly[0], poly[k], poly[k + 1]))

    if not verts or not faces:
        raise ValueError(f"OBJ vazio ou sem faces: {path}")

    v_arr = np.array(verts, dtype=np.float64)
    if up_axis.lower() == 'y':
        v_arr = _gltf_to_blender(v_arr)

    if uvs:
        out_pos, out_uv, out_idx = [], [], []
        cache = {}
        for tri in faces:
            for vi, ti in tri:
                key = (vi, ti)
                if key not in cache:
                    cache[key] = len(out_pos)
                    out_pos.append(v_arr[vi])
                    out_uv.append(uvs[ti] if ti is not None else [0.0, 0.0])
                out_idx.append(cache[key])
        pos_arr = np.array(out_pos, dtype=np.float64)
        uv_arr = np.array(out_uv, dtype=np.float32)
        idx_arr = np.array(out_idx, dtype=np.uint32)
    else:
        pos_arr = v_arr
        uv_arr = None
        idx_arr = np.array([vi for tri in faces for vi, _ in tri], dtype=np.uint32)

    prim = {
        'name': path.stem,
        'positions': pos_arr,
        'normals_gltf': None,
        'uv': uv_arr,
        'indices': idx_arr,
        'material': None,
        'mode': 4,
    }
    return None, b'', [prim]


def resolve_bones(spec: dict) -> list[dict]:
    """Expande template 'humano' e espelhamento .L -> .R em lista validada de ossos."""
    if spec.get('template') == 'humano':
        bones = humanoid_bones(spec.get('points', {}))
    elif 'template' in spec:
        raise ValueError("template desconhecido (só 'humano')")
    else:
        bones = [dict(b) for b in spec.get('bones', [])]

    if not bones:
        raise ValueError("spec sem 'bones' nem 'template'")

    if spec.get('mirror', True):
        def flip(n):
            return n[:-2] + '.R' if n and n.endswith('.L') else n
        names = {b['name'] for b in bones}
        bones += [
            {
                'name': flip(b['name']),
                'parent': flip(b.get('parent')),
                'head': [-b['head'][0], b['head'][1], b['head'][2]],
                'tail': [-b['tail'][0], b['tail'][1], b['tail'][2]],
            }
            for b in list(bones)
            if b['name'].endswith('.L') and flip(b['name']) not in names
        ]

    by_name = {}
    for b in bones:
        name = b['name']
        if name in by_name:
            raise ValueError(f"osso duplicado: {name}")
        h = np.array(b['head'], dtype=np.float64)
        t = np.array(b['tail'], dtype=np.float64)
        if np.linalg.norm(t - h) < 1e-5:
            raise ValueError(f"osso {name} com comprimento zero")
        by_name[name] = b

    for b in bones:
        parent = b.get('parent')
        if parent and parent not in by_name:
            raise ValueError(f"pai '{parent}' de {b['name']} não existe")

    return bones


def _build_edges(indices: np.ndarray, n_verts: int) -> tuple[np.ndarray, np.ndarray]:
    """Extrai pares de arestas únicos de triângulos para suavização topológica."""
    tris = indices[: (len(indices) // 3) * 3].reshape(-1, 3)
    if len(tris) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    e0 = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    e1 = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    a = np.minimum(e0, e1)
    b = np.maximum(e0, e1)
    mask = (a != b) & (a < n_verts) & (b < n_verts)
    a, b = a[mask], b[mask]
    keys = a.astype(np.int64) * n_verts + b.astype(np.int64)
    _, uniq = np.unique(keys, return_index=True)
    return a[uniq].astype(np.int32), b[uniq].astype(np.int32)


# Raio do corpo em volta de cada osso, em metros, para um humanoide de 1,68 m
HUMAN_RADIUS = {'Hips': .14, 'Spine': .12, 'Chest': .15, 'Neck': .06, 'Head': .13, 'Shoulder': .08, 'UpperArm': .065,
                'LowerArm': .055, 'Hand': .05, 'UpperLeg': .095, 'LowerLeg': .07, 'Foot': .06, 'Toe': .05}


def compute_skin_weights(
    positions: np.ndarray,
    indices: np.ndarray,
    bones: list[dict],
    smooth_iters: int | None = None,
    smooth_alpha: float = 0.45,
    falloff_power: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcula (joints_u16 [N,4], weights_f32 [N,4]) em numpy puro com suavização no grafo da malha.

    - Distância ponto-segmento para cada osso (escalada suavemente pelo comprimento do osso).
    - Difusão Laplaciana ao longo das arestas conectadas (não vaza entre partes desconexas).
    - Mantém as 4 maiores influências por vértice normalizadas para soma = 1.0 (padrão glTF/Unity).
    """
    # Solda cópias do mesmo ponto (costuras de UV); com pesos diferentes a malha abre ao posar
    _, first, inverse = np.unique(np.round(positions, 5), axis=0, return_index=True, return_inverse=True)
    inverse = inverse.reshape(-1)
    positions, indices = positions[first], inverse[indices]
    n_verts = len(positions)
    n_bones = len(bones)
    heads = np.array([b['head'] for b in bones], dtype=np.float64)  # (B, 3)
    tails = np.array([b['tail'] for b in bones], dtype=np.float64)  # (B, 3)
    vecs = tails - heads
    len_sq = np.sum(vecs * vecs, axis=1)  # (B,)
    lengths = np.sqrt(len_sq)
    scale = np.maximum(lengths * 0.35, 0.02)
    # Humanoide: pelo comprimento, a perna (osso longo) tomava a calça, a jaqueta e o cabelo do tronco
    humanoid = {'Hips', 'UpperLeg.L', 'UpperArm.L'} <= {b.get('name') for b in bones}
    if humanoid:
        height = max(heads[:, 2].max(), tails[:, 2].max()) - min(heads[:, 2].min(), tails[:, 2].min())
        scale = np.array([HUMAN_RADIUS[k] * height / 1.68 if (k := b.get('name', '').split('.')[0]) in HUMAN_RADIUS
                          else s for b, s in zip(bones, scale)])
    if smooth_iters is None:
        smooth_iters = 240 if humanoid else 8
    if falloff_power is None:
        falloff_power = 8.0 if humanoid else 4.0

    # Distância de cada vértice a cada segmento de osso: (N, B)
    dists = np.empty((n_verts, n_bones), dtype=np.float64)
    for j in range(n_bones):
        ap = positions - heads[j]
        t = np.clip((ap @ vecs[j]) / len_sq[j], 0.0, 1.0)
        closest = heads[j] + t[:, None] * vecs[j]
        dists[:, j] = np.linalg.norm(positions - closest, axis=1)

    # Pesos iniciais por decaimento inverso de potência (focado no osso mais próximo)
    d_norm = dists / scale[None, :]
    w = 1.0 / (np.power(d_norm, falloff_power) + 1e-6)
    w /= np.sum(w, axis=1, keepdims=True)

    # Suavização topológica (Laplaciano nas arestas da malha)
    ea, eb = _build_edges(indices, n_verts)
    if smooth_iters > 0 and len(ea) > 0:
        deg = np.zeros(n_verts, dtype=np.float64)
        np.add.at(deg, ea, 1.0)
        np.add.at(deg, eb, 1.0)
        has_nbr = deg > 0
        inv_deg = np.where(has_nbr, 1.0 / np.where(has_nbr, deg, 1.0), 0.0)[:, None]
        for _ in range(smooth_iters):
            acc = np.zeros_like(w)
            np.add.at(acc, ea, w[eb])
            np.add.at(acc, eb, w[ea])
            avg = acc * inv_deg
            w = np.where(has_nbr[:, None], (1.0 - smooth_alpha) * w + smooth_alpha * avg, w)

    # Seleciona top-4 influências por vértice e normaliza
    k = min(4, n_bones)
    top_idx = np.argpartition(-w, k - 1, axis=1)[:, :k]
    top_w = np.take_along_axis(w, top_idx, axis=1)
    order = np.argsort(-top_w, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    top_w = np.take_along_axis(top_w, order, axis=1)

    # Zera resíduos insignificantes (< 0.01) e renormaliza
    top_w = np.where(top_w >= 0.01, top_w, 0.0)
    sums = np.sum(top_w, axis=1, keepdims=True)
    zero_rows = (sums[:, 0] < 1e-6)
    if np.any(zero_rows):
        best = np.argmin(dists[zero_rows], axis=1)
        top_idx[zero_rows, 0] = best
        top_w[zero_rows] = 0.0
        top_w[zero_rows, 0] = 1.0
        sums = np.sum(top_w, axis=1, keepdims=True)
    top_w = (top_w / sums).astype(np.float32)

    joints_out = np.zeros((n_verts, 4), dtype=np.uint16)
    weights_out = np.zeros((n_verts, 4), dtype=np.float32)
    joints_out[:, :k] = top_idx.astype(np.uint16)
    weights_out[:, :k] = top_w
    return joints_out[inverse], weights_out[inverse]


EYE_BONE_NAMES = ('Eye.L', 'Eye.R', 'Eyelid.L', 'Eyelid.R')


def _encode_png_rgba(rgba: np.ndarray) -> bytes:
    """Codifica array uint8 (H, W, 4) em PNG válido usando apenas stdlib (zlib/struct)."""
    h, w, _ = rgba.shape
    raw = b''.join(b'\x00' + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack('>I', len(data)) + tag + data + struct.pack('>I', zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0)
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')


def _make_zzz_iris_png(color_rgb: tuple[float, float, float] = (0.18, 0.72, 0.95), size: int = 256) -> bytes:
    """Íris anime: topo sombreado (lilás), anéis concêntricos, brilho quente embaixo, pupila oval,
    anel escuro, ponto branco grande + pequeno e uma estrela. Fora do círculo é transparente (CLAMP: pode deslizar)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    nx = (xx + 0.5) / size * 2.0 - 1.0  # -1..1
    ny = (yy + 0.5) / size * 2.0 - 1.0  # -1 (topo)..1 (baixo)
    r = np.sqrt(nx * nx + ny * ny)
    col = np.array(color_rgb, np.float32)
    warm = np.clip(col * 0.45 + np.array([0.62, 0.38, 0.18]), 0, 1)     # brilho quente (laranja na íris vermelha)
    dark = col * 0.28 + np.array([0.06, 0.02, 0.10])                    # sombra lilás da pálpebra
    t = np.clip((ny + 0.15) / 0.9, 0, 1)[..., None]                     # 0 em cima, 1 embaixo
    img = np.zeros((size, size, 4), dtype=np.float32)
    img[..., :3] = dark * (1 - t) + col * t
    glow = (np.clip(1 - np.abs(r - 0.55) / 0.30, 0, 1) * np.clip((ny - 0.05) / 0.45, 0, 1))[..., None]
    img[..., :3] = img[..., :3] * (1 - glow) + warm * glow
    for rr, k in ((0.40, 0.55), (0.62, 0.7)):                            # anéis finos
        img[..., :3] *= (1 - (1 - k) * np.clip(1 - np.abs(r - rr) / 0.025, 0, 1))[..., None]
    img[..., :3] *= (1 - 0.85 * np.clip((r - 0.80) / 0.07, 0, 1))[..., None]  # anel externo escuro
    pupil = (nx / 0.14) ** 2 + ((ny + 0.05) / 0.26) ** 2
    img[pupil <= 1.6, :3] = img[pupil <= 1.6, :3] * 0.55 + col * 0.45    # aro mais vivo em volta da pupila
    img[pupil <= 1.0, :3] = col * 0.12
    img[..., 3] = np.where(r <= 0.92, 1.0, 0.0)
    h1 = ((nx + 0.02) / 0.10) ** 2 + ((ny + 0.40) / 0.10) ** 2 <= 1.0    # ponto grande no alto da pupila
    h2 = ((nx - 0.45) ** 2 + (ny - 0.30) ** 2) <= 0.065 ** 2              # ponto pequeno embaixo-dir
    sx, sy = nx + 0.55, ny + 0.02                                         # estrela de 4 pontas à esquerda
    star = (np.abs(sx) * np.abs(sy) < 0.0012) & (np.abs(sx) + np.abs(sy) < 0.16)
    img[h1 | h2 | star, :3] = 1.0
    return _encode_png_rgba(np.clip(img * 255.0, 0, 255).astype(np.uint8))


def _make_sclera_png(size: int = 128) -> bytes:
    """Esclera com a sombra da pálpebra em cima (cinza-lilás) e branco embaixo."""
    v = (np.arange(size, dtype=np.float32) + 0.5) / size                # 0 topo .. 1 baixo
    t = np.clip((v - 0.15) / 0.45, 0, 1)[:, None, None]
    top, low = np.array([0.62, 0.58, 0.70]), np.array([0.98, 0.97, 0.99])
    img = np.ones((size, size, 4), np.float32)
    img[..., :3] = top * (1 - t) + low * t
    return _encode_png_rgba(np.clip(img * 255.0, 0, 255).astype(np.uint8))


def _make_curved_quad(
    center: np.ndarray,
    half_w: float,
    half_h: float,
    curve_y: float,
    joint_idx: int,
    z_offset: float = 0.0,
) -> dict:
    """Cria placa 3x2 levemente curvada em espaço Blender (Z-up, -Y frente) com peso 1.0 em `joint_idx`."""
    us = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    vs = np.array([0.0, 1.0], dtype=np.float64)
    pts, uvs, nrms = [], [], []
    for v in vs:
        z = center[2] + z_offset + (0.5 - v) * 2.0 * half_h
        for u in us:
            x = center[0] + (u - 0.5) * 2.0 * half_w
            dy = curve_y * (2.0 * u - 1.0) ** 2  # bordas recuam em +Y acompanhando o rosto
            pts.append([x, center[1] + dy, z])
            uvs.append([u, v])
            nrms.append([0.0, -1.0, 0.0])  # frente em Blender (-Y) -> +Z em glTF
    positions = np.array(pts, dtype=np.float64)
    normals_gltf = _blender_to_gltf(np.array(nrms, dtype=np.float64))
    indices = np.array([0, 3, 4, 0, 4, 1, 1, 4, 5, 1, 5, 2], dtype=np.uint32)
    n = len(positions)
    joints = np.zeros((n, 4), dtype=np.uint16)
    weights = np.zeros((n, 4), dtype=np.float32)
    joints[:, 0] = joint_idx
    weights[:, 0] = 1.0
    return {
        'positions': positions,
        'normals_gltf': normals_gltf,
        'uv': np.array(uvs, dtype=np.float32),
        'indices': indices,
        'joints': joints,
        'weights': weights,
        'mode': 4,
    }


def _front_hits(tris: np.ndarray, x: float, z: float) -> np.ndarray:
    """Profundidades (y) onde o raio vindo da frente (-Y) cruza os triângulos em (x, z)."""
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    det = (b[:, 2] - c[:, 2]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 2] - c[:, 2])
    det = np.where(np.abs(det) < 1e-12, np.nan, det)
    l1 = ((b[:, 2] - c[:, 2]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (z - c[:, 2])) / det
    l2 = ((c[:, 2] - a[:, 2]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (z - c[:, 2])) / det
    l3 = 1.0 - l1 - l2
    hit = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
    return l1[hit] * a[hit, 1] + l2[hit] * b[hit, 1] + l3[hit] * c[hit, 1]


def _eye_patch(tris, cx, cz, half_w, half_h, lift, y_ref, joint_idx, band=(-1.0, 1.0), almond=0.65,
               tilt=0.0, taper=0.0, clip=None) -> dict:
    """Placa amendoada colada no rosto; `band` recorta uma faixa vertical (-1 baixo, 1 topo).

    `tilt` sobe o canto do lado u>0 (negativo: u<0); `taper` afina a faixa rumo ao canto interno;
    `clip`=(cx, half_w, half_h, almond, tilt) recorta a placa dentro do contorno de outro olho.
    """
    n, m = 13, 7
    quad = _make_curved_quad(np.array([cx, y_ref, cz]), half_w, half_h, 0.0, joint_idx)
    pts, uvs = [], []
    for v in np.linspace(band[1], band[0], m):
        for u in np.linspace(-1.0, 1.0, n):
            x = cx + u * half_w
            inner = 0.5 - 0.5 * u * float(np.sign(tilt))  # 1 no canto interno
            vt = band[1] + (v - band[1]) * (1.0 - taper * inner)
            z = cz + vt * half_h * float(np.sqrt(max(1.0 - almond * u * u, 0.0))) + tilt * u
            if clip:
                ccx, cw, ch, ca, ct = clip
                cu = float(np.clip((x - ccx) / cw, -1.0, 1.0))
                edge = ch * float(np.sqrt(max(1.0 - ca * cu * cu, 0.0)))
                z = float(np.clip(z, cz + ct * cu - edge, cz + ct * cu + edge))
            hits = _front_hits(tris, x, z)
            # a camada do rosto, não a franja na frente dele
            y = hits[np.argmin(np.abs(hits - y_ref))] if len(hits) else y_ref
            if abs(y - y_ref) > 0.02:
                y = y_ref
            pts.append([x, y - lift, z])
            # uv segue o z real, para o recorte não achatar a íris
            uvs.append([(u + 1) / 2, (1 - (z - cz - tilt * u) / half_h) / 2])
    idx = []
    for r in range(m - 1):
        for c in range(n - 1):
            a, b = r * n + c, r * n + c + 1
            d, e = a + n, b + n
            idx += [a, d, b, b, d, e]
    quad.update(positions=np.array(pts, np.float64), normals_gltf=_blender_to_gltf(np.tile([0.0, -1.0, 0.0], (n * m, 1))),
                uv=np.array(uvs, np.float32), indices=np.array(idx, quad['indices'].dtype),
                joints=np.tile([joint_idx, 0, 0, 0], (n * m, 1)).astype(quad['joints'].dtype),
                weights=np.tile([1.0, 0, 0, 0], (n * m, 1)).astype(quad['weights'].dtype))
    return quad


def _build_zzz_eyes(
    prims: list[dict],
    bones: list[dict],
    cfg: dict | bool,
) -> tuple[list[dict], list[dict], list[dict], list[bytes]]:
    """Adiciona ossos Eye.L/R e Eyelid.L/R + placas estilizadas estilo ZZZ acopladas à frente da cabeça."""
    opts = cfg if isinstance(cfg, dict) else {}
    head_idx = next((i for i, b in enumerate(bones) if b['name'] == 'Head'), None)
    if head_idx is None:
        raise ValueError("'olhos' requer um osso 'Head' no rig")

    hb = bones[head_idx]
    h_head = np.array(hb['head'], dtype=np.float64)
    h_tail = np.array(hb['tail'], dtype=np.float64)
    head_len = float(np.linalg.norm(h_tail - h_head))
    z_frac = float(opts.get('z_frac', 0.48))
    eye_z = float(h_head[2] + (h_tail[2] - h_head[2]) * z_frac)
    sep = float(opts.get('separacao', head_len * 0.24))
    eye_w = float(opts.get('largura', head_len * 0.16))
    eye_h = float(opts.get('altura', head_len * 0.14))
    offset_front = float(opts.get('offset_frente', max(head_len * 0.025, 0.004)))

    # Detecta superfície frontal (-Y em Blender) da malha na altura dos olhos
    all_pos = np.vstack([p['positions'] for p in prims])
    band = (np.abs(all_pos[:, 2] - eye_z) <= max(eye_h, head_len * 0.18)) & (np.abs(all_pos[:, 0]) <= sep * 1.8)
    face_pts = all_pos[band] if np.any(band) else all_pos
    y_front = float(np.min(face_pts[:, 1])) - offset_front
    pivot_depth = max(head_len * 0.14, 0.018)

    base_idx = len(bones)
    eye_bones = []
    for side, sx in (('L', 1.0), ('R', -1.0)):
        cx = h_head[0] + sx * sep
        eye_bones.append({
            'name': f'Eye.{side}', 'parent': 'Head',
            'head': [cx, y_front + pivot_depth, eye_z],
            'tail': [cx, y_front, eye_z],
        })
    for side, sx in (('L', 1.0), ('R', -1.0)):
        cx = h_head[0] + sx * sep
        eye_bones.append({
            'name': f'Eyelid.{side}', 'parent': 'Head',
            'head': [cx, y_front + pivot_depth * 0.85, eye_z],
            'tail': [cx, y_front - 0.002, eye_z],
        })

    # Índices de ossos após anexar eye_bones
    eye_l_i, eye_r_i = base_idx, base_idx + 1
    lid_l_i, lid_r_i = base_idx + 2, base_idx + 3

    color = opts.get('cor', [0.18, 0.72, 0.95])
    color_rgb = (float(color[0]), float(color[1]), float(color[2]))
    lid_col = opts.get('cor_palpebra', [0.05, 0.03, 0.035])  # cílio quase preto, sem brilho
    lid_rgba = [float(lid_col[0]), float(lid_col[1]), float(lid_col[2]), 1.0]

    iris_png = _make_zzz_iris_png(color_rgb)
    extra_images = [iris_png, _make_sclera_png()]
    extra_materials = [
        {
            'name': 'zzz_eye_sclera',
            'pbrMetallicRoughness': {'baseColorFactor': [0.96, 0.96, 0.98, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.4},
            'emissiveFactor': [0.35, 0.35, 0.35],
            'doubleSided': True,
            '_extra_image': 1,
        },
        {
            'name': 'zzz_eye_iris',
            'pbrMetallicRoughness': {'baseColorFactor': [1.0, 1.0, 1.0, 1.0], 'metallicFactor': 0.0, 'roughnessFactor': 0.25},
            'alphaMode': 'MASK',
            'alphaCutoff': 0.5,
            'doubleSided': True,
            'emissiveFactor': [0.5, 0.5, 0.5],
            '_extra_image': 0,
        },
        {
            'name': 'zzz_eye_eyelid',
            'pbrMetallicRoughness': {'baseColorFactor': lid_rgba, 'metallicFactor': 0.0, 'roughnessFactor': 1.0},
            'doubleSided': True,
        },
    ]

    eye_prims = []
    tris = np.vstack([p['positions'][p['indices'][: len(p['indices']) // 3 * 3].reshape(-1, 3)] for p in prims])
    for sx, e_i, l_i in ((1.0, eye_l_i, lid_l_i), (-1.0, eye_r_i, lid_r_i)):
        cx = float(h_head[0] + sx * sep)
        hits = _front_hits(tris, cx, eye_z)
        y_ref = float(hits.min()) if len(hits) else y_front + offset_front
        w, h = eye_w * 0.55, eye_h * 0.50
        tilt = sx * h * 0.14  # canto externo levemente mais alto
        p_sclera = _eye_patch(tris, cx, eye_z, w, h, 0.0015, y_ref, head_idx, tilt=tilt)
        p_sclera['material_extra'] = 0
        # Íris maior que o olho na vertical: as pálpebras cortam em cima e embaixo, sem olhar arregalado
        R = h * 1.22  # raio da textura da íris (a pálpebra corta em cima e embaixo)
        p_iris = _eye_patch(tris, cx, eye_z, w, h, 0.0025, y_ref, e_i, tilt=tilt)
        pos = p_iris['positions']
        p_iris['uv'] = np.stack([0.5 + (pos[:, 0] - cx) / (2 * R), 0.5 - (pos[:, 2] - eye_z) / (2 * R)], 1).astype(np.float32)
        p_iris['material_extra'] = 1
        iris_data = {'iris_r': round(R, 5), 'iris_max': [round(w - R * 0.5, 5), round(h * 0.25, 5)]}
        # Pálpebra em repouso é o cílio superior, grosso no canto externo e com ponta
        p_lid = _eye_patch(tris, cx + sx * w * 0.07, eye_z, w * 1.14, h * 1.06, 0.0035, y_ref, l_i,
                           band=(0.60, 1.16), tilt=tilt * 1.7, taper=0.6)
        p_lid['material_extra'] = 2
        # Linha d'água: traço fino só na metade externa de baixo
        p_low = _eye_patch(tris, cx + sx * w * 0.42, eye_z, w * 0.52, h, 0.0030, y_ref, head_idx,
                           band=(-1.02, -0.90), almond=0.35, tilt=tilt * 1.6)
        p_low['material_extra'] = 2
        eye_prims.extend([p_sclera, p_iris, p_lid, p_low])

    extra_materials[1]['extras'] = iris_data  # a tela/jogo desliza a íris com o offset da textura, até iris_max (m)
    return eye_bones, eye_prims, extra_materials, extra_images


def export_rigged_glb(
    out_path: Path,
    prims: list[dict],
    bones: list[dict],
    src_gltf: dict | None,
    src_bin: bytes,
    rig_name: str,
    extra_materials: list[dict] | None = None,
    extra_images: list[bytes] | None = None,
):
    """Exporta um arquivo glTF 2.0 binário (.glb) completo com skeleton + skinning."""
    buf = bytearray()
    buffer_views = []
    accessors = []

    def append_bv(raw: bytes, target: int | None = None) -> int:
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        buf.extend(raw)
        bv = {'buffer': 0, 'byteOffset': offset, 'byteLength': len(raw)}
        if target is not None:
            bv['target'] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    def append_accessor(arr: np.ndarray, comp_type: int, acc_type: str, target: int | None = None, minmax: bool = False) -> int:
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = append_bv(raw, target=target)
        acc = {
            'bufferView': bv_idx,
            'componentType': comp_type,
            'count': int(arr.shape[0]),
            'type': acc_type,
        }
        if minmax and arr.size > 0:
            acc['min'] = [float(x) for x in np.min(arr, axis=0)]
            acc['max'] = [float(x) for x in np.max(arr, axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    gltf_out: dict = {
        'asset': {'version': '2.0', 'generator': 'MVP-animation native_rig'},
        'scene': 0,
        'scenes': [{'name': rig_name, 'nodes': []}],
        'nodes': [],
        'meshes': [],
        'skins': [],
        'buffers': [],
        'bufferViews': buffer_views,
        'accessors': accessors,
    }

    # Preserva materiais, texturas, samplers e imagens do GLB de entrada (se houver)
    if src_gltf:
        img_bv_map = {}
        if 'images' in src_gltf:
            new_images = []
            for img in src_gltf['images']:
                img_copy = dict(img)
                if 'bufferView' in img:
                    old_bv_idx = img['bufferView']
                    if old_bv_idx not in img_bv_map:
                        old_bv = src_gltf['bufferViews'][old_bv_idx]
                        o = old_bv.get('byteOffset', 0)
                        l = old_bv['byteLength']
                        img_bv_map[old_bv_idx] = append_bv(src_bin[o:o + l])
                    img_copy['bufferView'] = img_bv_map[old_bv_idx]
                new_images.append(img_copy)
            gltf_out['images'] = new_images
        for key in ('samplers', 'textures', 'materials'):
            if key in src_gltf:
                gltf_out[key] = [dict(x) for x in src_gltf[key]]

    extra_mat_base = len(gltf_out.get('materials', []))
    if extra_images or extra_materials:
        img_base = len(gltf_out.get('images', []))
        if extra_images:
            gltf_out.setdefault('images', [])
            gltf_out.setdefault('samplers', [])
            gltf_out.setdefault('textures', [])
            sampler_idx = len(gltf_out['samplers'])
            gltf_out['samplers'].append({'magFilter': 9729, 'minFilter': 9987, 'wrapS': 33071, 'wrapT': 33071})
            extra_tex_indices = []
            for ii, png_bytes in enumerate(extra_images):
                bv_idx = append_bv(png_bytes)
                mime, ext = ('image/jpeg', 'jpg') if png_bytes[:2] == bytes((255, 216)) else ('image/png', 'png')
                gltf_out['images'].append({'name': f'extra_{ii}.{ext}', 'bufferView': bv_idx, 'mimeType': mime})
                tex_idx = len(gltf_out['textures'])
                gltf_out['textures'].append({'source': img_base + ii, 'sampler': sampler_idx})
                extra_tex_indices.append(tex_idx)
        else:
            extra_tex_indices = []

        if extra_materials:
            gltf_out.setdefault('materials', [])
            for m in extra_materials:
                mc = dict(m)
                img_ref = mc.pop('_extra_image', None)
                if img_ref is not None:
                    pbr = dict(mc.get('pbrMetallicRoughness', {}))
                    pbr['baseColorTexture'] = {'index': extra_tex_indices[img_ref]}
                    mc['pbrMetallicRoughness'] = pbr
                    if 'emissiveFactor' in mc:
                        mc['emissiveTexture'] = {'index': extra_tex_indices[img_ref]}
                gltf_out['materials'].append(mc)

    # Nós dos ossos em espaço glTF (Y-up) com eixo local +Y apontando de head -> tail
    bone_idx = {b['name']: i for i, b in enumerate(bones)}
    heads_gltf = _blender_to_gltf(np.array([b['head'] for b in bones], dtype=np.float64)).astype(np.float64)
    tails_gltf = _blender_to_gltf(np.array([b['tail'] for b in bones], dtype=np.float64)).astype(np.float64)
    rot_globals = [_bone_frame(tails_gltf[i] - heads_gltf[i]) for i in range(len(bones))]

    joint_node_indices = []
    root_joint_nodes = []
    for i, b in enumerate(bones):
        parent_name = b.get('parent')
        if parent_name:
            p_i = bone_idx[parent_name]
            r_parent = rot_globals[p_i]
            rel_t = r_parent.T @ (heads_gltf[i] - heads_gltf[p_i])
            rel_r = r_parent.T @ rot_globals[i]
        else:
            rel_t = heads_gltf[i]
            rel_r = rot_globals[i]
            root_joint_nodes.append(i)
        node = {
            'name': b['name'],
            'translation': [float(rel_t[0]), float(rel_t[1]), float(rel_t[2])],
            'rotation': _mat3_to_quat_xyzw(rel_r),
            'extras': {'tail_gltf': [float(tails_gltf[i, 0]), float(tails_gltf[i, 1]), float(tails_gltf[i, 2])]},
        }
        gltf_out['nodes'].append(node)
        joint_node_indices.append(i)

    for i, b in enumerate(bones):
        parent_name = b.get('parent')
        if parent_name:
            p_i = bone_idx[parent_name]
            gltf_out['nodes'][p_i].setdefault('children', []).append(i)

    # Inverse Bind Matrices (column-major 4x4 float32 por joint): inv([[R, h], [0, 1]])
    ibms = np.zeros((len(bones), 16), dtype=np.float32)
    for i in range(len(bones)):
        r_inv = rot_globals[i].T
        m = np.eye(4, dtype=np.float32)
        m[:3, :3] = r_inv.astype(np.float32)
        m[:3, 3] = (-r_inv @ heads_gltf[i]).astype(np.float32)
        ibms[i] = m.reshape(16, order='F')
    ibm_acc = append_accessor(ibms, 5126, 'MAT4')

    skin = {'name': rig_name, 'joints': joint_node_indices, 'inverseBindMatrices': ibm_acc}
    if len(root_joint_nodes) == 1:
        skin['skeleton'] = root_joint_nodes[0]
    gltf_out['skins'].append(skin)

    # Armature root container node
    arm_node_idx = len(gltf_out['nodes'])
    gltf_out['nodes'].append({'name': rig_name, 'children': root_joint_nodes})
    gltf_out['scenes'][0]['nodes'].append(arm_node_idx)

    # Malhas com JOINTS_0 e WEIGHTS_0
    mesh_prims = []
    for prim in prims:
        pos_gltf = _blender_to_gltf(prim['positions'])
        attrs = {
            'POSITION': append_accessor(pos_gltf, 5126, 'VEC3', target=34962, minmax=True),
        }
        if prim['normals_gltf'] is not None:
            attrs['NORMAL'] = append_accessor(prim['normals_gltf'].astype(np.float32), 5126, 'VEC3', target=34962)
        if prim['uv'] is not None:
            attrs['TEXCOORD_0'] = append_accessor(prim['uv'].astype(np.float32), 5126, 'VEC2', target=34962)
        attrs['JOINTS_0'] = append_accessor(prim['joints'], 5123, 'VEC4', target=34962)
        attrs['WEIGHTS_0'] = append_accessor(prim['weights'], 5126, 'VEC4', target=34962)

        idx = prim['indices']
        if len(pos_gltf) <= 65535:
            idx_acc = append_accessor(idx.astype(np.uint16), 5123, 'SCALAR', target=34963)
        else:
            idx_acc = append_accessor(idx.astype(np.uint32), 5125, 'SCALAR', target=34963)

        p_dict = {'attributes': attrs, 'indices': idx_acc, 'mode': prim.get('mode', 4)}
        if prim.get('material_extra') is not None:
            p_dict['material'] = extra_mat_base + prim['material_extra']
        elif prim.get('material') is not None and 'materials' in gltf_out:
            p_dict['material'] = prim['material']
        mesh_prims.append(p_dict)

    gltf_out['meshes'].append({'name': f'{rig_name}_mesh', 'primitives': mesh_prims})
    mesh_node_idx = len(gltf_out['nodes'])
    gltf_out['nodes'].append({'name': f'{rig_name}_mesh', 'mesh': 0, 'skin': 0})
    gltf_out['scenes'][0]['nodes'].append(mesh_node_idx)

    bin_padded = _pad4(bytes(buf), b'\x00')
    gltf_out['buffers'] = [{'byteLength': len(bin_padded)}]
    json_padded = _pad4(json.dumps(gltf_out, separators=(',', ':'), ensure_ascii=False).encode('utf-8'), b' ')

    total_len = 12 + 8 + len(json_padded) + 8 + len(bin_padded)
    header = struct.pack('<III', GLTF_MAGIC, GLTF_VERSION, total_len)
    chunk_json = struct.pack('<II', len(json_padded), CHUNK_JSON) + json_padded
    chunk_bin = struct.pack('<II', len(bin_padded), CHUNK_BIN) + bin_padded
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(header + chunk_json + chunk_bin)


def write_profile(model_path: Path, bones: list[dict]):
    """Salva <modelo>.perfil.json compatível com animation_spec.load_profile()."""
    bone_map = {
        b['name']: {
            'dir': [round(t - h, 6) for h, t in zip(b['head'], b['tail'])],
            'x': round(float(b['head'][0]), 6),
        }
        for b in bones
    }
    payload = {'mtime': model_path.stat().st_mtime, 'bones': bone_map}
    prof_path = model_path.with_name(model_path.name + '.perfil.json')
    prof_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding='utf-8')
    return prof_path


def _hand_frame(bone: dict):
    """Eixos da mão em repouso: d (para a ponta), u (lado do polegar = frente), n (palma, para o corpo)."""
    head = np.array(bone['head'], np.float64)
    d = np.array(bone['tail'], np.float64) - head
    d /= np.linalg.norm(d)
    u = np.array([0.0, -1.0, 0.0]) + d * d[1]
    u /= np.linalg.norm(u)
    n = np.cross(d, u)
    n *= -np.sign(n[0] * head[0]) or 1.0
    return head, d, u, n / np.linalg.norm(n)


def _axis_rot(axis: np.ndarray, deg: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    a = np.radians(deg)
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * kx @ kx


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Menor rotação que leva a direção `a` na direção `b`."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    axis = np.cross(a, b)
    if np.linalg.norm(axis) < 1e-9:
        return np.eye(3)
    return _axis_rot(axis, np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def _build_fingers(prims: list[dict], bones: list[dict], cfg: dict) -> list[dict]:
    """Ossos de dedo nas duas mãos, pesos próprios e mão já fechada (a pose curvada vira o repouso).

    cfg: {"b": plano da mão, "lista": [{"nome", "juntas": [[u, d], ...], "curva": [graus]}]},
    em metros nos eixos de `_hand_frame` a partir da cabeça do osso Hand. No lugar de "curva",
    "direcoes" [[u, d, n]] aponta cada falange para onde quiser (polegar) e
    "desloca" [u, d, n] empurra o dedo inteiro a partir da base.
    """
    bones = list(bones)
    plane = float(cfg['b'])
    for side in ('L', 'R'):
        hand = next(i for i, b in enumerate(bones) if b['name'] == f'Hand.{side}')
        head, d, u, n = _hand_frame(bones[hand])
        chains = []
        for f in cfg['lista']:
            # Cada junta é [u, d] no plano da mão, ou [u, d, n] quando o dedo sai do plano (polegar).
            pts = np.array([head + u * j[0] + d * j[1] + n * (j[2] if len(j) > 2 else plane) for j in f['juntas']])
            first = len(bones)
            for j in range(len(pts) - 1):
                bones.append({'name': f"{f['nome']}{j + 1}.{side}",
                              'parent': bones[first + j - 1]['name'] if j else f'Hand.{side}',
                              'head': pts[j].tolist(), 'tail': pts[j + 1].tolist()})
            if 'direcoes' in f:
                pose = [_rot_between(pts[j + 1] - pts[j], u * a + d * t + n * b)
                        for j, (a, t, b) in enumerate(f['direcoes'])]
            else:
                pose = [_axis_rot(np.cross(d, n), total) for total in np.cumsum(f['curva'])]
            # "abre": graus que o dedo inteiro desce para o lado do mindinho (negativo sobe)
            pose = [_axis_rot(np.cross(u, d), f.get('abre', 0.0)) @ r for r in pose]
            off = f.get('desloca', [0.0, 0.0, 0.0])
            chains.append((pts, first, pose, u * off[0] + d * off[1] + n * off[2]))

        for prim in prims:
            pos = prim['positions']
            rel = pos - head
            b, t, a = rel @ n, rel @ d, rel @ u
            hand_verts = np.flatnonzero((b > plane - 0.032) & (b < plane + 0.045) & (t > 0.0) & (t < 0.2)
                                        & (a > -0.005) & (a < 0.125) & (pos[:, 0] * head[0] > 0.13 * abs(head[0])))
            if not len(hand_verts):
                continue
            # A mão é rígida no osso Hand (os pesos nativos puxam antebraço e até a coxa),
            # com transição de 4 cm a partir do pulso. Pega a malha ligada à mão, não só a caixa,
            # para não deixar vértice vizinho preso ao quadril.
            uq, inv = np.unique(pos.round(5), axis=0, return_inverse=True)
            inv = inv.ravel()
            tris = inv[prim['indices'][: len(prim['indices']) // 3 * 3].reshape(-1, 3)]
            edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
            allowed, reach = np.zeros(len(uq), bool), np.zeros(len(uq), bool)
            allowed[inv] = (t > -0.06) & (rel @ n < 0.02) & (np.linalg.norm(rel - t[:, None] * d, axis=1) < 0.12)
            reach[inv[hand_verts]] = True
            edges = edges[allowed[edges].all(1)]
            before = 0
            while reach.sum() != before:
                before = reach.sum()
                reach[edges[reach[edges].any(1)].ravel()] = True
            arm = np.flatnonzero(reach[inv])
            body = {i for i, b_ in enumerate(bones) if b_['name'].split('.')[0] in ('Hips', 'Spine', 'UpperLeg', 'LowerLeg')}
            for v in arm:
                kv = float(np.clip(t[v] / 0.04, 0.0, 1.0))
                mix = {}
                for j, w in zip(prim['joints'][v], prim['weights'][v]):
                    if w > 0 and int(j) not in body:
                        mix[int(j)] = mix.get(int(j), 0.0) + float(w)
                own = sum(mix.values())
                mix = {j: w / own * (1.0 - kv) for j, w in mix.items()} if own else {}
                mix[hand] = mix.get(hand, 0.0) + (kv if own else 1.0)
                top = sorted(mix.items(), key=lambda it: -it[1])[:4]
                total = sum(w for _, w in top)
                for slot in range(4):
                    jid, w = top[slot] if slot < len(top) else (0, 0.0)
                    prim['joints'][v, slot], prim['weights'][v, slot] = jid, w / total
            # Dedo de cada vértice: a cadeia mais próxima.
            dist, along = [], []
            for pts, _, _, _ in chains:
                lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                best = np.full(len(hand_verts), np.inf)
                where = np.zeros(len(hand_verts))
                for j, length in enumerate(lengths):
                    axis = (pts[j + 1] - pts[j]) / length
                    raw = (pos[hand_verts] - pts[j]) @ axis
                    # A primeira e a última falange continuam para fora das pontas.
                    h = np.clip(raw, -np.inf if j == 0 else 0.0, np.inf if j == len(lengths) - 1 else length)
                    gap = np.linalg.norm(pos[hand_verts] - pts[j] - np.clip(h, 0.0, length)[:, None] * axis, axis=1)
                    closer = gap < best
                    best = np.where(closer, gap, best)
                    where = np.where(closer, lengths[:j].sum() + h, where)
                dist.append(best)
                along.append(where)
            owner = np.argmin(dist, axis=0)
            for ci, (pts, first, curl, _) in enumerate(chains):
                lengths = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                mine = (owner == ci) & (dist[ci] < 0.019) & (along[ci] > -0.008)
                verts, h = hand_verts[mine], along[ci][mine]
                if not len(verts):
                    continue
                joints = np.zeros((len(verts), 4), np.uint16)
                weights = np.zeros((len(verts), 4), np.float32)
                chain_ids = [hand] + [first + j for j in range(len(lengths))]
                starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
                # Mistura suave de ±6 mm em torno de cada junta.
                steps = np.stack([np.clip((h - x) / 0.012 + 0.5, 0.0, 1.0) for x in starts], 1)
                full = np.concatenate([np.ones((len(h), 1)), steps], 1)
                w = full - np.concatenate([full[:, 1:], np.zeros((len(h), 1))], 1)
                for k in range(len(h)):
                    top = np.argsort(-w[k])[:4]
                    for slot, c in enumerate(top):
                        joints[k, slot], weights[k, slot] = chain_ids[c], w[k, c]
                prim['joints'][verts] = joints
                prim['weights'][verts] = weights / weights.sum(1, keepdims=True)

        # Fecha a mão: mesma conta do skinning, aplicada ao repouso.
        for pts, first, curl, shift in chains:
            move = [(np.eye(3), shift)]
            for j, rot in enumerate(curl):
                prev_rot, prev_off = move[-1]
                joint = prev_rot @ pts[j] + prev_off
                move.append((rot, joint - rot @ pts[j]))
            for j in range(len(curl)):
                rot, off = move[j + 1]
                bone = bones[first + j]
                bone['head'] = (rot @ pts[j] + off).tolist()
                bone['tail'] = (rot @ pts[j + 1] + off).tolist()
            for prim in prims:
                ids = np.arange(first, first + len(curl))
                touched = np.flatnonzero((np.isin(prim['joints'], ids) & (prim['weights'] > 0)).any(1))
                if not len(touched):
                    continue
                src = prim['positions'][touched]
                normals = prim.get('normals_gltf')
                if normals is not None:
                    nb = normals[touched].astype(np.float64)
                    nb = np.column_stack([nb[:, 0], -nb[:, 2], nb[:, 1]])
                out, out_n = np.zeros_like(src), np.zeros_like(src)
                for slot in range(4):
                    jid = prim['joints'][touched, slot]
                    wgt = prim['weights'][touched, slot][:, None]
                    rots = np.tile(np.eye(3), (len(touched), 1, 1))
                    offs = np.zeros((len(touched), 3))
                    for j in range(len(curl)):
                        rots[jid == first + j], offs[jid == first + j] = move[j + 1]
                    out += wgt * (np.einsum('vij,vj->vi', rots, src) + offs)
                    if normals is not None:
                        out_n += wgt * np.einsum('vij,vj->vi', rots, nb)
                prim['positions'] = prim['positions'].copy()
                prim['positions'][touched] = out
                if normals is not None:
                    out_n /= np.maximum(np.linalg.norm(out_n, axis=1, keepdims=True), 1e-9)
                    new_n = normals.copy()
                    new_n[touched] = _blender_to_gltf(out_n)
                    prim['normals_gltf'] = new_n
    return bones


def _build_attachments(items: list[dict], bones: list[dict], mat_base: int, img_base: int):
    """Objetos rígidos (ex.: pistolas) presos 100% a um osso de mão.

    O objeto vem com o comprimento em +Y e o topo em +Z; o cano segue o osso e o topo aponta
    para a frente do personagem em repouso (vira para cima quando o braço aponta à frente).
    "gatilho" {"nome", "min", "max", "pivo"} (eixos do objeto): os vértices na caixa passam
    para um osso próprio, filho do osso da mão, que gira no pivô (puxar = girar no eixo X).
    "osso_arma" {"nome", "pivo"}: a arma inteira passa para um osso filho da mão, com cabeça no
    pivô (ex.: dentro do guarda-mato, onde fica o indicador), para girá-la no dedo; o gatilho vira filho dele.
    """
    prims_out, materials, images, new_bones = [], [], [], []
    for item in items:
        bone_i = next((i for i, b in enumerate(bones) if b['name'] == item['osso']), None)
        if bone_i is None:
            raise ValueError(f"anexo: osso {item['osso']!r} não existe")
        head = np.array(bones[bone_i]['head'], np.float64)
        fwd = np.array(bones[bone_i]['tail'], np.float64) - head
        fwd /= np.linalg.norm(fwd)
        up = np.array([0.0, -1.0, 0.0]) - fwd * -fwd[1]
        up /= np.linalg.norm(up)
        rot = np.column_stack([np.cross(fwd, up), fwd, up]) * float(item.get('escala', 1.0))
        if 'na_mao' in item:
            origin, d, u, n = _hand_frame(bones[bone_i])
            a, t, b = item['na_mao']
            palm = origin + u * a + d * t + n * b
        else:
            palm = head + fwd * float(item.get('palma', 0.055))
        grip = np.array(item.get('punho', [0.0, -0.025, -0.02]), np.float64)

        place = lambda q: palm + (np.asarray(q, np.float64) - grip) @ rot.T
        own = item.get('osso_arma')
        if own:
            pivot = np.array(own['pivo'], np.float64)
            bone_i = len(bones) + len(new_bones)
            new_bones.append({'name': own['nome'], 'parent': item['osso'],
                              'head': place(pivot).tolist(), 'tail': place(pivot - [0, 0, 0.02]).tolist()})
        trig = item.get('gatilho')
        if trig:
            pivot = np.array(trig['pivo'], np.float64)
            trig_i = len(bones) + len(new_bones)
            new_bones.append({'name': trig['nome'], 'parent': own['nome'] if own else item['osso'],
                              'head': place(pivot).tolist(), 'tail': place(pivot - [0, 0, 0.02]).tolist()})

        src_gltf, src_bin, prims = load_glb(_safe_under(ROOT / item['model'], MODELS_DIR))
        img = src_gltf['bufferViews'][src_gltf['images'][0]['bufferView']]
        start = img.get('byteOffset', 0)
        for prim in prims:
            n = prim['normals_gltf'].astype(np.float64)
            normals = np.column_stack([n[:, 0], -n[:, 2], n[:, 1]]) @ rot.T
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
            count = len(prim['positions'])
            joints = np.tile(np.array([bone_i, 0, 0, 0], np.uint16), (count, 1))
            weights = np.tile(np.array([1, 0, 0, 0], np.float32), (count, 1))
            if trig:
                # peso 1 na caixa e caindo até 0 numa faixa de "borda" m em volta (a malha é fundida)
                v = prim['positions']
                out = np.linalg.norm(np.maximum(np.subtract(trig['min'], v), 0) + np.maximum(v - trig['max'], 0), axis=1)
                w = np.clip(1.0 - out / float(trig.get('borda', 0.003)), 0.0, 1.0)
                hit = w > 0
                joints[hit, 1], joints[hit, 0] = bone_i, trig_i
                weights[hit, 0], weights[hit, 1] = w[hit], 1.0 - w[hit]
            prims_out.append(dict(
                prim,
                positions=place(prim['positions']),
                normals_gltf=_blender_to_gltf(normals),
                joints=joints,
                weights=weights,
                material=None,
                material_extra=mat_base + len(materials),
            ))
        materials.append({
            'name': f"anexo_{item['osso']}",
            'pbrMetallicRoughness': {'metallicFactor': 0.3, 'roughnessFactor': 0.5},
            '_extra_image': img_base + len(images),
        })
        images.append(bytes(src_bin[start:start + img['byteLength']]))
    return prims_out, materials, images, new_bones


def rig_native(spec_path: str | Path, out_dir: Path | None = None) -> dict:
    """Cria rig completo em Python puro (sem Blender) a partir de uma spec .rig.json."""
    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text(encoding='utf-8-sig'))
    name = _check_name(spec['name'])

    model_rel = spec['model']
    model_path = (ROOT / model_rel).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"modelo não encontrado: {model_path}")

    ext = model_path.suffix.lower()
    if ext == '.glb':
        src_gltf, src_bin, prims = load_glb(model_path)
    elif ext == '.obj':
        src_gltf, src_bin, prims = load_obj(model_path, up_axis=spec.get('up', 'z'))
    else:
        raise ValueError(
            f"modo sem Blender suporta .glb e .obj (recebido '{ext}'); "
            "para .fbx/.blend use sem --sem-blender ou converta para .glb"
        )

    bones = resolve_bones(spec)
    smooth_iters = int(spec['smooth_iters']) if 'smooth_iters' in spec else None
    smooth_alpha = float(spec.get('smooth_alpha', 0.45))
    falloff_power = float(spec['falloff_power']) if 'falloff_power' in spec else None

    # Calcula skinning do corpo ANTES de anexar ossos/placas de olho (olhos não deformam o rosto)
    total_verts = 0
    for prim in prims:
        joints, weights = compute_skin_weights(
            prim['positions'],
            prim['indices'],
            bones,
            smooth_iters=smooth_iters,
            smooth_alpha=smooth_alpha,
            falloff_power=falloff_power,
        )
        prim['joints'] = joints
        prim['weights'] = weights
        total_verts += len(prim['positions'])

    if spec.get('dedos'):
        bones = _build_fingers(prims, bones, spec['dedos'])

    extra_materials = None
    extra_images = None
    if spec.get('olhos'):
        eye_bones, eye_prims, extra_materials, extra_images = _build_zzz_eyes(prims, bones, spec['olhos'])
        bones = bones + eye_bones
        prims = prims + eye_prims
        total_verts += sum(len(p['positions']) for p in eye_prims)

    if spec.get('anexos'):
        extra_materials, extra_images = extra_materials or [], extra_images or []
        att, mats, imgs, att_bones = _build_attachments(spec['anexos'], bones, len(extra_materials), len(extra_images))
        bones = bones + att_bones
        prims = prims + att
        extra_materials = extra_materials + mats
        extra_images = extra_images + imgs
        total_verts += sum(len(p['positions']) for p in att)

    target_dir = (out_dir or MODELS_DIR).resolve()
    out_path = _safe_under(target_dir / f'{name}.glb', target_dir)
    if out_path.exists() and not spec.get('overwrite'):
        raise FileExistsError(f"{out_path} já existe; use outro name ou \"overwrite\": true")

    export_rigged_glb(
        out_path, prims, bones, src_gltf, src_bin, name,
        extra_materials=extra_materials, extra_images=extra_images,
    )
    prof_path = write_profile(out_path, bones)
    return {
        'output': out_path,
        'profile': prof_path,
        'bones': len(bones),
        'vertices': total_verts,
        'primitives': len(prims),
    }
