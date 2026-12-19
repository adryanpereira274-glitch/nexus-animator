# Conversão única .blend/.fbx -> .glb para o motor nativo (Rust). Rodado por: mvp blender export-glb models/x.blend
# Grava models/x.glb (pose de repouso, sem animação) e models/x.glb.bones.json (cabeça/cauda exatas de cada osso).
import bpy, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
src = open(os.path.join(ROOT, 'compile.py'), encoding='utf-8').read().split('\narg = sys.argv[')[0]
exec(compile(src, 'compile.py', 'exec'), globals())
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # o compile.py redefine ROOT

model = sys.argv[sys.argv.index('--') + 1]
sc, arm = load(model)
if any(abs(v - (1.0 if i % 5 == 0 else 0.0)) > 1e-6 for i, v in enumerate(x for row in arm.matrix_world for x in row)):
    sys.exit("ERRO: armature com transform diferente de identidade; aplique a transform no Blender")
arm.animation_data_clear()
for pb in arm.pose.bones:
    pb.matrix_basis.identity()
out = os.path.splitext(os.path.join(ROOT, model))[0] + '.glb'
bpy.ops.export_scene.gltf(filepath=out, export_format='GLB', export_animations=False, export_cameras=False,
                          export_lights=False, export_skins=True,
                          export_all_influences=True)  # >4 pesos por vértice (roupa); o viewer usa só JOINTS_0
bones = {b.name: {'head': list(b.head_local), 'tail': list(b.tail_local)} for b in arm.data.bones}
if 'cloth' in arm.data:  # física light (Roupa_*): quadril, cápsulas das pernas
    bones['_cloth'] = arm.data['cloth']
with open(out + '.bones.json', 'w', encoding='utf-8') as f:
    json.dump(bones, f, indent=1)
print(f"OK {out}: {len(arm.data.bones)} ossos")
