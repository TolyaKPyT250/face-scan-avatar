# -*- coding: utf-8 -*-
"""Проверка: двигает ли shape key jawOpen вершины в .blend (evaluated mesh)."""
import bpy, numpy as np

fm = bpy.data.objects["FaceMesh"]
sk = fm.data.shape_keys
print("shape keys:", len(sk.key_blocks) - 1 if sk else 0)
kb = sk.key_blocks.get("jawOpen")
print("jawOpen exists:", kb is not None, "value before:", kb.value if kb else None)

def eval_verts():
    dg = bpy.context.evaluated_depsgraph_get()
    ev = fm.evaluated_get(dg)
    me = ev.to_mesh()
    v = np.array([list(x.co) for x in me.vertices])
    ev.to_mesh_clear()
    return v

v0 = eval_verts()
kb.value = 1.0
bpy.context.view_layer.update()
v1 = eval_verts()
delta = np.linalg.norm(v1 - v0, axis=1)
print("max delta:", float(delta.max()), "n moved >1e-5:", int((delta > 1e-5).sum()))
idx = int(np.argmax(delta))
print("max delta vertex:", idx, "at", v0[idx], "->", v1[idx])
# проверим, что все модификаторы включены
print("modifiers:", [(m.name, m.type, m.show_render, m.show_viewport) for m in fm.modifiers])
