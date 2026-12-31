# -*- coding: utf-8 -*-
"""Проверка avatar_rigged.blend в настоящем Blender (headless): объекты, shape keys, арматура,
рендер спереди (нейтраль и открытый рот) через Workbench."""
import bpy, sys, os, math
from mathutils import Vector

out_dir = r"D:\face-scan\train_out"
print("=== BLENDER", bpy.app.version_string, "===")
for o in bpy.data.objects:
    info = o.type
    if o.type == "MESH":
        sk = o.data.shape_keys
        nk = (len(sk.key_blocks) - 1) if sk else 0
        info += " verts=%d polys=%d shape_keys=%d mats=%s mods=%s" % (
            len(o.data.vertices), len(o.data.polygons), nk,
            [m.name for m in o.data.materials if m], [m.type for m in o.modifiers])
    print(" obj:", o.name, info)
for a in bpy.data.objects:
    if a.type == "ARMATURE":
        print(" bones:", [b.name for b in a.data.bones])

# --- камера и свет
sc = bpy.context.scene
cam_data = bpy.data.cameras.new("Cam"); cam = bpy.data.objects.new("Cam", cam_data)
sc.collection.objects.link(cam); sc.camera = cam
cam_data.lens = 50
target = Vector((0.0, 0.0, -0.02))  # z-up в Blender: y модели = z Blender? импорт glTF конвертирует оси
# Найдём центр головы по FaceMesh
fm = bpy.data.objects.get("FaceMesh")
if fm:
    bb = [fm.matrix_world @ Vector(c) for c in fm.bound_box]
    mn = Vector((min(v.x for v in bb), min(v.y for v in bb), min(v.z for v in bb)))
    mx = Vector((max(v.x for v in bb), max(v.y for v in bb), max(v.z for v in bb)))
    print("FaceMesh bbox world:", mn, mx)
    target = (mn + mx) / 2
    head_h = max(mx.z - mn.z, 0.01)
    d = head_h * 3.2
    # камера перед лицом: у glTF +Z вперёд; при импорте Blender Y=+Z_gltf? ставим по направлению на −Y/−Z
    cam.location = target + Vector((0.0, -d * 0.75, d * 0.62))  # проверим, скорректируем если пусто
direction = target - cam.location
cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()

sc.render.engine = 'BLENDER_WORKBENCH'
try:
    sc.display.shading.light = 'STUDIO'
    sc.display.shading.color_type = 'TEXTURE'
    sc.display.shading.show_specular_highlight = False
except Exception as e:
    print("shading cfg:", e)
sc.render.resolution_x = 600; sc.render.resolution_y = 700
sc.render.filepath = os.path.join(out_dir, "blender_check_neutral.png")
bpy.ops.render.render(write_still=True)
print("rendered", sc.render.filepath)

# открытый рот
if fm and fm.data.shape_keys:
    kb = fm.data.shape_keys.key_blocks.get("jawOpen")
    if kb:
        kb.value = 1.0
        for im in bpy.data.objects:
            if im.type == "MESH" and im.data.shape_keys:
                k2 = im.data.shape_keys.key_blocks.get("jawOpen")
                if k2: k2.value = 1.0
        sc.render.filepath = os.path.join(out_dir, "blender_check_jawopen.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
print("BLENDER CHECK DONE")
