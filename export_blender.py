# -*- coding: utf-8 -*-
"""Конвертация GLB аватара в .blend (Blender) и .fbx (Unity) через bpy (Blender как Python-модуль).

Использование:
  python export_blender.py [--] <glb> [<out_dir>]
"""
import os, sys


def convert(glb, out_dir=None):
    import bpy
    glb = os.path.abspath(glb)
    out_dir = os.path.abspath(out_dir or os.path.dirname(glb))
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(glb))[0]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb)
    # glTF-импортёр создаёт служебную Icosphere (shape кости) — убираем, чтобы не попадала в .blend/.fbx
    for o in list(bpy.data.objects):
        if o.name.startswith("Icosphere"):
            bpy.data.objects.remove(o, do_unlink=True)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    print("=== Blender import report ===")
    print("objects:", [o.name for o in bpy.data.objects])
    for o in meshes:
        sk = o.data.shape_keys
        print(" mesh %-12s verts=%d polys=%d mats=%s shape_keys=%s" % (
            o.name, len(o.data.vertices), len(o.data.polygons),
            [m.name for m in o.data.materials if m], (len(sk.key_blocks) - 1) if sk else 0))
        if sk and len(sk.key_blocks) > 1:
            print("   key names:", [kb.name for kb in sk.key_blocks[:8]], "...")
    for a in arms:
        print(" armature %s bones=%s" % (a.name, [b.name for b in a.data.bones]))
    print("materials:", [m.name for m in bpy.data.materials])
    print("images:", [(im.name, im.size[0], im.size[1]) for im in bpy.data.images if im.size[0] > 0])

    blend_path = os.path.join(out_dir, base + ".blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print("saved", blend_path)

    fbx_path = os.path.join(out_dir, base + ".fbx")
    kw = dict(filepath=fbx_path, use_selection=False, add_leaf_bones=False,
              mesh_smooth_type="FACE", path_mode="COPY", embed_textures=True)
    try:
        bpy.ops.export_scene.fbx(bake_anim=True, **kw)
    except TypeError:
        bpy.ops.export_scene.fbx(**kw)
    print("saved", fbx_path)

    # самопроверка: читаем FBX обратно в пустую сцену
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=fbx_path)
    m2 = [o for o in bpy.data.objects if o.type == "MESH"]
    a2 = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    print("FBX re-import: meshes=%d armatures=%d" % (len(m2), len(a2)))
    for o in m2:
        sk = o.data.shape_keys
        print("  %-12s shape_keys=%s verts=%d" % (o.name, (len(sk.key_blocks) - 1) if sk else 0, len(o.data.vertices)))
    return blend_path, fbx_path


if __name__ == "__main__":
    args = sys.argv
    args = args[args.index("--") + 1:] if "--" in args else args[1:]
    glb = args[0] if len(args) > 0 else r"D:\face-scan\profiles\Толик (основное)\avatar_rigged.glb"
    out_dir = args[1] if len(args) > 1 else os.path.dirname(glb)
    convert(glb, out_dir)
