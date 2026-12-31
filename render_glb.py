# -*- coding: utf-8 -*-
"""Быстрый просмотр GLB: все примитивы всех мешей с материалами, текстурами, морфами.

Использование: python render_glb.py <glb> <out.jpg> [view]
view: front | q | side | back | under | mouth
"""
import os, sys, json, struct
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softrender import look_rotation, rasterize, vertex_normals

CT = {5120: ("i1", 1), 5121: ("u1", 1), 5122: ("i2", 2), 5123: ("u2", 2), 5125: ("u4", 4), 5126: ("f4", 4)}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_glb(path):
    raw = open(path, "rb").read()
    magic, ver, total = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and ver == 2
    off = 12
    jl, jt = struct.unpack("<II", raw[off:off + 8]); off += 8
    js = json.loads(raw[off:off + jl]); off += jl
    bl, bt = struct.unpack("<II", raw[off:off + 8]); off += 8
    return js, raw[off:off + bl]


def acc(js, b, i):
    a = js["accessors"][i]
    bv = js["bufferViews"][a["bufferView"]]
    dt, sz = CT[a["componentType"]]
    nc = NC[a["type"]]
    arr = np.frombuffer(b, dtype=np.dtype("<" + dt), count=a["count"] * nc, offset=bv.get("byteOffset", 0))
    return arr.reshape(a["count"], nc) if nc > 1 else arr


def _node_world(js):
    """translation-только иерархия (у наших GLB так)."""
    nodes = js["nodes"]
    world = {}

    def visit(i, off):
        n = nodes[i]
        t = np.array(n.get("translation", [0, 0, 0]), np.float64) + off
        world[i] = t
        for c in n.get("children", []):
            visit(c, t)

    for s in js["scenes"][0]["nodes"]:
        visit(s, np.zeros(3))
    return world


def collect(js, b, morph=None):
    """-> список частей: dict(name, P(N,3), tris(F,3), Nrm, uv|None, color(None|(3,)), tex|None (H,W,3))."""
    world = _node_world(js)
    images = []
    for im in js.get("images", []):
        bv = js["bufferViews"][im["bufferView"]]
        raw = b[bv.get("byteOffset", 0): bv.get("byteOffset", 0) + bv["byteLength"]]
        images.append(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR))
    parts = []
    for ni, n in enumerate(js["nodes"]):
        if "mesh" not in n:
            continue
        mesh = js["meshes"][n["mesh"]]
        tnames = (mesh.get("extras") or {}).get("targetNames") or []
        for pi, pr in enumerate(mesh["primitives"]):
            P = acc(js, b, pr["attributes"]["POSITION"]).astype(np.float64) + world.get(ni, 0)
            if morph and pr.get("targets"):
                for tn, w in morph.items():
                    if tn in tnames and w != 0.0:
                        P = P + acc(js, b, pr["targets"][tnames.index(tn)]["POSITION"]).astype(np.float64) * w
            idx = acc(js, b, pr["indices"]).astype(np.int64).reshape(-1, 3)
            mat = js["materials"][pr["material"]] if "material" in pr else {}
            col = None
            tex = None
            uv = None
            pbr = mat.get("pbrMetallicRoughness", {})
            if "baseColorFactor" in pbr:
                col = np.array(pbr["baseColorFactor"][:3], np.float32)
            if "baseColorTexture" in pbr:
                ti = js["textures"][pbr["baseColorTexture"]["index"]]
                tex = images[ti["source"]][..., ::-1].astype(np.float32) / 255.0  # BGR->RGB
                uv = acc(js, b, pr["attributes"]["TEXCOORD_0"]).astype(np.float32)
            Nrm = vertex_normals(P, idx)
            parts.append(dict(name="%s/%s" % (mesh.get("name", "mesh"), mat.get("name", pi)), P=P, tris=idx, Nrm=Nrm, uv=uv, color=col, tex=tex, mat=mat.get("name", "")))
    return parts


def render_parts(parts, W=560, H=560, yaw=0.0, pitch=0.0, center=None, scale=None, bg=(0.10, 0.10, 0.11), light=(0.3, 0.35, 0.9), ambient=0.55):
    if center is None:
        allp = np.vstack([p["P"] for p in parts])
        center = (allp.min(0) + allp.max(0)) / 2
    if scale is None:
        allp = np.vstack([p["P"] for p in parts])
        scale = 0.86 * min(W, H) / (allp.max(0) - allp.min(0)).max()
    Rm = look_rotation(yaw, pitch)
    L = np.array(light, float); L /= np.linalg.norm(L)
    gcol = np.broadcast_to(np.array(bg, np.float32), (H, W, 3)).copy()
    gz = np.full((H, W), np.inf, np.float32)
    for p in parts:
        P = p["P"]
        Vc = (P - center) @ Rm.T
        xy = np.stack([W / 2 + scale * Vc[:, 0], H / 2 - scale * Vc[:, 1]], 1)
        depth = -Vc[:, 2]
        vn = p["Nrm"] @ Rm.T
        ab, zb, mask = rasterize(xy, depth, vn, p["tris"], W, H)
        if not mask.any():
            continue
        shade = ambient + (1 - ambient) * np.clip((ab @ L) * 0.5 + 0.5, 0, 1)
        if p["tex"] is not None and p["uv"] is not None:
            th, tw = p["tex"].shape[:2]
            uvb, _, _ = rasterize(xy, depth, p["uv"] * np.array([tw, th], np.float32), p["tris"], W, H)
            mx = np.clip(uvb[..., 0] - 0.5, 0, tw - 1).astype(np.float32)
            my = np.clip(uvb[..., 1] - 0.5, 0, th - 1).astype(np.float32)
            col = cv2.remap(p["tex"], mx, my, cv2.INTER_LINEAR)
        else:
            c = p["color"] if p["color"] is not None else np.array([0.8, 0.8, 0.8], np.float32)
            col = np.broadcast_to(c, (H, W, 3)).copy().astype(np.float32)
        img = col * shade[..., None]
        vis = mask & (zb < gz)
        gcol[vis] = img[vis]
        gz[vis] = zb[vis]
    return (np.clip(gcol, 0, 1)[..., ::-1] * 255).astype(np.uint8)


def main():
    path = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    js, b = load_glb(path)
    parts = collect(js, b)
    print("parts:", [(p["name"], len(p["P"])) for p in parts])
    # голова крупно
    allp = np.vstack([p["P"] for p in parts if "Body" not in p["name"]])
    center = np.array([0.0, 0.0, 0.0])
    scale = 0.8 * 560 / 0.24
    views = [(0, 0, "front"), (35, 0, "q"), (90, 0, "side"), (180, 0, "back"), (0, -35, "under"), (25, 15, "topq")]
    tiles = []
    for yaw, pitch, nm in views:
        img = render_parts(parts, 560, 560, yaw, pitch, center=center, scale=scale)
        cv2.putText(img, nm, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(img)
    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    if out:
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(out)
        print("saved", out)
    else:
        cv2.imshow("glb", sheet); cv2.waitKey(0)


if __name__ == "__main__":
    main()
