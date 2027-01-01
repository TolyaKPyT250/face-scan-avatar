# -*- coding: utf-8 -*-
"""Проверка собранных GLB: парсинг, структурные проверки, рендер базового состояния,
морф-целей и кадра анимации (включая поворот глазных яблок из клипа)."""
import os, json, struct, sys, argparse
import numpy as np
import cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from softrender import render

ROOT = os.path.dirname(os.path.abspath(__file__))
CT = {5120: ("i1", 1), 5121: ("u1", 1), 5122: ("i2", 2), 5123: ("u2", 2), 5125: ("u4", 4), 5126: ("f4", 4)}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def load_glb(path):
    raw = open(path, "rb").read()
    magic, ver, total = struct.unpack("<III", raw[:12])
    assert magic == 0x46546C67 and ver == 2 and total == len(raw)
    off = 12
    jl, jt = struct.unpack("<II", raw[off:off + 8]); off += 8
    js = json.loads(raw[off:off + jl]); off += jl
    bl, bt = struct.unpack("<II", raw[off:off + 8]); off += 8
    assert bt == 0x004E4942
    binbuf = raw[off:off + bl]
    return js, binbuf

def acc(js, binbuf, idx):
    a = js["accessors"][idx]
    bv = js["bufferViews"][a["bufferView"]]
    dt, sz = CT[a["componentType"]]
    nc = NC[a["type"]]
    cnt = a["count"]
    arr = np.frombuffer(binbuf, dtype=np.dtype("<" + dt), count=cnt * nc, offset=bv["byteOffset"])
    if nc > 1:
        arr = arr.reshape(cnt, nc)
    return arr

def check(path):
    js, binbuf = load_glb(path)
    print("==", os.path.basename(path), "size %.2f MB" % ((len(json.dumps(js)) + len(binbuf)) / 1e6))
    assert js["buffers"][0]["byteLength"] == len(binbuf), "buffer size mismatch"
    # все bufferView в пределах
    for i, bv in enumerate(js["bufferViews"]):
        assert bv["byteOffset"] + bv["byteLength"] <= len(binbuf), "bv %d out of range" % i
    # аксессоры: min/max для POSITION, размеры
    for ai, a in enumerate(js["accessors"]):
        bv = js["bufferViews"][a["bufferView"]]
        dt, sz = CT[a["componentType"]]
        need = a["count"] * NC[a["type"]] * sz
        assert need <= bv["byteLength"] + 3, "acc %d size %d > bv %d" % (ai, need, bv["byteLength"])
        if a["type"] == "VEC3" and a["componentType"] == 5126 and "min" in a:
            assert len(a["min"]) == 3 and len(a["max"]) == 3
    m = js["meshes"][0]
    print("  primitives:", len(m["primitives"]), "morph targets:", len(m["primitives"][0]["targets"]),
          "targetNames:", len(m["extras"]["targetNames"]))
    print("  nodes:", [n["name"] for n in js["nodes"]], "skin joints:", js["skins"][0]["joints"])
    prim = m["primitives"][0]
    P = acc(js, binbuf, prim["attributes"]["POSITION"]).astype(np.float64)
    J = acc(js, binbuf, prim["attributes"]["JOINTS_0"])
    Wt = acc(js, binbuf, prim["attributes"]["WEIGHTS_0"]).astype(np.float64)
    print("  face verts:", len(P), "weight sums min/max: %.4f %.4f" % (Wt.sum(1).min(), Wt.sum(1).max()),
          "joints max:", int(J.max()))
    assert np.allclose(Wt.sum(1), 1.0, atol=1e-4)
    assert J.max() < len(js["skins"][0]["joints"])
    ind = acc(js, binbuf, prim["indices"]).reshape(-1, 3)
    assert ind.max() < len(P)

    # Face scan contract is mandatory for both full avatars and head-only exports.
    has_body_mesh = len(js.get("meshes", [])) > 1 and js["meshes"][1].get("name") == "BodyMesh"
    head_only = bool(m.get("extras", {}).get("headOnly", False))
    if has_body_mesh or head_only:
        assert len(js["skins"][0]["joints"]) == 54, "expected 54 humanoid + face joints"
        assert len(m["extras"]["targetNames"]) == 44, "face morph target contract changed"
        assert len(P) == 1790, "FaceSkin vertex count changed"
        assert len(ind) == 3416, "FaceSkin triangle count changed"
        if head_only:
            assert len(js.get("meshes", [])) == 1, "head-only GLB must not contain BodyMesh"
            assert not any(node.get("name") == "Body" and "mesh" in node for node in js["nodes"]), "head-only GLB contains a visible Body node"
            print("  head-only contract OK: 54 joints, 44 morphs, FaceSkin 1790 verts / 3416 tris")
        else:
            print("  avatar contract OK: 54 joints, 44 morphs, FaceSkin 1790 verts / 3416 tris")

    # Проверяем JOINTS/WEIGHTS на всех примитивах, включая новое тело и пальцы.
    joint_count = len(js["skins"][0]["joints"])
    for mesh_i, mesh in enumerate(js["meshes"]):
        for prim_i, pr in enumerate(mesh["primitives"]):
            attrs = pr["attributes"]
            if "JOINTS_0" not in attrs:
                continue
            jj = acc(js, binbuf, attrs["JOINTS_0"])
            ww = acc(js, binbuf, attrs["WEIGHTS_0"]).astype(np.float64)
            assert jj.shape == ww.shape and jj.shape[1] == 4
            assert int(jj.max()) < joint_count
            assert np.all(np.isfinite(ww)) and np.all(ww >= 0.0)
            assert np.allclose(ww.sum(1), 1.0, atol=1e-4), (mesh_i, prim_i)
    print("  skin weights check OK for all meshes")

    # Проверяем inverse-bind matrices для всех суставов по мировой bind-позе.
    # Текущий риг использует только translation в rest pose, поэтому суммируем
    # локальные translations по родительской цепочке.
    nodes = js["nodes"]
    parent = {}
    for ni, node in enumerate(nodes):
        for child in node.get("children", []):
            parent[int(child)] = ni

    world_cache = {}
    def world_translation(ni):
        if ni in world_cache:
            return world_cache[ni]
        local = np.asarray(nodes[ni].get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
        value = world_translation(parent[ni]) + local if ni in parent else local
        world_cache[ni] = value
        return value

    joint_nodes = js["skins"][0]["joints"]
    ibm = acc(js, binbuf, js["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    assert len(ibm) == len(joint_nodes)
    for j, ni in enumerate(joint_nodes):
        Mw = np.eye(4); Mw[:3, 3] = world_translation(int(ni))
        assert np.allclose(Mw @ ibm[j], np.eye(4), atol=1e-5), "IBM mismatch joint %d node %d" % (j, ni)
    print("  skin bind-pose check OK (%d joints)" % len(joint_nodes))
    anim = js.get("animations", [])
    if anim:
        a0 = anim[0]
        print("  animation:", a0["name"], "channels:", [(c["target"]["node"], c["target"]["path"]) for c in a0["channels"]])
        s0 = a0["samplers"][0]
        t = acc(js, binbuf, s0["input"]); w = acc(js, binbuf, s0["output"])
        M = len(prim["targets"])
        assert len(w) == len(t) * M, (len(w), len(t), M)
        assert np.all(np.diff(t) > 0)
        print("  anim keys:", len(t), "t %.2f..%.2f s, weights %d x %d" % (t[0], t[-1], len(t), M))
    return js, binbuf


def geom_from_glb(js, binbuf):
    m = js["meshes"][0]
    Vs, tris, uvs = [], [], []
    off = 0
    T = 0
    for pi, pr in enumerate(m["primitives"]):
        P = acc(js, binbuf, pr["attributes"]["POSITION"]).astype(np.float64)
        UV = acc(js, binbuf, pr["attributes"]["TEXCOORD_0"]).astype(np.float32)
        idx = acc(js, binbuf, pr["indices"]).astype(np.int64).reshape(-1, 3)
        Vs.append(P); uvs.append(UV); tris.append(idx + off)
        off += len(P)
    return np.vstack(Vs), np.vstack(tris), np.vstack(uvs)

def load_tex(js, binbuf, i):
    bv = js["bufferViews"][js["images"][i]["bufferView"]]
    raw = binbuf[bv["byteOffset"]:bv["byteOffset"] + bv["byteLength"]]
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

def make_combo_tex(js, binbuf, face_tex, eye_tex):
    hf, wf = face_tex.shape[:2]
    he, we = eye_tex.shape[:2]
    T = np.zeros((hf, wf + we, 3), np.uint8)
    T[:, :wf] = face_tex
    T[:he, wf:] = eye_tex
    return T, wf, we, he, hf

def uv_combo(js, binbuf, wf, we, he, hf):
    """UV лица масштабировать под расширенный атлас, UV глаз перевести в правую полосу,
    полость рта направить в тёмную точку (зрачок)."""
    m = js["meshes"][0]
    out = []
    for pi, pr in enumerate(m["primitives"]):
        UV = acc(js, binbuf, pr["attributes"]["TEXCOORD_0"]).astype(np.float32).copy()
        if pi == 0:
            UV[:, 0] = UV[:, 0] * wf / (wf + we)
        elif pi in (1, 2):
            UV[:, 0] = (wf + UV[:, 0] * we) / (wf + we)
            UV[:, 1] = UV[:, 1] * he / hf
        else:
            UV[:] = [(wf + 0.5 * we) / (wf + we), 0.01 * he / hf]
        out.append(UV)
    return np.vstack(out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Проверка анимированного и rigged GLB")
    parser.add_argument("--animated", default=os.path.join(ROOT, "face_head_animated.glb"),
                        help="путь к GLB с анимацией")
    parser.add_argument("--rigged", default=os.path.join(ROOT, "face_head_rigged.glb"),
                        help="путь к GLB без анимации")
    args = parser.parse_args()
    path = os.path.abspath(args.animated)
    rigged_path = os.path.abspath(args.rigged)
    js, binbuf = check(path)
    js2, binbuf2 = check(rigged_path)
    assert "animations" not in js2
    print("rigged.glb has no animation — OK")

    # ---------- геометрия и текстура для рендера
    V, tris, _ = geom_from_glb(js, binbuf)
    face_tex = load_tex(js, binbuf, 0); eye_tex = load_tex(js, binbuf, 1)
    T, wf, we, he, hf = make_combo_tex(js, binbuf, face_tex, eye_tex)
    uv = uv_combo(js, binbuf, wf, we, he, hf)
    prim = js["meshes"][0]["primitives"][0]
    names = js["meshes"][0]["extras"]["targetNames"]
    targets = np.stack([acc(js, binbuf, t["POSITION"]).astype(np.float64) for t in prim["targets"]])  # (M,N,3)
    Nf = len(prim["targets"]) and len(acc(js, binbuf, prim["attributes"]["POSITION"]))
    base_c = (V.min(0) + V.max(0)) / 2
    base_s = 0.86 * 640 / (V.max(0) - V.min(0)).max()

    def shot(weights=None, yaw=0, pitch=0, eye_rot=None, title=""):
        Vv = V.copy()
        if weights:
            Vv[:Nf] += sum(targets[names.index(n)] * val for n, val in weights.items())
        if eye_rot is not None:
            for pi, q in eye_rot.items():
                pr = js["meshes"][0]["primitives"][pi]
                n0 = len(acc(js, binbuf, js["meshes"][0]["primitives"][0]["attributes"]["POSITION"]))
                n1 = len(acc(js, binbuf, pr["attributes"]["POSITION"]))
                sl = slice(n0, n0 + n1) if pi == 1 else slice(n0 + len(acc(js, binbuf, js["meshes"][0]["primitives"][1]["attributes"]["POSITION"])), n0 + len(acc(js, binbuf, js["meshes"][0]["primitives"][1]["attributes"]["POSITION"])) + n1)
                c = Vv[sl].mean(0)
                x, y, z, w = q
                Rm = np.array([[1 - 2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                               [2*(x*y+z*w), 1 - 2*(x*x+z*z), 2*(y*z-x*w)],
                               [2*(x*z-y*w), 2*(y*z+x*w), 1 - 2*(x*x+y*y)]])
                Vv[sl] = (Vv[sl] - c) @ Rm.T + c
        img, _ = render(Vv, tris, W=520, H=680, yaw=yaw, pitch=pitch, scale=base_s, center=base_c,
                        tex=T, uv=uv, ambient=0.55)
        cv2.putText(img, title, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        return img

    # базовое состояние с разных ракурсов
    imgs = [shot(None, yaw=yw, pitch=pt, title="base y%d p%d" % (yw, pt)) for yw, pt in ((0, 0), (35, 0), (-35, 5), (75, 0))]
    cv2.imencode(".jpg", np.hstack(imgs), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(ROOT, "preview_final_base.jpg"))

    tests = [({}, "neutral"), ({"jawOpen": 1.0}, "jawOpen 1.0"), ({"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0}, "smile L+R"),
             ({"eyeBlinkLeft": 1.0, "eyeBlinkRight": 1.0}, "eyeBlink L+R"), ({"browInnerUp": 1.0}, "browInnerUp"),
             ({"mouthPucker": 1.0}, "mouthPucker"), ({"mouthFunnel": 1.0}, "mouthFunnel"),
             ({"mouthRight": 1.0}, "mouthRight"), ({"jawOpen": 0.6, "mouthSmileLeft": 0.6, "mouthSmileRight": 0.6, "eyeWideLeft": 0.5, "eyeWideRight": 0.5}, "combo")]
    imgs = [shot(w, title=t) for w, t in tests]
    sheet = np.vstack([np.hstack(imgs[:3]), np.hstack(imgs[3:6]), np.hstack(imgs[6:9])])
    sheet = cv2.resize(sheet, (sheet.shape[1] // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(ROOT, "preview_morphs.jpg"))
    print("wrote preview_final_base.jpg, preview_morphs.jpg")

    # ---------- кадр анимации
    anim = js["animations"][0]
    s_w = anim["samplers"][0]
    t = acc(js, binbuf, s_w["input"]); W = acc(js, binbuf, s_w["output"]).reshape(len(t), len(names))
    s_l = anim["samplers"][1]; s_r = anim["samplers"][2]
    ql = acc(js, binbuf, s_l["output"]); qr = acc(js, binbuf, s_r["output"])
    # выберем кадр с максимальной суммой весов (самая выразительная мимика)
    k = int(np.argmax(W.sum(1)))
    print("animation frame k=%d t=%.2f s: jawOpen=%.2f, mouthPucker=%.2f, blink L/R=%.2f/%.2f, top=%s" % (
        k, t[k], W[k, names.index("jawOpen")], W[k, names.index("mouthPucker")],
        W[k, names.index("eyeBlinkLeft")], W[k, names.index("eyeBlinkRight")],
        [(names[i], round(float(W[k, i]), 2)) for i in np.argsort(-W[k])[:5]]))
    wd = {names[i]: float(W[k, i]) for i in range(len(names)) if W[k, i] > 0.01}
    im1 = shot(wd, yaw=0, pitch=0, title="anim t=%.2f s (frame %d)" % (t[k], k))
    # Находим каналы вращения глаз по именам костей, а не по индексам сэмплеров:
    # в разных экспортёрах порядок каналов jaw/eyes может отличаться.
    node_names = [str(n.get("name", "")).lower().replace("_", "") for n in js["nodes"]]
    left_eye_nodes = {i for i, n in enumerate(node_names) if n in ("lefteye", "eyeleft")}
    right_eye_nodes = {i for i, n in enumerate(node_names) if n in ("righteye", "eyeright")}
    eye_samplers = {}
    for channel in anim.get("channels", []):
        target = channel.get("target", {})
        if target.get("path") != "rotation":
            continue
        node_id = int(target.get("node", -1))
        if node_id in left_eye_nodes:
            eye_samplers["left"] = anim["samplers"][int(channel["sampler"])]
        elif node_id in right_eye_nodes:
            eye_samplers["right"] = anim["samplers"][int(channel["sampler"])]

    im2 = None
    if "left" in eye_samplers and "right" in eye_samplers:
        s_l, s_r = eye_samplers["left"], eye_samplers["right"]
        eye_times = acc(js, binbuf, s_l["input"])
        ql = acc(js, binbuf, s_l["output"])
        qr = acc(js, binbuf, s_r["output"])
        n_eye = min(len(eye_times), len(ql), len(qr))
        dev = 1 - np.abs(ql[:n_eye, 3]) + 1 - np.abs(qr[:n_eye, 3])
        ke = int(np.argmax(dev))
        im2 = shot(None, yaw=0, pitch=0, eye_rot={1: ql[ke], 2: qr[ke]},
                   title="eye rotation k=%d (t=%.2f s)" % (ke, eye_times[ke]))
        print("eye rot frame k=%d t=%.2f s dev=%.3f qL=%s qR=%s" % (
            ke, eye_times[ke], dev[ke], np.round(ql[ke], 2), np.round(qr[ke], 2)))
    else:
        print("eye rotation channels not found — eye animation preview skipped")

    # ещё пара кадров из середины
    ks = [int(len(t) * 0.25), int(len(t) * 0.5), int(len(t) * 0.75)]
    ims = [im1] + ([im2] if im2 is not None else []) + [
        shot({names[i]: float(W[kk, i]) for i in range(len(names)) if W[kk, i] > 0.01},
             title="t=%.2f s" % t[kk]) for kk in ks
    ]
    cv2.imencode(".jpg", np.hstack(ims), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(os.path.join(ROOT, "preview_animation.jpg"))
    print("wrote preview_animation.jpg")
    print("VERIFY OK")
