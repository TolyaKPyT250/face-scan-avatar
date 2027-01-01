# Task 04 — PS2 head refinement

**Working branch:** `feature/ps2-character-rework`  
**Review source:** `main:docs/review-head-pass.md` (local head-only build at `33d2f9d`).  
**Export mode:** `AVATAR_HEAD_ONLY=1`.  
**Preserved:** FaceSkin geometry and UVs, face albedo image, all 44 morph targets, 54-joint skin and existing bone names.

## P0-1 — restore the missing right ear

The previous implementation appended both ear vertex arrays but appended the second ear's triangle indices without adding the current vertex offset. The fix records `offset = len(vertices_all)` before appending each ear and adds that offset to every triangle index.

The regression test now checks:
- 130 skin/helix triangles on each side;
- positive and negative X bounds are mirrored within 0.02 cm on the symmetric fixture;
- the two ear meshes occupy opposite sides of the head;
- every generated vertex is referenced by at least one triangle.

## P0-2 — raised helix and recessed concha

The concha is no longer a separate ellipsoid pasted onto the outside cap. Each ear is now one connected low-poly shell:
- the outer wall has five profile stations;
- the attachment end is capped and buried into the head silhouette;
- the exposed end transitions through a raised rim/helix;
- the concha basin is a recessed surface 0.40–0.56 cm behind the outside rim;
- the basin has its own dark material, while the helix and outer auricle use the sampled head-skin material.

This removes the old coplanar/near-coplanar pad that caused z-fighting. The ear geometry remains deliberately low-poly: 140 triangles per ear at the default 10-sided profile.

## P1-3 — expose ears and frame them with hair

The side hairline anchors were lifted from 2.2 cm to 3.25 cm (the transition anchor in front of the side was raised to 4.25 cm). Two swept temple sideburn locks now extend down to approximately y=1.72 cm in front of the auricles, rather than covering them.

The forehead fringe is slightly broader at its root and shorter at its tips, with the tip floor raised to y=5.20 cm to reduce the separated triangular gaps.

## P1-4 — use cheek colour and convert sRGB to linear

The old skin sample came from a shadow-prone band on the outer face rim. A new helper, `avatar_geo.sample_cheek_skin_color()`, samples FaceSkin vertices in the cheek/temple region:
- `2.5 ≤ |x| ≤ 7.0`;
- `-5.0 ≤ y ≤ 4.0`;
- `z > 1.0`.

It samples the corresponding FaceSkin UV pixels and takes a median in sRGB. Before writing glTF `baseColorFactor`, `avatar_geo.srgb_to_linear()` performs the standard piecewise sRGB-to-linear transfer. The face texture itself is not altered. The concha material is converted the same way.

The local profile is not present on GitHub Actions, so the exact cheek sample from the real scan must still be confirmed in the local build log.

## P1-5 — neck silhouette and under-jaw AO

The neck now narrows gradually from `rx/rz = 5.00/4.70` at the upper ring to `4.82/4.48` at the bottom. A soft under-jaw shadow is applied through a linear `COLOR_0` multiplier on the neck vertices:
- maximum darkening 16%;
- concentrated on the front half of the neck;
- Gaussian falloff centred at y=-4.25 cm with sigma 1.05 cm.

This is a subtle real-time vertex AO cue, not a baked AO texture. The 54-joint hierarchy and neck skin weights are unchanged.

## Automated validation

The branch's `test_body_mesh.py` now additionally checks:
- left/right ear skin triangle counts and mirrored bounding boxes;
- no unreferenced ear vertices;
- the concha sits at least 0.20 cm inside the outer ear bounds;
- cheek UV sampling returns the expected sRGB median on a deterministic texture fixture;
- sRGB-to-linear output matches the reference values;
- neck radii taper and the under-jaw AO is stronger at the front than at the side;
- sideburn geometry is present and hairline side anchors are at 3.25 cm.

The prior body, hand, rig, hair clearance and head-only neck-cap tests remain enabled.

## Local review checklist

Run with the user's Python 3.11 environment and private face profile:

```powershell
$env:AVATAR_HEAD_ONLY = "1"
$env:AVATAR_OUT_DIR = "D:\\face-scan-ps2\\avatar_head_out"

python -m unittest -v test_body_rig test_body_mesh
python build_avatar.py
python verify_glb.py --animated "$env:AVATAR_OUT_DIR\\avatar_head_animated.glb" --rigged "$env:AVATAR_OUT_DIR\\avatar_head_rigged.glb"
python export_blender.py -- "$env:AVATAR_OUT_DIR\\avatar_head_rigged.glb" "$env:AVATAR_OUT_DIR"
```

Check front, 3/4, profile, rear and close-ups:
1. both ears have matching size and visible auricles;
2. concha is recessed, no flickering or detached pink patch;
3. ear helix and lobe read from 75–105 degree views;
4. scalp edge no longer covers the ear; sideburn sits in front of the ear;
5. sampled HeadSkin factor matches the cheek tone under neutral lighting;
6. chin-to-neck transition and AO do not look like a painted goatee;
7. the FaceSkin photo and all facial morphs are unchanged.

Remove `AVATAR_HEAD_ONLY` from the environment before returning to a full-avatar build.

## Not claimed yet

- The GitHub runner does not have the local scan profile and cannot produce the personal head renders.
- Synthetic geometry tests validate offsets, symmetry and shape relationships, but cannot prove that the real scan's ear attachment is perfectly placed.
- The separate ear shell is still attached/overlapped to the face rather than welded into a hand-retopologized continuous head mesh.
- Final acceptance requires the user's local Blender renders from the real profile.
