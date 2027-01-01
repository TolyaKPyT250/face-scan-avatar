# Head-focused PS2 development pass

**Branch:** `feature/ps2-character-rework`  
**Scope:** head and neck only; the body mesh is omitted from the dedicated head export.  
**Preserved contracts:** FaceSkin source mesh/UV/phototexture, 44 morph targets, face animation channels, 54-joint skin and existing joint names.

## What changed

### Head-only build mode

Set `AVATAR_HEAD_ONLY=1` before running `build_avatar.py`. The builder omits the body mesh node and BodyMesh glTF mesh entirely, but keeps the shared rig hierarchy as the skeleton for the head/neck. This means the head, jaw, eyes and neck continue to deform, while no torso, shirt, arms, hands, pants or shoes are visible.

Dedicated outputs:
- `avatar_head_animated.glb`
- `avatar_head_rigged.glb`

Normal full-avatar output paths and filenames are unchanged when the environment variable is absent/false.

### Ears

`avatar_geo.build_ears()` derives an attachment anchor from the widest portion of each side of the actual facial boundary loop. It generates:
- a tapered 5-station low-poly auricle shell that starts slightly inside the scanned silhouette;
- closed end caps, so both sides are manifold volumes;
- an inset dark concha volume on the outer side;
- separate skin and concha material groups.

Ear geometry is weighted to the existing Head joint. No joint or face morph was added.

### Rear skull and neck

The rear skull is split per triangle before export, so broad low-poly planes retain flat normals rather than averaging into a smooth ellipsoid. It still closes the original FaceSkin boundary and is included in the projection surface used for hair.

The neck now gets a low-poly cap on its bottom ring. This was previously hidden inside the shirt/collar and would be visible as an open hole in the head-only preview.

### Skin tone continuity

The builder samples a robust median colour from the cheek/temple portion of the FaceSkin boundary UVs. The resulting `HeadSkin` material is used for ears, skull back and neck. The photographic FaceSkin material and image are not modified. The concha receives a separate, darker material.

This is a base-colour match, not a fully painted or baked skin texture. The real scan should still be checked in Blender under neutral lighting.

## Validation

- New tests check paired ears are finite, have valid triangle indices, contain skin + concha material groups, and extend past both sides of a synthetic scanned head boundary.
- A neck test verifies a closed bottom cap is added.
- The previous body, shoulder, hand, neck-clearance and hair-clearance tests remain in the suite.
- Latest head-geometry test run: [GitHub Actions](https://github.com/TolyaKPyT250/face-scan-avatar/actions/runs/53092753631).

## Local workflow

Use Python 3.11 and the existing profile. Set a separate output directory so the head-focused files do not overwrite the full avatar:

```powershell
$env:AVATAR_HEAD_ONLY = "1"
$env:AVATAR_OUT_DIR = "D:\\face-scan\\avatar_head_out"

python -m unittest -v test_body_rig test_body_mesh
python build_avatar.py

python verify_glb.py --animated "$env:AVATAR_OUT_DIR\\avatar_head_animated.glb" --rigged "$env:AVATAR_OUT_DIR\\avatar_head_rigged.glb"

python export_blender.py -- "$env:AVATAR_OUT_DIR\\avatar_head_rigged.glb" "$env:AVATAR_OUT_DIR"

Remove-Item Env:AVATAR_HEAD_ONLY
```

Open `avatar_head_rigged.blend` from the separate output directory. Review front, 3/4, side and rear views. Check the ear attachment, temple/hairline, cheek-to-ear transition, rear skull silhouette, chin/neck transition and bottom neck cut.

## Limitations pending real-profile review

- The CI suite uses a synthetic open head surface to validate ear generation; it does not contain the user's private face profile.
- Ear placement is inferred from the facial boundary width and must be visually checked for the user's scan. No fixed generic ear coordinates are baked into the profile.
- The skin tone is sampled from the face texture edge. Hairline/temple UV quality and lighting may affect the median; adjust only after a neutral Blender render.
- The ear shell is a separate low-poly volume attached to the scan, not yet welded into a single retopologized head mesh.
- This pass does not alter the scanned face, facial topology, facial UVs, face texture or expression morphs.
