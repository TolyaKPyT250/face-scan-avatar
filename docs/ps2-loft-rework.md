# PS2 character geometry rework — faceted loft pipeline

**Working branch:** `feature/ps2-character-rework`  
**Scope:** replace the sphere-like SDF body with controlled low-poly lofts, add separate articulated hands, and project the hair shell onto the real head surface.  
**Face contract:** unchanged — FaceSkin 1790 vertices / 3416 triangles, 44 morph targets, shared skin with 54 joints.

## Modelling principles applied

The old body used unions of ellipsoids and round cones in one SDF, followed by Marching Cubes. That method is convenient for blocking volume, but it does not place useful edge loops at shoulders, elbows, knees, wrists or clothing borders. Reducing the polygon count afterwards cannot recover that structure: it only produces a lighter version of the same balloon-like silhouette.

The new active body generator is profile-driven:
- torso, chest, waist and pelvis are described by explicit horizontal sections;
- arms and legs use cross-sections along joint-to-joint paths, with stations around the elbow, knee, calf and wrist;
- shirt torso, collar, sleeves/cuffs, trouser shell, legs and shoes are separate loft surfaces;
- cross-section contours use superellipses and a deliberately small side count to retain broad planar facets;
- body triangles are exported with flat face normals so adjacent low-poly facets remain readable;
- deformation weights are assigned on the indexed mesh before material splitting/triangle-soup export.

This is the intended PS2-era approach: make the silhouette and large planes do the work, keep joint loops where the character must bend, and put small fabric wear/fold/AO detail into a small diffuse atlas rather than adding dense sculpt geometry.

## New modules

### `body_mesh.py`
Active body generator. It preserves the `V, F, Fmat, params` contract so the GLB builder can replace the old SDF generator without changing the face pipeline.

Approximate deterministic triangle budget at current defaults:
- torso shirt + collar: 608 triangles;
- pelvis shell: 196;
- two skin arms: 400;
- two sleeves/cuffs: 280;
- two trouser legs: 624;
- two shoes: 384;
- **body subtotal: 2,492 triangles**.

These are section-driven shells, not one fused SDF volume. The shoulder profile slopes from the neck/collar out to the shoulder width; elbows, knees, calves and ankles have their own stations. Sneakers have a wide toe box and layered sole sections.

### `hand_geo.py`
Separate hands generated from `character_spec.hand_layout()`:
- block-like palm loft;
- four individually shaped fingers with several rings at phalange transitions;
- opposed thumb on the index side;
- no dependence on the body voxel resolution.

Budget at defaults: **624 triangles per hand** (1,248 for both).

### `avatar_geo.py` hair
The hair builder now accepts the actual face and skull-back meshes. It ray-projects the hairline and scalp onto those triangles, offsets the shell outward, builds a visible rim, and anchors angular locks to projected forehead points. This replaces the old ellipsoid cap whose front edge and locks could lie inside the face.

Current hair mesh budget: **about 616 triangles** at default settings. A radial-clearance test checks that the generated hair vertices stay at least 0.2 cm outside the supplied head surface on a closed test head.

## Rig and export integration

- `character_spec.py` remains the single source for shoulder/elbow/wrist and hand/finger landmarks. The shared arm pivots now establish a mild A-pose.
- `body_rig.py` applies anatomical side/region/digit masks and local segment influence. Mesh smoothing runs over the indexed full body + hands before material splitting.
- `build_avatar.py` now calls `body_mesh.build_body()` + `hand_geo.build_hands()`, computes weights on that full mesh, and exports flat face normals for the intended faceted shading.
- `FaceSkin`, its UVs/photo texture, morph data, head/jaw/eye animation and the 54-joint GLB skin contract are not intentionally modified.
- `gen_body2.py` remains available as a legacy SDF generator and for legacy material-boundary helpers; it is no longer the active body builder in `build_avatar.py`.

## Automated validation

GitHub Actions: [Character rig checks](https://github.com/TolyaKPyT250/face-scan-avatar/actions/runs/53087866837)  
Current implementation commit at time of report: `812ab7f57b9d769c87a06825ed7d949286a2dbf1`.

- Python compile step: passed for the shared spec, rig, legacy SDF, new loft body, hand geometry, head/hair geometry, avatar builder, GLB verifier and tests.
- Unit tests: **14 passed**.
- Covered: loft mesh validity and triangle budget; hand budgets and digit count; A-pose pivots; skin weights over the generated indexed body+hand mesh; old clothing-plane helper; hairline continuity and hair triangle budget; hair-to-head clearance.
- The hair clearance test is deliberately geometric, not just a test of the hairline spline. It caught the fringe corner penetrating the forehead; the corner offsets were increased and the test then passed.

## What is not claimed yet

This GitHub runner does not contain the user's private scan profile in `profiles/`. Therefore this branch has **not** been locally built against the real profile here, and no new full-profile Blender render, FBX re-import, Unity Humanoid retarget or visual acceptance is claimed.

The current hair clearance regression uses a closed test head. It proves the projection/offset logic does not generate an inward shell on that test surface; it does not replace checking the user's actual FaceSkin + SkullBack profile in Blender.

Still to do after visual acceptance:
1. Check torso/shoulder shape, sleeve fit, underarm separation, leg and sneaker proportions on the real scan.
2. Adjust hand-to-wrist overlap and test fist/finger curls with the real rig.
3. Build a proper small diffuse atlas (256–512 px) for fabric/shoes/hair and bake or paint AO/cavity/fold shading.
4. Tune the trapezius/collar and skin colour match for neck/back of skull.
5. Make deformation tests on the final imported Blender/Unity asset.

The current T-shirt, trousers and sneakers outfit is intentionally retained.
