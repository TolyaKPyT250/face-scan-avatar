# Sprint 1 implementation report — PS2 character rework

**Working branch:** `feature/ps2-character-rework`  
**Implementation commit:** `8b1cad71b6f57ff2b3a6d4f6b03f86a1e3a6cff5`  
**Base audit/task:** [task-02-ps2-rework.md on main](https://github.com/TolyaKPyT250/face-scan-avatar/blob/main/docs/task-02-ps2-rework.md) and [audit-ps2-character-a7757c8.md](https://github.com/TolyaKPyT250/face-scan-avatar/blob/main/docs/audit-ps2-character-a7757c8.md).

## Implemented in Sprint 1

### P0-1 — constrained body skin weights
- Replaced global Gaussian tails with compact local segment influences.
- Added anatomical region masks: torso, arm/hand, leg, and isolated digit regions.
- Body vertices cannot use face joints; arm/hand masks reject hip/leg joints and opposite-side limb joints.
- Finger regions choose a single nearest digit; foreign digit bones are not eligible.
- Added 12-pass graph/Laplacian smoothing on the complete body mesh before splitting it into material primitives.
- Added a small CPU linear-blend-skinning helper so pose regressions can be tested without Blender.

### P0-2 — shared hand and joint specification (Sprint 1 part only)
- Added `character_spec.py` as the shared source for body pivots and hand landmarks.
- `gen_body2.py` and `body_rig.py` now consume the same finger ordering and hand landmarks.
- Corrected Index/Pinky ordering and moved the thumb onto the Index side with an opposing forward/downward direction.
- The current SDF hand remains temporary. The dedicated low-poly `hand_geo.py` mesh is deliberately deferred to Sprint 2, as specified by the task.

### P1-6 — neck and trapezius
- Removed the two oversized lower neck rings that caused the flare.
- Added a trapezius slope from the neck base towards the shoulders.

### P0-5 — hair shape
- Replaced the piecewise hairline with a periodic Catmull–Rom spline.
- Reduced cap size/height and cap polygon density.
- Added a visible lower rim and angular low-poly forehead locks.

### P0-4 — material boundary minimum
- Material regions are now split by clipping triangles against exact sleeve, shirt-hem, and shoe-height planes.
- The old material assignment by triangle-centroid Y has been removed.

### Build and validation
- `build_avatar.py` runs `connected_cleanup()` and calculates weights on the complete body mesh before material splitting.
- `verify_glb.py` accepts explicit animated/rigged paths, validates all skin primitives and bind matrices, and asserts the unchanged face contract for a full avatar: 54 joints, 44 morph names, FaceSkin 1790 vertices / 3416 triangles.
- README and builder docstring updated.

## Automated checks

GitHub Actions run: [Character rig checks](https://github.com/TolyaKPyT250/face-scan-avatar/actions/runs/53050624238)  
Result: **success**.

- Python compilation: all changed modules passed.
- Unit tests: **13 passed**.
- Regression coverage includes no arm/hand hip-leg leakage on representative vertices, opposite-side isolation, neighbouring digit isolation, posed LBS smoke checks, weights on the generated full SDF mesh, exact clothing boundary planes, hairline continuity, and hair triangle budget.

## Not yet verified / deferred

- No local-profile full build was run here: `profiles/` and the scan NPZ/texture assets are intentionally absent from the GitHub repository. The mandatory user-profile commands `build_avatar.py` and `verify_glb.py` still need a local run.
- No Blender/Unity visual or Humanoid retarget acceptance has been claimed.
- Body is still the existing SDF + Marching Cubes surface. It has not yet been replaced by the anatomical loft mesh.
- Hands are still SDF volumes; dedicated low-poly hand meshes and clean wrist seam belong to Sprint 2.
- Clothing remains material regions on the body surface; separate shirt/pants/shoe shells, cuffs, collar, sole, atlas textures and baked AO belong to Sprint 2.
- Full-body motion capture is not implemented; current capture remains face-focused.

## Suggested next review

Please review the current branch against the Sprint 1 acceptance checklist in `docs/task-02-ps2-rework.md`. In particular, inspect the latest generated hand/side/body renders and test actual full avatar export with the user's local profile before declaring Sprint 1 visually accepted.
