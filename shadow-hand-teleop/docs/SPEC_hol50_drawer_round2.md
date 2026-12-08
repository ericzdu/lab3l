# Spec: HOL-50 round 2: confidence fix, "put it in the drawer", hinged lid

**Branch:** continue on `hol-50-drawer` (don't push) · **Deadline:** demo video by Tuesday 4 pm.
Do the parts **in order**. Each part ends in a working, tested commit, so stopping after any
part is safe. Part C is optional if time runs short.

Same ground rules as `SPEC_hol50_drawer.md` §1: follow the teammates' data-driven `TASKS`
patterns, don't change behaviour for existing tasks (relabel `data/episodes` before and after,
and the outcomes must be identical), append new phases/events at the end, and run the full
pytest suite before each commit.

## Part A: Fix articulated-task confidence (small)

**Problem:** a clean open (0.116 m of 0.12 m) scores 0.38, because the margin is
`|x − threshold| / threshold`. On the projector that reads as "barely passed".

- For **range-bounded articulation criteria** (`opened`, `closed`), measure the margin against
  the room on the relevant side of the threshold:
  - passing `opened`: `(x − t) / (range_max − t)`;
  - failing `opened`: `(t − x) / t`;
  - `closed` mirrors these, with the tolerance as the threshold.
  
  Clip to [0, 1]. Put this in a small helper with a docstring explaining why.
- Leave cup/prop criteria unchanged (their labels must be byte-identical).
- Tests: 0.116 m open scores ≥ 0.9; just over the threshold scores near 0; failing halfway gives a
  sensible value; close at 0.000 scores 1.0. Relabel the scripted drawer episodes and report
  the new confidences.
- Commit: `labels: articulation margins relative to remaining travel`.

## Part B: Compound task `block_in_drawer` (the main demo addition)

**Story:** open the drawer → put the block inside → close the drawer. It's a household task with
an ordered sequence of interaction types (articulate, pick-and-place, articulate), scored step by step.

### B1. Scene and task
- `TASKS["block_in_drawer"] = {"steps": ["open_drawer", "block_to_drawer", "close_drawer"],
  "ordered": True}` (or the cleanest equivalent).
- `block_to_drawer`: object `block` (the plain 5 cm block; the `_real` variant is optional);
  target = the **drawer interior**, meaning the block's centre is inside the drawer box's inner
  bounds (with margin) and it rests on the drawer bottom. Define the interior in drawer-body
  coordinates, so it moves with the drawer.
- **Block start position:** the default block spot clashes with the open drawer's travel (the
  drawer front reaches about x 0.30 when open). Add a task-level start override (for example
  `"starts": {"block": (x, y)}`) and choose a spot with `check_reach.py` that:
  - is in the same hand's reach (left) with ≥ 3 cm margin;
  - is clear of the cabinet and of the drawer at full extension;
  - lets the hand carry the block into the exposed drawer at 0.12 m open.
  
  The existing footprint/overlap checks must pass.
- Check the block fits: the drawer's inner height and the exposed depth at full open must take
  a 5 cm block with clearance, and the closed drawer must not collide with a block resting
  inside. Adjust drawer dimensions only if needed, and keep §2 of the first spec satisfied
  (re-run the drawer reach tests).

### B2. Labeler
- **Ordered steps:** `label_steps` currently assigns stretches by "the remaining object touched
  first" (any order). That fails here, because the drawer is touched in steps 1 and 3. For tasks
  marked `ordered`, segment by step completion instead:
  - step k's stretch runs from the end of step k−1 to the sample where step k's own success
    condition first holds stably (debounced) **and** the hand has released;
  - the last step runs to the end;
  - each stretch is labeled as its single task, exactly as `label_steps` does now.
  
  Unordered tasks (`set_the_table`) must label exactly as before.
- **Final outcome:** success = drawer closed (≤ tolerance) **and** block inside the drawer interior
  **and** released **and** settled. Report per-step results too.
- **Failure reasons**, in order:
  - `never_touched`, `drawer_not_opened`, `block_not_in_drawer`, `drawer_not_closed`,
    `block_fell_out` (it was inside at some point but isn't at the end);
  - then `not_released`, `not_settled`, `too_short`.
  
  Add friendly wording where the other reasons get it, so Studio shows it.
- Tests (synthetic arrays):
  - full success;
  - block left on the table and drawer closed → `block_not_in_drawer`;
  - block inside but drawer left open → `drawer_not_closed`;
  - drawer never opened;
  - steps done but still holding → `not_released`;
  - `set_the_table` labels unchanged.

### B3. Recorder, scripted demo, Studio
- The recorder already handles the drawer joint and prop poses. Make sure a task with both
  articulation and a free object records both, and that the at-start check and H cover both
  (block at its task start spot, drawer at 0).
- **Scripted demo** (`scripted_drawer.py --task block_in_drawer`): reuse the open hook and the
  close push from `scripted_drawer.py`, and the pick/place motion from `scripted_prop_tasks.py`.
  The block is released low inside the drawer (no dropping), and the close push must not catch
  the block. **Acceptance:** labels SUCCESS, with per-step stretches in order. Add a test (video
  off; slow-test convention if needed).
- **Studio:** the task appears in the picker. Show step boundaries on the result timeline (thin
  dividers with step names), plus the per-step results in the label panel.
- Commits:
  - `tasks/labels: ordered compound task block_in_drawer`;
  - `demo/studio: scripted block_in_drawer + step timeline`.

## Part C (optional): Box with a hinged lid, `open_lid` / `close_lid`

Only start this if Parts A and B are committed and green.

- **New articulated prop `lid_box`:** a fixed open-top box (about 16 × 16 × 8 cm) with a lid on a
  **hinge** along the back edge, range 0 to 110°. Add a small lip on the lid's front edge, so the
  fingers can hook under it, plus some damping, so it doesn't slam. It closes under gravity when
  below about 80°, which is realistic.
- **Placement** by `check_reach.py`, in the **right** hand's reach (the left half holds the drawer).
  It must not clash with the cup and tray: they're always in the scene, so the box goes where
  they leave room, or the lid tasks hide them only if the existing code supports that cleanly.
  The lip has ≥ 3 cm reach margin through the whole lift arc.
- **Tasks:**
  - `open_lid`: starts closed; success = lid ≥ 80° (it stays open past balance), released,
    settled.
  - `close_lid`: starts at 100°; success = lid ≤ 5°, released, settled.
  
  Reuse the articulation machinery from the drawer (joint datasets, `actuate` phase,
  margins from Part A, at-start/H). Use hinge angles in radians internally and report degrees
  in friendly text.
- **Scripted demos** for both, labeling SUCCESS, with tests. Studio picker entries.
- Commit: `scene/tasks: hinged lid box with open/close tasks`.

## Docs and final summary

README: add `block_in_drawer` (and the lid tasks, if done) to the drawer section, with commands and
live tips (left hand; hook the handle; lift the fingers out before opening; place the block low).

**Final summary for Nick:**
- the new confidences (Part A);
- the scripted labels for each new task;
- which hand does what, and where;
- the commands;
- anything that changed existing behaviour (should be none);
- what's untested without a headset.
