# Spec: HOL-50 (trimmed): one articulated drawer with scored open/close tasks

**Owner:** Nick Tiesi · **Ticket:** HOL-50 · **Branch:** `hol-50-drawer` from current `main`
**Deadline:** demo video recorded by Tuesday 4 pm, ideally built today. Keep it low risk.
Ship the smallest version that records and labels well; everything else is out of scope.

## 0. What to build

A cabinet with **one sliding drawer** (front handle facing the operator), plus two scored tasks:
- `open_drawer`: the drawer starts closed; success = pulled at least 70% open, hand released, and the
  drawer at rest.
- `close_drawer`: the drawer starts open; success = pushed to within 1 cm of closed, released, and at
  rest.

Live teleop, the recorder, the labeler, the scripted demo, replay and Studio must all handle both
tasks. This extends the labeler to a new interaction type (open/close), which matches the team
plan's hand-object interaction role.

## 1. Ground rules

- Branch from up-to-date `main`: `git switch main && git pull && git switch -c hol-50-drawer`.
  Don't push; Nick pushes and opens the PR.
- Read first: `workspace_scene.py` (PROPS, TASKS, task_* helpers, add_props, add_assist_welds),
  `episode_recorder.py` (task objects, scene/* datasets, contact grouping),
  `episode_labels.py` (Signals, segment_phases, cup_to_tray_outcome, label_steps),
  `scripted_prop_tasks.py` + `scripted_cup_to_tray.py` (Script), `scenarios.py`, `randomize.py`,
  `studio/session.py` + `studio/server.py` (task list, reset/at-start logic),
  `replay_demo.py`, `check_reach.py`, and their tests.
- **Follow the teammates' patterns.** Tasks stay data-driven through `TASKS`. Don't fork the
  labeler or the recorder into drawer-only copies.
- **Don't change behaviour for existing tasks.** Every existing test and every existing episode
  must label exactly as before. New phase codes go at the **end** of `PHASES` so stored phase
  arrays keep their meaning.
- Full suite (`pytest`, as CI runs it) before each commit.

## 2. The drawer (`workspace_scene.py`)

- New articulated prop `"drawer"` in `PROPS`, with a new type `"articulated"` (or a parallel
  `ARTICULATED` table, whichever fits `add_props` more cleanly). It consists of:
  - **Cabinet:** a *fixed* body (no free joint) made of box geoms for a hollow carcass with an open
    front. Size roughly 20 × 24 × 12 cm (depth × width × height).
  - **Drawer:** a body inside the cabinet on a **slide joint** `drawer_slide` along the axis toward
    the operator (−x). Range 0 to 0.12 m (0 = closed). Add damping and a little friction so it
    doesn't coast, and a soft limit at both ends. Make it hollow (bottom plus four walls) so it
    reads visually as a drawer.
  - **Handle:** a horizontal bar on the drawer front, standing about 3 cm proud, so the fingers
    can hook behind it.
  - Distinct colours: cabinet a muted wood tone, drawer front a lighter tone, handle metal grey.
    Use existing `prop_visuals` conventions if they apply.
- **Placement:** use `check_reach.py` (extend it if needed) to place the cabinet so that, for
  **one** hand (choose the right or left by measurement and say which):
  - the handle is reachable with ≥3 cm margin from the clip box and reach cap;
  - the full pull path (12 cm toward the operator) stays reachable;
  - it doesn't overlap the cup, tray or any other prop the drawer tasks load. Use the existing
    footprint/overlap helpers, and register the cabinet footprint so `expand_props` and
    scenarios refuse clashes.
- **Initial state** per task: closed for `open_drawer`, fully open (0.12 m) for `close_drawer`.
  Expose it as data, e.g. `TASKS[...]["articulation"] = {"prop": "drawer", "joint":
  "drawer_slide", "start": 0.0}`.
- **Grasp assist:** extend `add_assist_welds` (or the equivalent) so `--grasp-assist` can weld the
  hand to the **handle** under the same contact rule as other objects, since hooking may be hard
  live. Assisted episodes stay flagged as now.

## 3. Tasks (`TASKS`)

```python
"open_drawer":  {"articulation": {"prop": "drawer", "joint": "drawer_slide",
                 "start": 0.0,  "goal": "open",  "open_fraction": 0.7}, "hand": "<measured>"},
"close_drawer": {"articulation": {"prop": "drawer", "joint": "drawer_slide",
                 "start": 0.12, "goal": "closed", "closed_tolerance": 0.01}, "hand": "<measured>"},
```
- `task_props`, `task_objects`, `object_start` and the other helpers must handle articulated
  tasks, where the "object" is the drawer and its handle and there's no target. Every caller that
  assumes `object` + `target` must branch cleanly; grep for them.
- `randomize.py`: either leave drawer tasks un-randomized (documented), or randomize only
  the cabinet's position within the safe reachable band from §2. Pick whichever is simpler and safe.
  Don't block the demo on it.

## 4. Recorder (`episode_recorder.py`)

- For an articulated task, record per sample:
  - `scene/joint/<joint>_pos` (N,) and `scene/joint/<joint>_vel` (N,);
  - the drawer body pose (`scene/drawer_pose`), consistent with how prop poses are stored;
  - contacts between each hand's finger groups and the **drawer + handle** geoms, in the same
    format as the existing hand-object contacts, so the labeler's touch/opposition logic works
    unchanged. Also record handle-only contact, if that's cheap.
- Metadata: store the articulation spec (joint, range, start, goal) in `metadata.scene`, so the
  labeler and replay don't depend on current constants (same principle as scene_version).
- **"At start" check (E refuses unless the scene is at its start state):** for articulated tasks,
  the drawer joint must be within 5 mm of the task's start value. H must reset the joint to its
  start value. Check `studio/session.py` too: its Reset step follows the task's objects.

## 5. Labeler (`episode_labels.py`)

- New outcome function for articulated tasks, chosen from the task spec. Don't change
  `cup_to_tray_outcome` behaviour.
- **Phases:** reuse `idle`, `reach`, `grasp`, `release` and `retreat`, and append **one** new phase,
  `actuate`, at the end of `PHASES`: the drawer joint moving toward the goal while the active hand
  touches the drawer or handle. A grasp for this task = opposition on the handle **or** a hook
  (two or more non-thumb finger groups touching the handle), since pulling a bar doesn't need the
  thumb. Pushing a drawer closed may need only a palm or fingers on the front: treat any
  sustained hand contact while the joint moves toward the goal as `actuate`.
- **Events:** `first_touch`, `actuate_start`, `drawer_open` (crossing the open threshold),
  `drawer_closed` (crossing within tolerance of 0), `release`, `regrasp`.
- **Criteria** (final 0.5 s window, as with the existing tasks):
  - `open_drawer`: `opened` (joint ≥ open_fraction × range); `released`; `settled` (|joint vel| <
    0.01 m/s).
  - `close_drawer`: `closed` (joint ≤ closed_tolerance); `released`; `settled`.
- **Failure reasons**, in order: `never_touched`, `not_opened` / `not_closed`, `not_released`,
  `not_settled`, `too_short`. Use friendly wording in the same place the existing reasons get it,
  so Studio shows it.
- **Confidence:** the same margin approach (distance from each threshold relative to the
  threshold; the minimum wins; × tracking freshness). No new mechanism.
- `summarize_episodes.py` works unchanged or with minimal changes. Phase-time columns include
  `actuate`.

## 6. Scripted demo

- Add drawer tasks to the scripted demos (extend `scripted_prop_tasks.py`, or add
  `scripted_drawer.py` if that's clearly simpler):
  - **open:** approach in front of the handle, descend to handle height, close the fingers behind
    the bar (or use assist if a hook can't hold), pull the wrist back 12 cm, open the fingers,
    retreat;
  - **close:** palm or fingers to the drawer front, push to closed, retreat.
- Record each run as a `scripted_demo` episode and label it. **Acceptance:** both label SUCCESS
  with default settings, and the phases include reach → grasp → actuate → release → retreat
  (close may skip grasp, as in §5).
- `--viewer` for watching it, `--video` for recording frames, the same as the existing scripted
  demos.

## 7. Studio and replay

- Both tasks appear in Studio's task picker (from `TASKS`). The step guide's Reset follows the
  drawer's start state. The result card shows the outcome and the `actuate` phase on the timeline,
  in its own colour.
- `replay_demo.py` rebuilds the scene with the drawer from episode metadata and replays the joint
  correctly.

## 8. Tests (headless, as CI runs them)

- **Model:** the drawer builds; the slide range and limits work; it doesn't move on its own under
  gravity; the handle is reachable with the margins from §2 (via the reach helpers); no overlap
  with the cup/tray footprint; existing tasks' models are unchanged (nq/nv/nu the same for tasks
  that don't include the drawer).
- **Recorder:** an articulated episode has the joint datasets and drawer contacts; the at-start
  check passes only near the start value; H resets the joint.
- **Labeler (synthetic arrays):**
  - open success;
  - opened but still holding → not_released;
  - pulled halfway → not_opened;
  - close success;
  - never touched;
  - flickering handle contact doesn't add segments;
  - existing cup/prop label tests unchanged.
- **Scripted:** `open_drawer` and `close_drawer` both label SUCCESS (video off). If slow, use the
  same skip-if-slow convention the repo already uses.
- **Studio/API:** the task list includes the drawer tasks; the friendly failure reasons exist for the
  new reasons.

## 9. Docs

README: a short "Drawer tasks (HOL-50)" section with commands for the scripted demo and live
recording, which hand to use, and tips (hook the fingers behind the handle; grasp assist is
available). Note it in TEAM_SETUP's task list. Mention what's still out of scope: doors, lids,
multiple drawers, and randomizing the drawer's properties.

## 10. Commits (stop after 3 if time runs short; that's enough for the demo)

1. `scene: articulated drawer prop with reach-checked placement (HOL-50)` + model tests
2. `tasks/recorder/labels: open_drawer and close_drawer with actuate phase` + tests
3. `demo: scripted open/close drawer that labels as success` + test
4. `studio/replay: drawer tasks in the picker, reset and timeline` + tests
5. `docs: drawer tasks`

**Final summary for Nick:**
- which hand to use, and where the drawer sits;
- the commands for the scripted demo and live recording;
- the scripted episodes' labels;
- anything that changed existing behaviour (should be none);
- how hard live hooking felt in testing (if testable), and whether to use grasp assist for the
  demo.
