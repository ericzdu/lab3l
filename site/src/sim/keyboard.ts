import type { MainModule, MjData, MjModel } from "@mujoco/mujoco";
import { SIDES, type SceneMeta, type Side } from "./types";

// Keyboard teleoperation for the browser, with the desktop's key map
// (view_dual_arms.py). Each wrist is welded to its goal mocap body
// (<side>_web_drive, added by export_web_scene.py) and the keys move the goal;
// the physics engine moves the arm. This is simpler than the desktop's
// HumanArmController (shoulder IK + torque servos), so arm posture can differ.

const MOVE_KEYS: Record<string, [number, number, number]> = {
  w: [1, 0, 0], s: [-1, 0, 0], a: [0, 1, 0], d: [0, -1, 0], r: [0, 0, 1], v: [0, 0, -1],
};
const ROTATE_KEYS: Record<string, [number, number, number]> = {
  i: [0, -1, 0], k: [0, 1, 0], j: [0, 0, 1], l: [0, 0, -1], u: [1, 0, 0], p: [-1, 0, 0],
};
export const CONTROL_KEYS = new Set([..."wsadrvijklupfoh12 ".split("")]);
const MAX_STEPS_PER_FRAME = 40; // never try to catch up more than this
const REST_SPEED = 0.02; // m/s: an object slower than this counts as resting
const UPRIGHT_COS = Math.cos((25 * Math.PI) / 180);

interface FingerTask {
  ids: number[];
  start: number[];
  goal: number[];
  elapsed: number;
  duration: number;
}

export interface StepStatus {
  name: string;
  object: string;
  onTarget: boolean;
}

export interface KeyboardStatus {
  selected: Side;
  paused: boolean;
  holding: Record<Side, string | null>;
  steps: StepStatus[];
  complete: boolean;
}

export class KeyboardControl {
  selected: Side = "left";
  paused = false;
  private fingers = new Map<Side, FingerTask>();
  private holding: Record<Side, string | null> = { left: null, right: null };
  private lastTouch: Record<Side, number> = { left: -Infinity, right: -Infinity };
  private history: Record<Side, [number, number][]> = { left: [], right: [] };
  private previous = new Map<string, Float64Array>();
  private speeds = new Map<string, number>();
  private geomSide = new Map<number, { side: Side; group: number }>();
  private objectBodies = new Map<number, string>();
  private gripIds: Record<Side, { j3: number; j0: number }[]>;
  private pending = 0;
  /** Increases on every reset, so other controllers (webcam) can notice one. */
  resets = 0;
  private home: Record<Side, number[]> = { left: [0, 0, 0], right: [0, 0, 0] };

  constructor(private mj: MainModule, private model: MjModel, private data: MjData, private meta: SceneMeta) {
    for (const side of SIDES) {
      for (const [geom, group] of Object.entries(meta.sides[side].hand_geoms)) {
        this.geomSide.set(Number(geom), { side, group });
      }
    }
    for (const name of meta.held_objects) this.objectBodies.set(meta.objects[name], name);
    this.gripIds = { left: [], right: [] };
    for (const side of SIDES) {
      const byName = new Map(meta.sides[side].fist.map((f) => [f.name, f.actuator]));
      this.gripIds[side] = ["FF", "MF", "RF", "LF"].map((p) => ({ j3: byName.get(`${p}J3`)!, j0: byName.get(`${p}J0`)! }));
    }
    this.reset();
  }

  /** Home pose (as on the desktop), objects at their starts, hands open, goals on the wrists. */
  reset() {
    const { model, data, meta, mj } = this;
    mj.mj_resetData(model, data);
    data.qpos.set(meta.home_qpos);
    data.ctrl.set(meta.home_ctrl);
    for (const side of SIDES) {
      const s = meta.sides[side];
      for (const weld of Object.values(s.assist_welds)) data.eq_active[weld] = 0;
      this.holding[side] = null;
      this.lastTouch[side] = -Infinity;
      this.history[side] = [];
    }
    this.fingers.clear();
    mj.mj_forward(model, data);
    for (const side of SIDES) {
      const s = meta.sides[side];
      data.mocap_pos.set(data.xpos.subarray(s.wrist_body * 3, s.wrist_body * 3 + 3), s.goal_mocap * 3);
      data.mocap_quat.set(data.xquat.subarray(s.wrist_body * 4, s.wrist_body * 4 + 4), s.goal_mocap * 4);
      data.eq_active[s.drive_weld] = 1;
      this.home[side] = Array.from(data.mocap_pos.subarray(s.goal_mocap * 3, s.goal_mocap * 3 + 3));
    }
    this.previous.clear();
    this.speeds.clear();
    this.pending = 0;
    this.resets += 1;
  }

  /** A wrist's goal: world position and orientation quaternion (w, x, y, z). */
  goal(side: Side): { pos: number[]; quat: number[] } {
    const m = this.meta.sides[side].goal_mocap;
    return {
      pos: Array.from(this.data.mocap_pos.subarray(m * 3, m * 3 + 3)),
      quat: Array.from(this.data.mocap_quat.subarray(m * 4, m * 4 + 4)),
    };
  }

  /** Where a wrist's goal starts after a reset. */
  homeGoal(side: Side): number[] {
    return [...this.home[side]];
  }

  setGoal(side: Side, pos: number[], quat: number[]) {
    const m = this.meta.sides[side].goal_mocap;
    this.data.mocap_pos.set(pos, m * 3);
    this.data.mocap_quat.set(normalize(quat), m * 4);
  }

  /** Close or open one hand (the keyboard's F / O do both). */
  setFist(side: Side, closed: boolean) {
    this.requestFist(side, closed);
  }

  /** Handle a key (lower-case, from keydown); returns true if it was a control key. */
  key(key: string): boolean {
    if (!CONTROL_KEYS.has(key)) return false;
    if (key === "1" || key === "2") this.selected = key === "1" ? "left" : "right";
    else if (key === " ") this.paused = !this.paused;
    else if (key === "h") this.reset();
    else if (key === "f" || key === "o") for (const side of SIDES) this.requestFist(side, key === "f");
    else if (!this.paused) {
      const s = this.meta.sides[this.selected];
      const move = MOVE_KEYS[key];
      if (move) {
        for (let a = 0; a < 3; a++) this.data.mocap_pos[s.goal_mocap * 3 + a] += this.meta.keyboard.move * move[a];
      }
      const axis = ROTATE_KEYS[key];
      if (axis) {
        // World-frame rotation applied before the current goal orientation.
        const half = ((this.meta.keyboard.rotate_deg * Math.PI) / 180) / 2;
        const r = [Math.cos(half), axis[0] * Math.sin(half), axis[1] * Math.sin(half), axis[2] * Math.sin(half)];
        const q = this.data.mocap_quat.subarray(s.goal_mocap * 4, s.goal_mocap * 4 + 4);
        q.set(normalize(multiply(r, Array.from(q) as number[])));
      }
    }
    return true;
  }

  private requestFist(side: Side, closed: boolean) {
    const fist = this.meta.sides[side].fist;
    const ids = fist.map((f) => f.actuator);
    const goal = fist.map((f) => (closed ? f.closed : 0));
    const start = ids.map((id) => this.data.ctrl[id]);
    if (start.every((v, i) => Math.abs(v - goal[i]) < 1e-9)) return;
    const duration = closed ? this.meta.keyboard.close_seconds : this.meta.keyboard.open_seconds;
    this.fingers.set(side, { ids, start, goal, elapsed: 0, duration });
  }

  /** Advance physics by the wall-clock time since the last frame. */
  advance(seconds: number) {
    if (this.paused) return;
    const { model, data, mj, meta } = this;
    this.pending = Math.min(this.pending + seconds, MAX_STEPS_PER_FRAME * meta.timestep);
    const steps = Math.floor(this.pending / meta.timestep);
    this.pending -= steps * meta.timestep;
    for (let n = 0; n < steps; n++) {
      for (const side of SIDES) {
        const s = meta.sides[side];
        // The elbow servo holds wherever the weld puts the elbow.
        data.ctrl[s.elbow_actuator] = data.qpos[s.elbow_qpos];
        const task = this.fingers.get(side);
        if (task) {
          task.elapsed += meta.timestep;
          const t = Math.min(1, task.elapsed / task.duration);
          const eased = t * t * (3 - 2 * t);
          task.ids.forEach((id, i) => (data.ctrl[id] = task.start[i] + eased * (task.goal[i] - task.start[i])));
          if (t >= 1) this.fingers.delete(side);
        }
      }
      mj.mj_step(model, data);
    }
    if (steps) {
      this.updateSpeeds(steps * meta.timestep);
      this.updateAssist();
    }
  }

  private closure(side: Side): number {
    const c = this.data.ctrl;
    const values = this.gripIds[side].map(({ j3, j0 }) => (c[j3] / (Math.PI / 2) + c[j0] / Math.PI) / 2);
    return values.reduce((a, b) => a + b, 0) / values.length;
  }

  /** side -> object -> [thumb, another finger, any hand part] touching it. */
  private touching(): Record<Side, Map<string, [boolean, boolean, boolean]>> {
    const result: Record<Side, Map<string, [boolean, boolean, boolean]>> = { left: new Map(), right: new Map() };
    const { data, model } = this;
    const contacts = data.contact;
    try {
      for (let c = 0; c < data.ncon; c++) {
        const contact = contacts.get(c);
        if (!contact) continue;
        const pairs: [number, number][] = [[contact.geom1, contact.geom2], [contact.geom2, contact.geom1]];
        contact.delete();
        for (const [handGeom, otherGeom] of pairs) {
          const hand = this.geomSide.get(handGeom);
          const object = this.objectBodies.get(model.geom_bodyid[otherGeom]);
          if (!hand || !object) continue;
          const flags = result[hand.side].get(object) ?? [false, false, false];
          if (hand.group === 0) flags[0] = true;
          if (hand.group >= 1 && hand.group <= 4) flags[1] = true;
          flags[2] = true;
          result[hand.side].set(object, flags);
        }
      }
    } finally {
      contacts.delete();
    }
    return result;
  }

  /** The desktop's grasp assist (grasp_assist.py): weld a closed, touching hand to the object. */
  private updateAssist() {
    const { data, meta } = this;
    const a = meta.assist;
    const touch = this.touching();
    const now = data.time;
    for (const side of SIDES) {
      const held = this.holding[side];
      const closure = this.closure(side);
      const touches = touch[side];
      if (held ? touches.get(held)?.[2] : [...touches.values()].some((t) => t[2])) this.lastTouch[side] = now;
      const history = this.history[side];
      history.push([now, closure]);
      while (history.length > 1 && history[1][0] <= now - a.settle_seconds) history.shift();
      const values = history.map(([, c]) => c);
      const settled = history[0][0] <= now - a.settle_seconds + 1e-9 && Math.max(...values) - Math.min(...values) < a.settle_change;
      if (held) {
        if (closure < a.off_closure || now - this.lastTouch[side] > a.lost_seconds) {
          data.eq_active[meta.sides[side].assist_welds[held]] = 0;
          this.holding[side] = null;
        }
      } else if (closure > a.on_closure && settled && !SIDES.some((s) => this.holding[s])) {
        const object = [...touches.entries()].find(([, [thumb, finger]]) => thumb && finger)?.[0];
        if (object) this.engage(side, object);
      }
    }
  }

  private engage(side: Side, object: string) {
    const { data, model, meta } = this;
    const palm = meta.sides[side].palm_body, body = meta.objects[object];
    const weld = meta.sides[side].assist_welds[object];
    const R = data.xmat.subarray(palm * 9, palm * 9 + 9);
    const d = [0, 1, 2].map((k) => data.xpos[body * 3 + k] - data.xpos[palm * 3 + k]);
    // Object position in the palm frame (R^T d) and relative orientation (palm^-1 * object).
    const relative = [0, 1, 2].map((col) => R[col] * d[0] + R[3 + col] * d[1] + R[6 + col] * d[2]);
    const qp: number[] = Array.from(data.xquat.subarray(palm * 4, palm * 4 + 4));
    const qo: number[] = Array.from(data.xquat.subarray(body * 4, body * 4 + 4));
    const quat = multiply([qp[0], -qp[1], -qp[2], -qp[3]], qo);
    const eq = model.eq_data;
    const base = weld * 11; // mjNEQDATA: anchor(3), relpos(3), relquat(4), torquescale
    eq[base] = eq[base + 1] = eq[base + 2] = 0;
    eq.set(relative, base + 3);
    eq.set(quat, base + 6);
    data.eq_active[weld] = 1;
    this.holding[side] = object;
  }

  private updateSpeeds(dt: number) {
    for (const [name, body] of Object.entries(this.meta.objects)) {
      const now = Float64Array.from(this.data.xpos.subarray(body * 3, body * 3 + 3));
      const before = this.previous.get(name);
      if (before) this.speeds.set(name, Math.hypot(now[0] - before[0], now[1] - before[1], now[2] - before[2]) / dt);
      this.previous.set(name, now);
    }
  }

  /** A live approximation of the episode labeler's final-state check. */
  status(): KeyboardStatus {
    const { data, meta } = this;
    const steps = meta.steps.map((step) => {
      const body = meta.objects[step.object];
      const p = data.xpos.subarray(body * 3, body * 3 + 3);
      const t = step.target;
      let inside: boolean;
      if (t.kind === "round") {
        const c = data.xpos.subarray(meta.objects[t.body!] * 3, meta.objects[t.body!] * 3 + 3);
        inside = Math.hypot(p[0] - c[0], p[1] - c[1]) < t.radius! - t.margin && p[2] > c[2];
      } else {
        const c = t.body ? data.xpos.subarray(meta.objects[t.body] * 3, meta.objects[t.body] * 3 + 2) : t.center!;
        inside = Math.abs(p[0] - c[0]) < t.half![0] - t.margin && Math.abs(p[1] - c[1]) < t.half![1] - t.margin
          && (t.top === undefined || p[2] > t.top);
      }
      const upright = !step.upright || data.xmat[body * 9 + 8] > UPRIGHT_COS;
      const resting = (this.speeds.get(step.object) ?? 0) < REST_SPEED;
      const free = !SIDES.some((side) => this.holding[side] === step.object);
      return { name: step.name, object: step.object, onTarget: inside && upright && resting && free };
    });
    return {
      selected: this.selected, paused: this.paused, holding: { ...this.holding }, steps,
      complete: steps.every((s) => s.onTarget),
    };
  }
}

function multiply(a: number[], b: number[]): number[] {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}

function normalize(q: number[]): number[] {
  const n = Math.hypot(...q);
  return q.map((v) => v / n);
}
