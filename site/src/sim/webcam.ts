import type { HandFrame, HandPose } from "./handTracker";
import type { KeyboardControl } from "./keyboard";
import { SIDES, type Side } from "./types";

// Turns tracked hands into robot wrist goals and fist commands. Relative
// ("clutched") mapping: when a hand is first seen, its pose and the robot
// wrist's goal are taken as anchors, and from then on the hand's change since
// its anchor is applied to the goal's anchor. A hand that drops out freezes its
// robot hand; when it returns it is anchored again, so nothing ever jumps.

const LATERAL_METERS = 0.6; // robot travel for a hand crossing the whole image width
const DEPTH_METERS = 0.5; // assumed hand-to-camera distance: depth change ≈ this × (1 - s0/s)
const REACH = 0.3; // the goal stays within this many meters of where a reset puts it
const MAX_TURN = Math.PI / 2; // and within 90° of its anchor orientation
const LOST_SECONDS = 0.3; // a hand unseen this long is "not seen" and re-anchors on return
const FIST_BELOW = 1.35; // finger extension that closes the robot hand…
const OPEN_ABOVE = 1.6; // …and that opens it again (hysteresis)

// Camera axes (x right, y down, z away, unmirrored) to the sim's (x forward,
// y left, z up), for a person facing the camera driving a robot seen from behind.
const M = [
  0, 0, -1,
  1, 0, 0,
  0, -1, 0,
];

interface Anchor {
  hand: HandPose;
  pos: number[];
  quat: number[];
}

interface HandState {
  anchor: Anchor | null;
  lastSeen: number;
  fist: boolean;
  filters: OneEuro[];
}

export interface WebcamStatus {
  hands: Record<Side, { tracked: boolean; fist: boolean }>;
}

export class WebcamControl {
  private state: Record<Side, HandState>;
  private resets: number;
  private wasPaused = false;

  constructor(private control: KeyboardControl) {
    this.state = { left: newState(), right: newState() };
    this.resets = control.resets;
  }

  /** Forget the anchors: each hand re-anchors where it is on its next frame. */
  recenter() {
    for (const side of SIDES) {
      this.state[side].anchor = null;
      this.state[side].filters.forEach((f) => f.reset());
    }
  }

  /** Apply a tracked frame (or null when there is no new camera frame). */
  update(frame: HandFrame | null, now: number) {
    const t = now / 1000;
    const control = this.control;
    // A reset (H, the button) or a pause moves the goals under us: re-anchor.
    if (control.resets !== this.resets || (this.wasPaused && !control.paused)) {
      this.resets = control.resets;
      this.recenter();
      for (const side of SIDES) this.state[side].fist = false;
    }
    this.wasPaused = control.paused;
    for (const side of SIDES) {
      const state = this.state[side];
      const hand = frame?.hands[side];
      if (!hand) {
        if (frame && t - state.lastSeen > LOST_SECONDS && state.anchor) {
          state.anchor = null;
          state.filters.forEach((f) => f.reset());
        }
        continue;
      }
      state.lastSeen = t;
      if (control.paused) continue;

      if (!state.anchor) {
        const goal = control.goal(side);
        state.anchor = { hand, pos: goal.pos, quat: goal.quat };
      }
      const anchor = state.anchor;

      // Position: image motion sideways and up/down, apparent size for depth.
      const camera = [
        (hand.center[0] - anchor.hand.center[0]) * LATERAL_METERS,
        (hand.center[1] - anchor.hand.center[1]) * LATERAL_METERS * frame.aspect,
        -DEPTH_METERS * (1 - anchor.hand.scale / hand.scale), // toward the camera is -z
      ];
      const move = apply(M, camera);
      const home = control.homeGoal(side);
      const pos = [0, 1, 2].map((k) => {
        const raw = anchor.pos[k] + move[k];
        const clamped = Math.min(home[k] + REACH, Math.max(home[k] - REACH, raw));
        return state.filters[k].filter(clamped, t);
      });

      // Orientation: the palm's turn since its anchor, in sim axes, before the anchor goal.
      const turnCamera = multiply3(hand.rotation, transpose3(anchor.hand.rotation));
      const turn = capAngle(fromMatrix(multiply3(multiply3(M, turnCamera), transpose3(M))), MAX_TURN);
      let quat = normalize(qmul(turn, anchor.quat));
      const previous = control.goal(side).quat;
      if (dot(quat, previous) < 0) quat = quat.map((v) => -v); // same hemisphere for filtering
      quat = normalize(quat.map((v, k) => state.filters[3 + k].filter(v, t)));
      control.setGoal(side, pos, quat);

      // Grab: fist closes the robot hand, an open hand opens it.
      if (!state.fist && hand.extension < FIST_BELOW) {
        state.fist = true;
        control.setFist(side, true);
      } else if (state.fist && hand.extension > OPEN_ABOVE) {
        state.fist = false;
        control.setFist(side, false);
      }
    }
  }

  status(now: number): WebcamStatus {
    const t = now / 1000;
    const hands = {} as WebcamStatus["hands"];
    for (const side of SIDES) {
      const s = this.state[side];
      hands[side] = { tracked: t - s.lastSeen <= LOST_SECONDS, fist: s.fist };
    }
    return { hands };
  }
}

function newState(): HandState {
  return {
    anchor: null,
    lastSeen: -Infinity,
    fist: false,
    filters: [
      new OneEuro(1.0, 3), new OneEuro(1.2, 4), new OneEuro(1.2, 4), // x (depth, noisiest), y, z: meters
      new OneEuro(1.0, 0.6), new OneEuro(1.0, 0.6), new OneEuro(1.0, 0.6), new OneEuro(1.0, 0.6), // quaternion
    ],
  };
}

/** One Euro filter (Casiez et al. 2012): smooth when still, quick when moving. */
class OneEuro {
  private x: number | null = null;
  private dx = 0;
  private t = 0;

  constructor(private minCutoff: number, private beta: number, private dCutoff = 1) {}

  reset() {
    this.x = null;
  }

  filter(value: number, t: number): number {
    if (this.x === null || t <= this.t) {
      if (this.x === null) {
        this.x = value;
        this.dx = 0;
      }
      this.t = t;
      return this.x;
    }
    const dt = t - this.t;
    this.t = t;
    const dx = (value - this.x) / dt;
    this.dx += alpha(dt, this.dCutoff) * (dx - this.dx);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
    this.x += alpha(dt, cutoff) * (value - this.x);
    return this.x;
  }
}

function alpha(dt: number, cutoff: number) {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
}

// Row-major 3×3 matrices and (w, x, y, z) quaternions.

function apply(m: number[], v: number[]) {
  return [0, 1, 2].map((r) => m[r * 3] * v[0] + m[r * 3 + 1] * v[1] + m[r * 3 + 2] * v[2]);
}

function multiply3(a: number[], b: number[]) {
  const out = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      for (let k = 0; k < 3; k++) out[r * 3 + c] += a[r * 3 + k] * b[k * 3 + c];
    }
  }
  return out;
}

function transpose3(m: number[]) {
  return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]];
}

/** Rotation matrix to quaternion (Shepperd's method). */
export function fromMatrix(m: number[]): number[] {
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = m;
  const trace = m00 + m11 + m22;
  let q: number[];
  if (trace > 0) {
    const s = Math.sqrt(trace + 1) * 2;
    q = [s / 4, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s];
  } else if (m00 > m11 && m00 > m22) {
    const s = Math.sqrt(1 + m00 - m11 - m22) * 2;
    q = [(m21 - m12) / s, s / 4, (m01 + m10) / s, (m02 + m20) / s];
  } else if (m11 > m22) {
    const s = Math.sqrt(1 + m11 - m00 - m22) * 2;
    q = [(m02 - m20) / s, (m01 + m10) / s, s / 4, (m12 + m21) / s];
  } else {
    const s = Math.sqrt(1 + m22 - m00 - m11) * 2;
    q = [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, s / 4];
  }
  return normalize(q);
}

/** Shrink a rotation to at most `max` radians about the same axis. */
function capAngle(q: number[], max: number): number[] {
  const w = q[0] < 0 ? q.map((v) => -v) : q;
  const angle = 2 * Math.acos(Math.min(1, w[0]));
  if (angle <= max) return w;
  const s = Math.sin(angle / 2);
  const axis = [w[1] / s, w[2] / s, w[3] / s];
  const h = max / 2;
  return [Math.cos(h), axis[0] * Math.sin(h), axis[1] * Math.sin(h), axis[2] * Math.sin(h)];
}

function qmul(a: number[], b: number[]): number[] {
  return [
    a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
    a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
    a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
    a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  ];
}

function dot(a: number[], b: number[]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

function normalize(q: number[]): number[] {
  const n = Math.hypot(...q);
  return n < 1e-12 ? [1, 0, 0, 0] : q.map((v) => v / n);
}
