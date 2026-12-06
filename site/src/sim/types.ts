// Shapes of the files written by shadow-hand-teleop/scripts/export_web_scene.py
// and export_web_episodes.py.

export interface CameraView {
  lookat: [number, number, number];
  distance: number;
  azimuth: number;
  elevation: number;
}

export interface Target {
  kind: "box" | "round";
  body: string | null; // null: the fixed tray
  center?: [number, number];
  half?: [number, number];
  radius?: number;
  margin: number;
  top?: number;
}

export interface Step {
  name: string;
  object: string;
  upright: boolean;
  target: Target;
}

export interface SideMeta {
  goal_mocap: number;
  wrist_body: number;
  palm_body: number;
  drive_weld: number;
  elbow_actuator: number;
  elbow_qpos: number;
  fist: { actuator: number; name: string; closed: number }[];
  assist_welds: Record<string, number>;
  hand_geoms: Record<string, number>;
}

export type Side = "left" | "right";
export const SIDES: Side[] = ["left", "right"];

export interface SceneMeta {
  task: string;
  mujoco: string;
  nq: number;
  timestep: number;
  home_qpos: number[];
  home_ctrl: number[];
  cameras: { operator: CameraView; overview: CameraView };
  keyboard: { move: number; rotate_deg: number; close_seconds: number; open_seconds: number };
  steps: Step[];
  held_objects: string[];
  sides: Record<Side, SideMeta>;
  objects: Record<string, number>;
  assist: {
    on_closure: number;
    off_closure: number;
    lost_seconds: number;
    settle_seconds: number;
    settle_change: number;
  };
  assets: string[];
}

export interface Segment {
  phase: string;
  start: number;
  end: number;
  side: string | null;
  object: string | null;
}

export interface EpisodeInfo {
  id: string;
  task: string;
  source: string;
  outcome: string;
  failure_reason: string | null;
  grasp_assist: boolean;
  duration: number;
  fps: number;
  frames: number;
  nq: number;
  segments: Segment[];
}

export const PHASE_COLORS: Record<string, string> = {
  idle: "#3a414d", reach: "#6aa9ff", grasp: "#f2c14e", lift: "#f28f3b", transport: "#b48cf2",
  place: "#4fd1c5", release: "#7bd88f", retreat: "#8e99ab", recover: "#e5484d",
};
