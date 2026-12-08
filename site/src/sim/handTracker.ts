import { HandLandmarker, type Landmark, type NormalizedLandmark } from "@mediapipe/tasks-vision";
// Served from this site (bundled by Vite and public/mediapipe), never a CDN.
import wasmLoaderPath from "@mediapipe/tasks-vision/vision_wasm_internal.js?url";
import wasmBinaryPath from "@mediapipe/tasks-vision/vision_wasm_internal.wasm?url";
import type { Side } from "./types";

// Webcam hand tracking for the Demo page, with MediaPipe Hand Landmarker.
// Camera frames are processed in the browser and never leave it. The video is
// read unmirrored, so handedness and axes are the camera's: x right, y down,
// z away from the camera (world landmarks are meters about the hand's center).

const MODEL_URL = `${import.meta.env.BASE_URL}mediapipe/hand_landmarker.task`;
const PALM = [0, 5, 9, 13, 17]; // wrist and the four finger knuckles
const PALM_SEGMENTS: [number, number][] = [[0, 5], [0, 9], [0, 17], [5, 17]];
const FINGERS: [number, number][] = [[5, 8], [9, 12], [13, 16], [17, 20]]; // knuckle, tip

/** One tracked hand, measured in the camera's frame. */
export interface HandPose {
  /** Palm center in the image, normalized 0..1 (unmirrored). */
  center: [number, number];
  /** Palm size in pixels per meter of real palm: grows as the hand nears the camera. */
  scale: number;
  /** Palm orientation in camera axes, a row-major 3×3 rotation. */
  rotation: number[];
  /** Fingertip-to-wrist over knuckle-to-wrist distance: about 2 open, about 1 in a fist. */
  extension: number;
}

export interface HandFrame {
  hands: Partial<Record<Side, HandPose>>;
  /** Image landmarks per hand, for drawing the preview. */
  drawn: { side: Side; points: NormalizedLandmark[] }[];
  /** Video height over width. */
  aspect: number;
}

export class CameraError extends Error {}

export class HandTracker {
  private lastVideoTime = -1;

  private constructor(private video: HTMLVideoElement, private stream: MediaStream, private landmarker: HandLandmarker) {}

  /** Ask for the camera, load the model, and start the video in `video`. */
  static async start(video: HTMLVideoElement): Promise<HandTracker> {
    if (!navigator.mediaDevices?.getUserMedia) throw new CameraError("This browser can't use a webcam here.");
    const landmarkerPromise = createLandmarker();
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
    } catch (e) {
      landmarkerPromise.then((l) => l.close(), () => {});
      const name = e instanceof DOMException ? e.name : "";
      if (name === "NotAllowedError" || name === "SecurityError") {
        throw new CameraError("Camera access was blocked. Allow it in your browser's site settings, then try again.");
      }
      if (name === "NotFoundError" || name === "OverconstrainedError") throw new CameraError("No webcam was found.");
      if (name === "NotReadableError") throw new CameraError("The webcam is in use by another app.");
      throw new CameraError(`The webcam could not start${e instanceof Error ? `: ${e.message}` : "."}`);
    }
    let landmarker: HandLandmarker;
    try {
      landmarker = await landmarkerPromise;
      video.srcObject = stream;
      video.muted = true;
      video.playsInline = true;
      await video.play();
    } catch (e) {
      stream.getTracks().forEach((t) => t.stop());
      throw new CameraError(`Hand tracking failed to load${e instanceof Error ? `: ${e.message}` : "."}`);
    }
    return new HandTracker(video, stream, landmarker);
  }

  /** Track the newest video frame; null when there is no new frame yet. */
  detect(now: number): HandFrame | null {
    const video = this.video;
    if (video.readyState < 2 || video.currentTime === this.lastVideoTime) return null;
    this.lastVideoTime = video.currentTime;
    const width = video.videoWidth, height = video.videoHeight;
    const result = this.landmarker.detectForVideo(video, now);
    const found = result.landmarks.map((points, i) => ({
      points, world: result.worldLandmarks[i], label: result.handedness[i]?.[0]?.categoryName,
    }));
    // Two hands: the one further right in the (unmirrored) image is the person's
    // left. That is steadier than the handedness guess, which is used for one hand.
    let sides: Side[];
    if (found.length >= 2) {
      sides = found[0].points[0].x > found[1].points[0].x ? ["left", "right"] : ["right", "left"];
    } else {
      sides = found.map((f) => (f.label === "Left" ? "left" : "right"));
    }
    const frame: HandFrame = { hands: {}, drawn: [], aspect: height / width };
    found.slice(0, 2).forEach((f, i) => {
      const side = sides[i];
      frame.drawn.push({ side, points: f.points });
      const pose = measure(f.points, f.world, width, height);
      if (pose) frame.hands[side] = pose;
    });
    return frame;
  }

  stop() {
    this.stream.getTracks().forEach((t) => t.stop());
    this.video.srcObject = null;
    this.landmarker.close();
  }
}

async function createLandmarker(): Promise<HandLandmarker> {
  const fileset = { wasmLoaderPath, wasmBinaryPath };
  const options = (delegate: "GPU" | "CPU") => ({
    baseOptions: { modelAssetPath: MODEL_URL, delegate },
    runningMode: "VIDEO" as const,
    numHands: 2,
    minHandDetectionConfidence: 0.6,
    minHandPresenceConfidence: 0.6,
    minTrackingConfidence: 0.5,
  });
  try {
    return await HandLandmarker.createFromOptions(fileset, options("GPU"));
  } catch {
    return await HandLandmarker.createFromOptions(fileset, options("CPU"));
  }
}

function measure(points: NormalizedLandmark[], world: Landmark[] | undefined, width: number, height: number): HandPose | null {
  if (!world || world.length < 21 || points.length < 21) return null;
  const center: [number, number] = [0, 0];
  for (const i of PALM) {
    center[0] += points[i].x / PALM.length;
    center[1] += points[i].y / PALM.length;
  }
  // Distance from the camera without knowing its lens: the palm's length in
  // pixels over the same segments' real length across the image plane (from
  // the metric world landmarks), so turning the hand changes it little.
  let pixels = 0, meters = 0;
  for (const [a, b] of PALM_SEGMENTS) {
    pixels += Math.hypot((points[a].x - points[b].x) * width, (points[a].y - points[b].y) * height);
    meters += Math.hypot(world[a].x - world[b].x, world[a].y - world[b].y);
  }
  if (meters < 1e-4) return null;

  const w = (i: number) => [world[i].x, world[i].y, world[i].z];
  const forward = unit(sub(w(9), w(0))); // wrist -> middle knuckle
  const across = sub(w(5), w(17)); // pinky knuckle -> index knuckle
  const normal = unit(cross(forward, across));
  if (length(forward) < 0.5 || length(normal) < 0.5) return null; // degenerate landmarks
  const side = cross(normal, forward);
  // Columns: forward, side, normal.
  const rotation = [
    forward[0], side[0], normal[0],
    forward[1], side[1], normal[1],
    forward[2], side[2], normal[2],
  ];

  const wrist = w(0);
  let extension = 0;
  for (const [knuckle, tip] of FINGERS) {
    extension += length(sub(w(tip), wrist)) / Math.max(1e-4, length(sub(w(knuckle), wrist))) / FINGERS.length;
  }
  return { center, scale: pixels / meters, rotation, extension };
}

/** Draw the tracked hands over the (mirrored) preview. */
export function drawHands(canvas: HTMLCanvasElement, frame: HandFrame | null) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  if (!frame) return;
  const colors: Record<Side, string> = { left: "#3b82f6", right: "#f97316" };
  for (const { side, points } of frame.drawn) {
    // Mirrored, like the preview video, so it reads like a mirror.
    const at = (p: NormalizedLandmark) => [(1 - p.x) * width, p.y * height];
    ctx.strokeStyle = ctx.fillStyle = colors[side];
    ctx.lineWidth = 2;
    for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
      const [x1, y1] = at(points[start]), [x2, y2] = at(points[end]);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    for (const p of points) {
      const [x, y] = at(p);
      ctx.beginPath();
      ctx.arc(x, y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function sub(a: number[], b: number[]) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function cross(a: number[], b: number[]) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

function length(a: number[]) {
  return Math.hypot(a[0], a[1], a[2]);
}

function unit(a: number[]): number[] {
  const n = length(a);
  return n < 1e-9 ? [0, 0, 0] : [a[0] / n, a[1] / n, a[2] / n];
}
