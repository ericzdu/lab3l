// Read a recorded episode (episode.h5 from shadow-hand-teleop's episode_recorder.py)
// in the browser and convert it for replay the same way
// shadow-hand-teleop/scripts/export_web_episodes.py does. Nothing leaves the browser.
import type { EpisodeInfo, Segment } from "../sim/types";

const SIM = `${import.meta.env.BASE_URL}sim/`;
export const REPLAY_FPS = 30;

export interface ImportedVideo {
  camera: string;
  fileName: string;
  url: string;
  /** Sim time of each video frame, relative to the episode start (video/<camera>/frame_time). */
  frameTime: Float64Array | null;
  fps: number | null;
}

export interface ImportedEpisode {
  key: string;
  info: EpisodeInfo;
  frames: Float32Array;
  videos: ImportedVideo[];
  fileName: string;
  folder: string;
  bytes: number;
  samples: number;
  groups: string[];
  labeled: boolean;
  schema: string | null;
  operator: string | null;
  created: string | null;
}

export interface PickedFile {
  file: File;
  /** Path inside the chosen folder, or just the name. */
  path: string;
}

type Json = Record<string, unknown>;

const VIDEO = /\.(mp4|webm|mov|m4v)$/i;

function folderOf(path: string) {
  const i = path.lastIndexOf("/");
  return i < 0 ? "" : path.slice(0, i);
}

/** Group picked files into episodes: one .h5 per folder, with that folder's JSON and videos. */
export function groupEpisodes(files: PickedFile[]) {
  const h5s = files.filter((f) => /\.(h5|hdf5)$/i.test(f.file.name));
  const looseFolders = new Set(h5s.map((f) => folderOf(f.path)));
  const groups = h5s.map((h5) => {
    const folder = folderOf(h5.path);
    const sameFolder = (f: PickedFile) => folderOf(f.path) === folder;
    return {
      h5,
      folder,
      json: files.find((f) => sameFolder(f) && f.file.name.endsWith(".json")) ?? null,
      videos: files.filter((f) => sameFolder(f) && VIDEO.test(f.file.name)),
    };
  });
  const ignored = files.filter((f) => !/\.(h5|hdf5)$/i.test(f.file.name) && !looseFolders.has(folderOf(f.path)));
  return { groups, ignored };
}

let counter = 0;

/** One episode: episode.h5 (+ optional episode.json and camera videos). */
export async function importEpisode(group: ReturnType<typeof groupEpisodes>["groups"][number]): Promise<ImportedEpisode> {
  const { default: h5wasm, ready } = await import("h5wasm");
  const { FS } = await ready;
  const path = `/import_${++counter}.h5`;
  FS.writeFile(path, new Uint8Array(await group.h5.file.arrayBuffer()));
  const file = new h5wasm.File(path, "r");
  let metadata: Json | null = null;
  let time: Float64Array, qpos: ArrayLike<number>, nq: number;
  const frameTimes: Record<string, Float64Array> = {};
  let groups: string[] = [];
  try {
    const attr = file.attrs["metadata"]?.value;
    if (typeof attr === "string") metadata = JSON.parse(attr) as Json;
    groups = file.keys();
    const timeSet = file.get("time/sim");
    const qposSet = file.get("robot/qpos");
    if (!(timeSet instanceof h5wasm.Dataset) || !(qposSet instanceof h5wasm.Dataset)) {
      throw new Error("it has no time/sim or robot/qpos, so it isn't an episode recording");
    }
    time = Float64Array.from(timeSet.value as ArrayLike<number>);
    qpos = qposSet.value as ArrayLike<number>;
    const shape = qposSet.shape ?? [];
    if (shape.length !== 2 || shape[0] !== time.length) throw new Error("robot/qpos and time/sim have different lengths");
    nq = shape[1];
    const video = file.get("video");
    if (video instanceof h5wasm.Group) {
      for (const camera of video.keys()) {
        const set = file.get(`video/${camera}/frame_time`);
        if (set instanceof h5wasm.Dataset) frameTimes[camera] = Float64Array.from(set.value as ArrayLike<number>);
      }
    }
  } finally {
    file.close();
    FS.unlink(path);
  }

  // episode.json repeats the metadata; prefer the HDF5 copy, fall back to the JSON.
  if (!metadata && group.json) metadata = JSON.parse(await group.json.file.text()) as Json;
  if (!metadata) throw new Error("it has no metadata, and no episode.json was given");
  const task = String(metadata.task ?? "");
  const id = String(metadata.episode_id ?? group.h5.file.name.replace(/\.(h5|hdf5)$/i, ""));
  if (!task) throw new Error("its metadata names no task");
  if (time.length < 2) throw new Error("it has fewer than two samples");

  const scene = await fetch(`${SIM}${task}/meta.json`);
  if (!scene.ok) throw new Error(`this site has no scene for the task "${task}", so it can't be replayed`);
  const sceneNq = ((await scene.json()) as { nq: number }).nq;
  if (sceneNq !== nq) throw new Error(`robot/qpos has ${nq} values per sample, the ${task} scene has ${sceneNq}`);

  // Nearest earlier sample at each frame time (keeps quaternions valid).
  const t0 = time[0];
  const count = Math.floor((time[time.length - 1] - t0) * REPLAY_FPS + 1e-9) + 1;
  const frames = new Float32Array(count * nq);
  let j = 0;
  for (let k = 0; k < count; k++) {
    const t = t0 + k / REPLAY_FPS;
    while (j + 1 < time.length && time[j + 1] <= t) j++;
    for (let q = 0; q < nq; q++) frames[k * nq + q] = qpos[j * nq + q];
  }

  const labels = (metadata.labels ?? null) as Json | null;
  const outcome = (labels?.outcome ?? {}) as Json;
  const round = (x: number) => Math.round(x * 1000) / 1000;
  const segments: Segment[] = ((labels?.segments ?? []) as Json[]).map((s) => ({
    phase: String(s.phase),
    start: round(Number(s.start_t) - t0),
    end: round(Number(s.end_t) - t0),
    side: (s.side ?? null) as Segment["side"],
    object: (s.object ?? null) as string | null,
  }));

  const videoMeta = (metadata.video ?? {}) as Json;
  const videos = group.videos.map(({ file: v }) => {
    const camera = v.name.match(/^cam_(.+)\.\w+$/)?.[1] ?? v.name.replace(/\.\w+$/, "");
    const ft = frameTimes[camera];
    return {
      camera,
      fileName: v.name,
      url: URL.createObjectURL(v),
      frameTime: ft ? ft.map((t) => t - t0) : null,
      fps: typeof videoMeta.fps === "number" ? videoMeta.fps : null,
    };
  });

  return {
    key: `${id}-${counter}`,
    info: {
      id, task,
      source: String(metadata.source ?? "unknown"),
      outcome: String(outcome.outcome ?? "not_evaluated"),
      failure_reason: (outcome.failure_reason ?? null) as string | null,
      grasp_assist: Boolean(metadata.grasp_assist),
      duration: round(time[time.length - 1] - t0),
      fps: REPLAY_FPS,
      frames: count,
      nq,
      segments,
    },
    frames,
    videos,
    fileName: group.h5.file.name,
    folder: group.folder,
    bytes: group.h5.file.size,
    samples: time.length,
    groups,
    labeled: !!labels,
    schema: metadata.schema_version != null ? String(metadata.schema_version) : null,
    operator: metadata.operator ? String(metadata.operator) : null,
    created: metadata.created_utc ? String(metadata.created_utc) : null,
  };
}

/** The replay file the site serves: float32 frames, gzipped. */
export async function replayFile(frames: Float32Array): Promise<Blob> {
  const stream = new Blob([frames.slice().buffer]).stream().pipeThrough(new CompressionStream("gzip"));
  return new Response(stream).blob();
}

/** The site's index.json with these episodes added (same order as the export script). */
export async function mergedIndex(episodes: EpisodeInfo[]): Promise<string> {
  const response = await fetch(`${SIM}episodes/index.json`);
  const current = response.ok ? ((await response.json()) as { episodes: EpisodeInfo[] }).episodes : [];
  const ids = new Set(episodes.map((e) => e.id));
  const all = [...current.filter((e) => !ids.has(e.id)), ...episodes];
  all.sort((a, b) => a.task.localeCompare(b.task) || a.id.localeCompare(b.id));
  return JSON.stringify({ episodes: all }, null, 1) + "\n";
}

export function download(name: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Every file under dropped folders (drag and drop gives entries, not files). */
export async function droppedFiles(items: DataTransferItemList): Promise<PickedFile[]> {
  const out: PickedFile[] = [];
  const walk = async (entry: FileSystemEntry, prefix: string): Promise<void> => {
    if (entry.isFile) {
      const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
      out.push({ file, path: prefix + file.name });
    } else if (entry.isDirectory) {
      const reader = (entry as FileSystemDirectoryEntry).createReader();
      for (;;) {
        const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
        if (!batch.length) break;
        for (const child of batch) await walk(child, `${prefix}${entry.name}/`);
      }
    }
  };
  const entries = Array.from(items).map((item) => item.webkitGetAsEntry()).filter((e): e is FileSystemEntry => !!e);
  for (const entry of entries) await walk(entry, "");
  return out;
}
