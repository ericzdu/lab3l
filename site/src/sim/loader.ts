import type { MainModule, MjData, MjModel } from "@mujoco/mujoco";
import wasmUrl from "@mujoco/mujoco/mujoco.wasm?url";
import type { EpisodeInfo, SceneMeta } from "./types";

const SIM = `${import.meta.env.BASE_URL}sim/`;

let modulePromise: Promise<MainModule> | null = null;

/** The MuJoCo WebAssembly module, loaded once on first use. */
export function loadMujoco(): Promise<MainModule> {
  modulePromise ??= import("@mujoco/mujoco").then(({ default: factory }) =>
    factory({ locateFile: (path: string) => (path.endsWith(".wasm") ? wasmUrl : path) }),
  );
  return modulePromise;
}

async function fetchBytes(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url} (${response.status})`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  // Files are stored gzipped. A server may already have inflated them
  // (Content-Encoding), so only inflate when the gzip magic bytes are there.
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export interface LoadedScene {
  mj: MainModule;
  model: MjModel;
  data: MjData;
  meta: SceneMeta;
}

/** Fetch a task's exported scene, write it into MuJoCo's file system, compile it. */
export async function loadScene(task: string, onProgress?: (done: number, total: number) => void): Promise<LoadedScene> {
  const [mj, meta, xml] = await Promise.all([
    loadMujoco(),
    fetch(`${SIM}${task}/meta.json`).then((r) => r.json() as Promise<SceneMeta>),
    fetch(`${SIM}${task}/scene.xml`).then((r) => r.text()),
  ]);
  const dir = `/scene_${task}`;
  const fs = mj.FS;
  if (!fs.analyzePath(dir, false).exists) fs.mkdir(dir);
  let done = 0;
  onProgress?.(done, meta.assets.length);
  await Promise.all(
    meta.assets.map(async (name) => {
      const path = `${dir}/${name}`;
      if (!fs.analyzePath(path, false).exists) fs.writeFile(path, await fetchBytes(`${SIM}assets/${name}.gz`));
      onProgress?.(++done, meta.assets.length);
    }),
  );
  fs.writeFile(`${dir}/scene.xml`, xml);
  const model = mj.MjModel.from_xml_path(`${dir}/scene.xml`);
  const data = new mj.MjData(model);
  return { mj, model, data, meta };
}

export async function loadEpisodeIndex(): Promise<EpisodeInfo[]> {
  const response = await fetch(`${SIM}episodes/index.json`);
  if (!response.ok) return [];
  return ((await response.json()) as { episodes: EpisodeInfo[] }).episodes;
}

export async function loadEpisodeFrames(episode: EpisodeInfo): Promise<Float32Array> {
  const bytes = await fetchBytes(`${SIM}episodes/${episode.id}.bin.gz`);
  const frames = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
  if (frames.length !== episode.frames * episode.nq) throw new Error(`Episode ${episode.id} has the wrong size`);
  return frames;
}
