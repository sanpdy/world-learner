/** Reads .wlreplay files. The format is described in src/worldlearner/scene/replay.py. */

export type Shape = [form: "box" | "sphere" | "capsule" | "cylinder", size: number[], position: number[]];
/** With `of`, the number is the entity of another body of that kind, or -1. */
export type Value = [name: string, low: number, high: number, options?: string[], of?: string];

/** Rows of letters. See `SceneDescription.colors`. */
export type Picture = string[];
export type Tile = [name: string, color: string, height: number, pictures: Picture[]];
export interface Layer {
  name: string;
  columns: number;
  rows: number;
  tiles: Tile[];
  look: "ground" | "things" | "areas" | "effects";
}

export interface Kind {
  name: string;
  shapes: Shape[];
  values: Value[];
  color?: string | null;
  pictures?: Picture[];
  side?: string;
  look?: string;
  looks?: number;
  /** A 3D model to draw instead, if there is one of this name. */
  model?: [name: string, part: string, scale: number, turn: number, at: number[]] | null;
  /** Which of its values say whose child it is and so on, if it is remembered when it is gone. */
  past?: [parents: string[], partner: string, leader: string, size: string] | null;
}

export interface Scene {
  dimensions: 2 | 3;
  seconds_per_tick: number;
  low: [number, number, number];
  high: [number, number, number];
  kinds: Kind[];
  numbers: Value[];
  seen_from?: "side" | "above";
  /** The kind to keep in sight. */
  follow?: string;
  layers?: Layer[];
  colors?: Record<string, string>;
  ground?: "tiles" | "grass" | "sand" | "snow" | "stone";
}

export interface SceneEvent {
  tick: number;
  name: string;
  who: number;
  other: number;
  text: string;
  /** It matters only to those who follow `who` or `other`. */
  small: boolean;
}

export interface Frame {
  tick: number;
  final: boolean;
  entity: Int32Array;
  kind: Int32Array;
  position: Float32Array;
  rotation: Float32Array;
  values: Float32Array;
  numbers: Float32Array;
  /** The tile of each square, layer after layer. The same array as before if nothing changed. */
  cells: Uint8Array;
}

/** Somebody who is there, or was. Ticks come before entities. */
export interface Remembered {
  entity: number;
  kind: number;
  name: string;
  side: number;
  born: number;
  /** -1 as long as they are there. */
  gone: number;
  parents: number[];
  partners: [tick: number, entity: number][];
  leaders: [tick: number, entity: number][];
}

/** Who was there until now, and how large they were. See src/worldlearner/scene/past.py. */
export class Past {
  readonly bodies = new Map<number, Remembered>();
  readonly children = new Map<number, number[]>();
  /** Whom somebody has led, such as a kingdom. */
  readonly led = new Map<number, Set<number>>();
  sizes: [tick: number, sizes: [entity: number, size: number][]][] = [];
  /** Goes up with every change. */
  version = 0;

  add(news: News | undefined) {
    if (!news) return;
    this.version++;
    if (news.fresh) {
      for (const all of [this.bodies, this.children, this.led]) all.clear();
      this.sizes = [];
    }
    for (const [entity, kind, name, side, born, gone, parents, partners, leaders] of news.bodies ?? []) {
      if (!this.bodies.has(entity)) for (const parent of parents) this.children.set(parent, [...(this.children.get(parent) ?? []), entity]);
      for (const [, leader] of leaders) this.led.set(leader, (this.led.get(leader) ?? new Set()).add(entity));
      this.bodies.set(entity, { entity, kind, name, side, born, gone, parents, partners, leaders });
    }
    for (const one of news.sizes ?? []) this.sizes.push(one);
  }
}

interface News {
  fresh?: boolean;
  bodies?: [entity: number, kind: number, name: string, side: number, born: number, gone: number, parents: number[], partners: [number, number][], leaders: [number, number][]][];
  sizes?: [tick: number, sizes: [entity: number, size: number][]][];
}

export interface Replay {
  scene: Scene;
  frames: Frame[];
  events: SceneEvent[];
  past: Past;
  /** How many values each entity has in `Frame.values`. */
  width: number;
  /** For a world that goes on: `frames` are the latest ones, and more are added. */
  live?: boolean;
}

/** Something that a person can do to a world that goes on live. */
export interface Power {
  name: string;
  about: string;
  group: string;
  /** How far around a place it works at first. Below 0 it needs no place. */
  brush: number;
  picture: Picture;
}

export interface About {
  player?: { name: string; run: string | null; step: number };
  powers?: Power[];
  /** Whether the world can be saved, and what had happened before it was. */
  lasting?: boolean;
  history?: [tick: number, name: string, who: number, other: number, text: string, small: boolean][];
  past?: News;
}

const VERSION = 2;

async function unpack(packed: ArrayBuffer): Promise<ArrayBuffer> {
  const stream = new Blob([packed]).stream().pipeThrough(new DecompressionStream("deflate"));
  return new Response(stream).arrayBuffer();
}

export async function readReplay(file: ArrayBuffer): Promise<Replay> {
  const view = new DataView(file);
  const text = new TextDecoder();
  if (text.decode(file.slice(0, 8)) !== "WLREPLAY") throw new Error("this file is not a replay");
  const version = view.getUint32(8, true);
  if (version < 1 || version > VERSION) throw new Error(`this replay has format ${version}, and the Studio reads ${VERSION}`);

  let scene: Scene | undefined;
  let width = 0;
  const frames: Frame[] = [];
  const events: SceneEvent[] = [];
  const past = new Past();
  for (let at = 12; at + 24 <= file.byteLength; ) {
    const kind = text.decode(file.slice(at, at + 4));
    const size = view.getUint32(at + 4, true);
    at += 24;
    if (at + size > file.byteLength) break; // the recording was cut short
    const body = await unpack(file.slice(at, at + size));
    at += size;
    if (kind === "HEAD") {
      scene = (JSON.parse(text.decode(body)) as { scene: Scene }).scene;
      width = Math.max(0, ...scene.kinds.map((k) => k.values.length));
    } else if (kind === "TICK" && scene) {
      addBlock(body, scene, width, frames, events, past);
    }
  }
  if (!scene || !frames.length) throw new Error("this replay holds no frames");
  return { scene, frames, events, past, width };
}

/** Reads a replay while it is still being written, frame by frame. */
export async function readLive(stream: ReadableStream<Uint8Array>, onStart: (replay: Replay, about: About) => void, onFrames: () => void) {
  const reader = stream.getReader();
  let waiting = new Uint8Array(0);
  let replay: Replay | undefined;
  let begun = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (value) {
      const joined = new Uint8Array(waiting.length + value.length);
      joined.set(waiting);
      joined.set(value, waiting.length);
      waiting = joined;
    }
    const text = new TextDecoder();
    const name = (at: number) => text.decode(waiting.subarray(at, at + 4));
    if (!begun && waiting.length >= 12 && name(0) !== "FAIL") {
      waiting = waiting.slice(12);
      begun = true;
    }
    if (done && waiting.length >= 4 && name(0) === "FAIL") throw new Error(text.decode(waiting.subarray(4)));
    while (begun && waiting.length >= 24 && name(0) !== "FAIL") {
      const size = new DataView(waiting.buffer, waiting.byteOffset).getUint32(4, true);
      if (waiting.length < 24 + size) break;
      const kind = name(0);
      const body = await unpack(waiting.slice(24, 24 + size).buffer);
      waiting = waiting.slice(24 + size);
      if (kind === "HEAD") {
        const { scene, about } = JSON.parse(text.decode(body)) as { scene: Scene; about: About };
        const events = (about.history ?? []).map(([tick, name, who, other, text, small]) => ({ tick, name, who, other, text, small }));
        const past = new Past();
        past.add(about.past);
        replay = { scene, frames: [], events, past, width: Math.max(0, ...scene.kinds.map((k) => k.values.length)), live: true };
        onStart(replay, about);
      } else if (kind === "TICK" && replay) {
        addBlock(body, replay.scene, replay.width, replay.frames, replay.events, replay.past);
        if (replay.frames.length > 90) replay.frames.splice(0, 30);
        if (replay.events.length > 20000) replay.events.splice(0, 5000);
        onFrames();
      }
    }
    if (done) return;
  }
}

function addBlock(body: ArrayBuffer, scene: Scene, width: number, frames: Frame[], events: SceneEvent[], past: Past) {
  const length = new DataView(body).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(body, 4, length))) as {
    frames: [tick: number, count: number, final: number][];
    events: [frame: number, name: string, who: number, other: number, text: string, small?: boolean][];
    past?: News;
  };
  past.add(head.past);
  const total = head.frames.reduce((sum, [, count]) => sum + count, 0);
  let at = 4 + length;
  const integers = (count: number) => (at += count * 4, new Int32Array(body, at - count * 4, count));
  const floats = (count: number) => (at += count * 4, new Float32Array(body, at - count * 4, count));
  const entity = integers(total);
  const kind = integers(total);
  const position = floats(total * 3);
  const rotation = floats(total * 4);
  const values = floats(total * width);
  const numbers = floats(head.frames.length * scene.numbers.length);
  const squares = (scene.layers ?? []).reduce((sum, layer) => sum + layer.columns * layer.rows, 0);
  let cells = new Uint8Array(squares);
  let from = 0;
  head.frames.forEach(([tick, count, final], i) => {
    const to = from + count;
    const change = new Uint8Array(body, at + i * squares, squares);
    if (i === 0) cells = change;
    else if (change.some((bits) => bits !== 0)) cells = cells.map((was, k) => was ^ change[k]!);
    frames.push({
      tick,
      final: final === 1,
      entity: entity.subarray(from, to),
      kind: kind.subarray(from, to),
      position: position.subarray(from * 3, to * 3),
      rotation: rotation.subarray(from * 4, to * 4),
      values: values.subarray(from * width, to * width),
      numbers: numbers.subarray(i * scene.numbers.length, (i + 1) * scene.numbers.length),
      cells,
    });
    from = to;
  });
  for (const [frame, name, who, other, said, small = false] of head.events)
    events.push({ tick: head.frames[frame]![0], name, who, other, text: said, small });
}
