/** Talking to the Studio server. The token comes after the # of the address and stays in this tab. */

export type Status = "running" | "finished" | "stopped" | "failed" | "interrupted" | "damaged";
export type Json = null | boolean | number | string | Json[] | { [name: string]: Json };
export type Config = { [name: string]: Json };
export type Flat = Record<string, Json>;

export interface Entry {
  id: string;
  name: string;
  created: string;
  status: Status;
  step: number;
  parent: string | null;
  /** The name of its world. */
  world: string;
}

export interface Job {
  id: string;
  run: string;
  command: string;
  state: "running" | "finished" | "failed";
  said: string;
}

export interface Evaluation {
  time: string;
  step: number;
  episodes: number;
  seed: number;
  sample: boolean;
  returns: Record<string, number[]>;
  lengths: Record<string, number[]>;
  failed_worlds: number;
  unfinished_worlds: number;
  replays: string[];
  /** For rivals, 1 for each win, 0.5 for a draw and 0 for a loss. */
  scores?: Record<string, number[]>;
  /** Who the opponent was in a match, or "" if all of them followed the same policy. */
  against?: string;
  /** The same starts, with actions chosen in other ways. Older evaluations have none. */
  compared?: Record<string, Record<string, { return: number; score?: number }>>;
  /** For each group, how often things happened in an episode. */
  events?: Record<string, Record<string, number>>;
  /** The numbers of the world at a few moments. */
  course?: Record<string, number>[];
}

export interface Ratings {
  time: string;
  /** For each pair. */
  games: number;
  players: { name: string; run: string | null; step: number | null; rating: number }[];
}

export interface ReplayFile {
  name: string;
  step: number;
  label: string;
  world: number;
}

export interface Group {
  slots: number;
  observation: Record<string, { shape: number[]; meaning: string }>;
  action: Record<string, { options?: string[]; size?: number; low?: number; high?: number }>;
  reward_terms: string[];
  /** The reward for winning, if they play against each other. */
  rivals?: string;
  /** The side of each slot. Those on the same side win together. */
  sides?: number[];
}

export interface Detail {
  id: string;
  name: string;
  created: string;
  seed: number;
  status: Status;
  parent: { run: string; step: number } | null;
  config: Config;
  world: { name: string; max_ticks: number | null; groups: Record<string, Group>; sides?: number; scripted?: string[]; limits?: Limits } | null;
  provenance: Config;
  /** Whether the world still has the rules that this Run learned. */
  code: "installed" | "same" | "changed" | "gone";
  events: { kind: string; time: string; step: number; error?: string }[];
  checkpoints: number[];
  evaluations: Evaluation[];
  ratings: Ratings | null;
  replays: ReplayFile[];
}

export interface Metrics {
  steps: number[];
  series: Record<string, (number | null)[]>;
}

/** What the settings of a world can be. */
export type Limits = Record<string, { low?: number; high?: number; options?: Json[] }>;

/** Several settings of a world, trained and measured next to each other. */
export interface Experiment {
  id: string;
  name: string;
  world: string;
  state: "running" | "finished" | "interrupted";
  done: number;
  count: number;
  seeds: number;
  /** The Run that is learning now. */
  running: string | null;
  /** Who the opponent was, if the agents are rivals. */
  against: string;
  /** The best first. */
  rows: {
    name: string;
    changes: Flat;
    groups: Record<string, { by: "return" | "score"; mean: number; low: number; high: number }>;
    runs: string[];
  }[];
  advice: string;
}

/** How an AI assistant gets to the worlds of this Studio. */
export interface Assist {
  command: string;
  args: string[];
  line: string;
}

/** What a person chose for a kind. `scale` is 1 if it is as high as the shapes, `turn` in degrees. */
export interface Look {
  model: string;
  scale: number;
  turn: number;
  up: number;
}

export interface World {
  /** Only worlds in a folder have one. The others came with WorldLearner. */
  folder?: string;
  config: Config;
  error?: string;
  /** The 3D models that its kinds can wear, with something that changes when a file does. */
  models?: Record<string, string>;
  /** What the person chose instead of what the world says. */
  looks?: Record<string, Look>;
}

export interface Problem {
  tick: number | null;
  where: string;
  message: string;
  fix: string;
}

/** How a world plays at this moment. While its code has a mistake, only `problems` is there. */
export interface Preview {
  number: number;
  checked?: boolean;
  problems: Problem[];
  endings?: number;
  /** The settings of the world before any changes that are only being tried. */
  defaults?: Config;
  limits?: Limits;
  world?: NonNullable<Detail["world"]>;
  player?: { run: string | null; name: string; step: number; misfit: string };
  earned?: Record<string, Record<string, number>>;
  replay?: string | null;
}

/** A world that was saved while it went on live. */
export interface SavedWorld {
  id: string;
  world: string;
  created: string;
  /** Nobody asked for it: it was saved when the page was left. */
  left: boolean;
  player: { name: string; run: string | null; step: number };
  /** How long it had gone on, in its own time. */
  seconds: number;
  /** How many agents of each group were there. */
  there: Record<string, number>;
  picture: string;
}

/** Send a file as it is. */
export const upload = async <T>(path: string, file: Blob): Promise<T> => (await ask(path, { method: "POST", body: file })).json();

/** The world that `wl dev` was started with. */
export const firstWorld = new URLSearchParams(location.search).get("world");

const given = location.hash.slice(1);
if (given) {
  sessionStorage.setItem("token", given);
  history.replaceState(null, "", location.pathname);
}
const headers = { Authorization: `Bearer ${sessionStorage.getItem("token") ?? ""}` };

async function ask(path: string, more: RequestInit = {}): Promise<Response> {
  const answer = await fetch(`/api${path}`, { ...more, headers });
  if (!answer.ok) {
    const body = (await answer.json().catch(() => ({}))) as { error?: string };
    throw new Error(body.error ?? `the server answered ${answer.status}`);
  }
  return answer;
}

export const get = async <T>(path: string): Promise<T> => (await ask(path)).json();
export const post = async <T>(path: string, body: Json = {}): Promise<T> =>
  (await ask(path, { method: "POST", body: JSON.stringify(body) })).json();
/** What the server goes on writing until `signal` says to stop. */
export const stream = async (path: string, signal: AbortSignal) => (await ask(path, { signal })).body!;
export const bytes = async (path: string): Promise<ArrayBuffer> => (await ask(path)).arrayBuffer();
