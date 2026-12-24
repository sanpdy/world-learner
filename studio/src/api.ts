/** Talking to the Studio server. The token comes after the # of the address and stays in this tab. */

export type Status = "running" | "finished" | "stopped" | "failed" | "interrupted" | "damaged";
export type Json = null | boolean | number | string | Json[] | { [name: string]: Json };
export type Config = { [name: string]: Json };

export interface Entry {
  id: string;
  name: string;
  created: string;
  status: Status;
  step: number;
  parent: string | null;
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
}

export interface Detail {
  id: string;
  name: string;
  created: string;
  seed: number;
  status: Status;
  parent: { run: string; step: number } | null;
  config: Config;
  world: { name: string; max_ticks: number | null; groups: Record<string, Group> } | null;
  provenance: Config;
  events: { kind: string; time: string; step: number; error?: string }[];
  checkpoints: number[];
  evaluations: Evaluation[];
  replays: ReplayFile[];
}

export interface Metrics {
  steps: number[];
  series: Record<string, (number | null)[]>;
}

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
export const bytes = async (path: string): Promise<ArrayBuffer> => (await ask(path)).arrayBuffer();
