/** Settings of a Run as rows that can be edited. The names are those of the configuration file. */

import type { Config, Json, Limits } from "./api";

export type Flat = Record<string, Json>;

/** `{ppo: {rate: 1}}` becomes `{"ppo.rate": 1}`. Lists stay whole. */
export function flatten(config: Config, prefix = ""): Flat {
  const flat: Flat = {};
  for (const [name, value] of Object.entries(config)) {
    if (value !== null && typeof value === "object" && !Array.isArray(value))
      Object.assign(flat, flatten(value, `${prefix}${name}.`));
    else flat[prefix + name] = value;
  }
  return flat;
}

function parse(text: string, before: Json): Json {
  if (typeof before === "string") return text;
  if (before === null && !text) return null;
  try {
    return JSON.parse(text) as Json;
  } catch {
    return text; // the server says what is wrong with it
  }
}

const show = (value: Json) => value === null ? "" : (typeof value === "string" ? value : JSON.stringify(value));

/** Settings with only a few possible values. */
const CHOICES: Record<string, string[]> = { "ppo.activation": ["tanh", "elu"] };

interface Props {
  original: Flat;
  changes: Flat;
  onChange: (changes: Flat) => void;
  /** What the settings of the world can be. */
  limits?: Limits;
}

/** What is wrong with a value, or "". The server would refuse it too, but later. */
export function wrong(name: string, value: Json, limits: Limits = {}): string {
  const limit = limits[name.replace("environment.settings.", "")];
  if (!name.startsWith("environment.settings.") || limit?.low === undefined) return "";
  const good = typeof value === "number" && value >= limit.low && value <= limit.high!;
  return good ? "" : `${limit.low} to ${limit.high}`;
}

export function Settings({ original, changes, onChange, limits = {} }: Props) {
  const groups = new Map<string, string[]>();
  for (const name of Object.keys(original)) {
    const group = name.includes(".") ? name.slice(0, name.indexOf(".")) : "run";
    groups.set(group, [...(groups.get(group) ?? []), name]);
  }
  const titles: Record<string, string> = {
    run: "Length and saving",
    environment: "World",
    ppo: "Learning (PPO)",
    opponents: "Opponents while learning",
    reward_weights: "Reward weights",
  };
  const first = ["reward_weights", "environment", "run", "opponents", "ppo"];
  const ordered = [...groups].sort(([a], [b]) => first.indexOf(a) - first.indexOf(b));
  return ordered.map(([group, names]) => (
    <section key={group}>
      <h2>{titles[group] ?? group}</h2>
      {names.map((name) => {
        const changed = name in changes;
        const set = (text: string) => {
          const value = parse(text, original[name]!);
          const { [name]: _, ...others } = changes;
          onChange(JSON.stringify(value) === JSON.stringify(original[name]) ? others : { ...others, [name]: value });
        };
        const value = changed ? changes[name]! : original[name]!;
        const limit = name.startsWith("environment.settings.") ? limits[name.replace("environment.settings.", "")] : undefined;
        const choices = limit?.options ?? CHOICES[name];
        const trouble = wrong(name, value, limits);
        const title = name.replace(/^\w+\.(settings\.)?/, "").replaceAll("_", " ");
        return (
          <label key={name} className={changed ? "setting changed" : "setting"} title={limit?.low === undefined ? name : `${name}, from ${limit.low} to ${limit.high}`}>
            <span>
              {title}
              {trouble && <em role="alert"> {trouble}</em>}
            </span>
            {typeof original[name] === "boolean" ? (
              <input type="checkbox" checked={value === true} onChange={(e) => set(String(e.target.checked))} />
            ) : choices ? (
              <select value={show(value)} onChange={(e) => set(e.target.value)}>
                {choices.map((choice) => <option key={show(choice)}>{show(choice)}</option>)}
              </select>
            ) : (
              <input aria-label={title} value={show(value)} placeholder="automatic" spellCheck={false} aria-invalid={!!trouble} onChange={(e) => set(e.target.value)} />
            )}
          </label>
        );
      })}
    </section>
  ));
}
