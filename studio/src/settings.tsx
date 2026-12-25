/** Settings of a Run as rows that can be edited. The names are those of the configuration file. */

import type { Config, Json } from "./api";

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
}

export function Settings({ original, changes, onChange }: Props) {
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
        return (
          <label key={name} className={changed ? "setting changed" : "setting"} title={name}>
            <span>{name.replace(/^\w+\.(settings\.)?/, "").replaceAll("_", " ")}</span>
            {typeof original[name] === "boolean" ? (
              <input type="checkbox" checked={value === true} onChange={(e) => set(String(e.target.checked))} />
            ) : CHOICES[name] ? (
              <select value={show(value)} onChange={(e) => set(e.target.value)}>
                {CHOICES[name].map((choice) => <option key={choice}>{choice}</option>)}
              </select>
            ) : (
              <input value={show(value)} placeholder="automatic" spellCheck={false} onChange={(e) => set(e.target.value)} />
            )}
          </label>
        );
      })}
    </section>
  ));
}
