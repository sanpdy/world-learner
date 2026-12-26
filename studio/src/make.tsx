/** Making things quickly: experiments with many settings at once, and help from an AI assistant. */

import { useEffect, useState } from "react";
import { get, type Assist, type Evaluation, type Experiment } from "./api";
import { Dialog } from "./commands";

const short = (value: number, percent = false) => (percent ? `${Math.round(100 * value)}%` : value.toFixed(2));

/** All experiments of the server, asked for again while one of them runs. */
export function useExperiments(wanted: boolean, busy: boolean): Experiment[] {
  const [found, setFound] = useState<Experiment[]>([]);
  const running = found.some(({ state }) => state === "running");
  useEffect(() => {
    if (!wanted || busy) return;
    const ask = () =>
      void get<Experiment[]>("/experiments").then(
        (next) => setFound((before) => (JSON.stringify(before) === JSON.stringify(next) ? before : next)),
        () => {}, // the listing of Runs says so already
      );
    ask();
    const timer = setInterval(ask, running ? 1500 : 6000);
    return () => clearInterval(timer);
  }, [wanted, busy, running]);
  return found;
}

export function Experiments(props: { found: Experiment[]; selected: string | null; onOpen: (run: string) => void; onGoOn: (id: string) => void; onStop: (run: string) => void }) {
  const [chosen, setChosen] = useState<string | null>(null);
  const one = props.found.find(({ id }) => id === chosen) ?? props.found[0];
  if (!one) return null;
  const groups = [...new Set(one.rows.flatMap((row) => Object.keys(row.groups)))];
  const best = Math.max(...one.rows.flatMap((row) => Object.values(row.groups).slice(0, 1).map(({ mean }) => mean)));
  const least = Math.min(...one.rows.flatMap((row) => Object.values(row.groups).slice(0, 1).map(({ mean }) => mean)));
  return (
    <section className="tries" aria-label="Experiment">
      <div className="head">
        <b>Experiment</b>
        {props.found.length > 1 ? (
          <select aria-label="experiment" value={one.id} onChange={(e) => setChosen(e.target.value)}>
            {props.found.map(({ id, name, rows, count }) => (
              <option key={id} value={id}>
                {id.slice(4, 6)}-{id.slice(6, 8)} {id.slice(9, 11)}:{id.slice(11, 13)} {name}, {Object.keys(rows[0]?.changes ?? {}).map((s) => s.split(".").at(-1)).join(" and ")}, {count} Runs
              </option>
            ))}
          </select>
        ) : (
          <span>{one.name}</span>
        )}
        <span className="dim">
          {one.state === "finished" ? `${one.count} Runs` : `${one.done} of ${one.count} Runs, ${one.state}`}
          {one.against && `, won against ${one.against}`}
        </span>
        {one.state === "running" && one.running && <button onClick={() => props.onStop(one.running!)}>Stop</button>}
        {one.state === "interrupted" && <button onClick={() => props.onGoOn(one.id)}>Go on</button>}
      </div>
      <table>
        <thead>
          <tr>
            <th>Settings</th>
            {groups.map((group) => (
              <th key={group}>{group}</th>
            ))}
            <th />
            <th>From, to</th>
            <th>Runs</th>
          </tr>
        </thead>
        <tbody>
          {one.rows.map((row, place) => {
            const first = Object.values(row.groups)[0];
            return (
              <tr key={row.name} data-on={row.runs.includes(props.selected ?? "")} onClick={() => row.runs[0] && props.onOpen(row.runs[0])}>
                <td>{place === 0 && first && one.state === "finished" ? <b>{row.name}</b> : row.name}</td>
                {groups.map((group) => (
                  <td key={group}>{row.groups[group] && short(row.groups[group].mean, row.groups[group].by === "score")}</td>
                ))}
                <td className="bar">{first && <i style={{ width: `${best > least ? 8 + (92 * (first.mean - least)) / (best - least) : 100}%` }} />}</td>
                <td>{first && first.low !== first.high && `${short(first.low, first.by === "score")}, ${short(first.high, first.by === "score")}`}</td>
                <td>
                  {row.runs.map((run, seed) => (
                    <button key={run} aria-label={`Open seed ${seed}`} onClick={(e) => (e.stopPropagation(), props.onOpen(run))}>
                      {seed + 1}
                    </button>
                  ))}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {one.advice && <p className="note">{one.advice}</p>}
    </section>
  );
}

/** What happened in the episodes of an evaluation, because a return alone says little. */
export function Life({ evaluation }: { evaluation: Evaluation }) {
  const events = Object.entries(evaluation.events ?? {}).flatMap(([group, named]) => Object.entries(named).map(([event, count]) => ({ group, event, count })));
  const course = evaluation.course ?? [];
  const numbers = Object.keys(course[0] ?? {}).filter((name) => name !== "tick" && name !== "going_on");
  if (!events.length && (!numbers.length || course.length < 2)) return null;
  const many = new Set(events.map(({ group }) => group)).size > 1;
  return (
    <section className="tries" aria-label="What happens in an episode">
      <div className="head">
        <b>In an episode</b>
        <span className="dim">{events.map(({ group, event, count }) => `${many ? `${group} ` : ""}${event} ${count.toFixed(1)}`).join(" · ")}</span>
      </div>
      {numbers.length > 0 && course.length > 1 && (
        <table>
          <thead>
            <tr>
              <th>At tick</th>
              {course.map((moment) => (
                <th key={moment.tick}>{moment.tick}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>still going on</td>
              {course.map((moment) => (
                <td key={moment.tick}>{short(moment.going_on ?? 0, true)}</td>
              ))}
            </tr>
            {numbers.map((name) => (
              <tr key={name}>
                <td>{name.replaceAll("_", " ")}</td>
                {course.map((moment) => (
                  <td key={moment.tick}>{(moment[name] ?? 0).toFixed(1)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </section>
  );
}

const IDEAS = [
  "Make a world where three foxes hunt ten rabbits in tall grass. Rabbits hear foxes from far away, but see badly.",
  "Take my world and make it harder: the rocks should fall faster the longer the runner lives.",
  "Find out which learning rate and discount work best in this world, with three seeds each.",
];

/** How an assistant that the person already has gets to these worlds. */
export function Assistant({ onClose }: { onClose: () => void }) {
  const [assist, setAssist] = useState<Assist | null>(null);
  const [copied, setCopied] = useState("");
  useEffect(() => void get<Assist>("/assist").then(setAssist, () => {}), []);
  const ways = assist
    ? {
        "Claude Code": `claude mcp add worldlearner -- ${assist.line}`,
        Codex: `codex mcp add worldlearner -- ${assist.line}`,
        "Other assistants": JSON.stringify({ mcpServers: { worldlearner: { command: assist.command, args: assist.args } } }, null, 2),
      }
    : {};
  const copy = (name: string, text: string) => void navigator.clipboard.writeText(text).then(() => setCopied(name));
  return (
    <Dialog label="Let an AI make it" onClose={onClose}>
      <h2>Let an AI make it</h2>
      <p className="note">Connect an assistant that you already use. It can then make worlds, check and test them, train agents and run experiments, and you watch it here.</p>
      {Object.entries(ways).map(([name, text]) => (
        <div className="way" key={name}>
          <div className="head">
            <b>{name}</b>
            <button aria-label={`Copy for ${name}`} onClick={() => copy(name, text)}>
              {copied === name ? "Copied" : "Copy"}
            </button>
          </div>
          <code>{text}</code>
        </div>
      ))}
      <p className="note">Paste the line into a terminal once. For other assistants, add the text to their list of MCP servers. Then ask for something like:</p>
      <ul className="ideas">
        {IDEAS.map((idea) => (
          <li key={idea}>
            <button title="Copy" onClick={() => copy(idea, idea)}>
              {idea}
            </button>
          </li>
        ))}
      </ul>
      <p className="note">The assistant can change your worlds, and running a world runs its code. Whatever it overwrites is kept in the folder .before, beside your Runs.</p>
    </Dialog>
  );
}
