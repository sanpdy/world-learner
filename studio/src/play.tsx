/** A world that goes on live: starting it, changing it with powers, and looking closely at who lives in it. */

import { useCallback, useEffect, useRef, useState } from "react";
import { post, stream, type Config } from "./api";
import { linksOf, tint } from "./links";
import { readLive, type Frame, type Power, type Replay, type Scene, type SceneEvent } from "./replay";

export const PACES = [0.5, 1, 2, 5, 10, 25];

export interface Session {
  id: string;
  replay: Replay | null;
  player: string;
  powers: Power[];
}

export interface Start {
  world: string;
  run?: string;
  step?: number;
  seed: number;
  settings: Config;
}

/** The world that goes on, if there is one. It ends with `end`, or when the page is closed. */
export function useSession(onFrames: () => void, onTrouble: (text: string) => void) {
  const [session, setSession] = useState<Session | null>(null);
  const ending = useRef<AbortController | null>(null);
  const latest = useRef({ onFrames, onTrouble });
  latest.current = { onFrames, onTrouble };
  const end = useCallback(() => {
    ending.current?.abort();
    ending.current = null;
    setSession(null);
  }, []);
  useEffect(() => end, [end]);
  const begin = useCallback(
    async (start: Start) => {
      end();
      const mine = (ending.current = new AbortController());
      const { id } = await post<{ id: string }>("/play", { ...start });
      if (mine.signal.aborted) return;
      setSession({ id, replay: null, player: "", powers: [] });
      const body = await stream(`/play/${id}`, mine.signal);
      readLive(
        body,
        (replay, about) => {
          const player = about.player;
          const who = !player?.name ? "acts at random" : player.run ? `${player.name}, step ${player.step.toLocaleString("en")}` : `the ${player.name}, who follows fixed rules`;
          if (!mine.signal.aborted) setSession({ id, replay, player: who, powers: about.powers ?? [] });
        },
        () => latest.current.onFrames(),
      )
        .catch((error: Error) => mine.signal.aborted || latest.current.onTrouble(error.message))
        .finally(() => mine.signal.aborted || end());
    },
    [end],
  );
  const id = session?.id;
  const tell = useCallback((command: Config) => void (id && post(`/play/${id}`, command).catch((error: Error) => latest.current.onTrouble(error.message))), [id]);
  return { session, begin, end, tell };
}

/** Draws rows of letters at the size of a button. */
export function Pixels({ picture, colors, size = 22 }: { picture: string[]; colors: Record<string, string>; size?: number }) {
  const place = useRef<HTMLCanvasElement>(null);
  const [width, height] = [Math.max(1, ...picture.map((row) => row.length)), Math.max(1, picture.length)];
  useEffect(() => {
    const g = place.current!.getContext("2d")!;
    g.clearRect(0, 0, width, height);
    picture.forEach((row, y) =>
      [...row].forEach((letter, x) => {
        const shade = letter === "1" ? "#c2455c" : letter === "2" ? "#8c2f42" : colors[letter];
        if (letter === "." || !shade) return;
        g.fillStyle = shade;
        g.fillRect(x, y, 1, 1);
      }),
    );
  }, [picture, colors, width, height]);
  // Whole multiples keep the pixels square and sharp.
  const scale = Math.max(1, Math.floor(size / Math.max(width, height)));
  return <canvas ref={place} width={width} height={height} style={{ width: width * scale, height: height * scale, imageRendering: "pixelated" }} aria-hidden />;
}

export function Tools(props: {
  session: Session;
  frame: Frame | null;
  held: string | null;
  size: number;
  onHold: (power: Power | null) => void;
  onSize: (size: number) => void;
  onUse: (power: Power) => void;
}) {
  const { session, held, frame } = props;
  const colors = session.replay?.scene.colors ?? {};
  const groups = [...new Set(session.powers.map(({ group }) => group))];
  const active = session.powers.find(({ name }) => name === held);
  /** A switch is on if the world counts it as such. */
  const on = (name: string) => {
    const at = session.replay?.scene.numbers.findIndex(([number]) => number === name) ?? -1;
    return at >= 0 && !!frame?.numbers[at];
  };
  if (!session.powers.length) return <p className="note">This world offers no powers. In its code, `powers` adds them.</p>;
  return (
    <div className="tools">
      <div className="brush">
        {active ? (
          <>
            <b>{active.name}</b>
            <span>{active.about}</span>
            <label>
              size
              <input type="range" min={0.5} max={15} step={0.5} value={props.size} onChange={(e) => props.onSize(Number(e.target.value))} aria-label="Size of the brush" />
              <output>{props.size}</output>
            </label>
            <button onClick={() => props.onHold(null)}>
              Put away <kbd>Esc</kbd>
            </button>
          </>
        ) : (
          <span>Pick a power and use it on the map. Without one, a click shows who is there.</span>
        )}
      </div>
      <div className="groups">
        {groups.map((group) => (
          <fieldset key={group}>
            <legend>{group || "Powers"}</legend>
            {session.powers
              .filter((power) => power.group === group)
              .map((power) => {
                const switched = power.brush < 0;
                return (
                  <button
                    key={power.name}
                    className="tool"
                    title={`${power.name}: ${power.about}`}
                    aria-label={power.name}
                    aria-pressed={switched ? on(power.name) : held === power.name}
                    onClick={() => (switched ? props.onUse(power) : props.onHold(held === power.name ? null : power))}
                  >
                    {power.picture.length ? <Pixels picture={power.picture} colors={colors} size={24} /> : null}
                    <span>{power.name}</span>
                  </button>
                );
              })}
          </fieldset>
        ))}
      </div>
    </div>
  );
}

type Row = { entity: number; kind: number; values: number[] };

function rowsOf(replay: Replay, frame: Frame): Row[] {
  return Array.from(frame.entity, (entity, i) => {
    const kind = frame.kind[i]!;
    const count = replay.scene.kinds[kind]!.values.length;
    return { entity, kind, values: Array.from(frame.values.subarray(i * replay.width, i * replay.width + count)) };
  });
}

/** The color of the side that a body belongs to. */
function shade(scene: Scene, { kind, values }: Row): string | undefined {
  const { side, values: named } = scene.kinds[kind]!;
  const tiles = scene.layers?.find(({ look }) => look === "areas")?.tiles;
  return side && tiles ? tiles[values[named.findIndex(([name]) => name === side)]!]?.[1] : undefined;
}

const HIDDEN = (scene: Scene, kind: number) => [scene.kinds[kind]!.side, scene.kinds[kind]!.look];

/** What somebody is called, with the name of the family if there is one. */
function title(scene: Scene, row: Row): string {
  const named = scene.kinds[row.kind]!.values;
  const word = (called: string) => {
    const at = named.findIndex(([name, , , options]) => name === called && options?.length);
    return at < 0 ? "" : (named[at]![3]![row.values[at]!] ?? "");
  };
  return [word("name"), word("name") && word("family")].filter(Boolean).join(" ") || scene.kinds[row.kind]!.name;
}

function rowOf(replay: Replay, frame: Frame, entity: number): Row | null {
  const at = frame.entity.indexOf(entity);
  if (at < 0) return null;
  const kind = frame.kind[at]!;
  return { entity, kind, values: Array.from(frame.values.subarray(at * replay.width, at * replay.width + replay.scene.kinds[kind]!.values.length)) };
}

const clock = (replay: Replay, tick: number) => {
  const seconds = Math.floor(tick * replay.scene.seconds_per_tick);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
};

/** Everything about one body: words, numbers, shares as bars, who matters to it, and its story. */
export function About(props: { replay: Replay; frame: Frame | null; entity: number; stay: boolean; onStay: (stay: boolean) => void; onSelect: (entity: number) => void; onClose: () => void }) {
  const { replay, frame, entity, stay, onStay, onSelect, onClose } = props;
  const now = frame && rowOf(replay, frame, entity);
  const kept = useRef<(Row & { scene: Replay["scene"] }) | null>(null);
  if (now) kept.current = { ...now, scene: replay.scene };
  else if (kept.current?.entity !== entity) kept.current = null;
  const row = kept.current;
  if (!row) return null;
  const { scene } = row;
  const hidden = HIDDEN(scene, row.kind);
  const all = scene.kinds[row.kind]!.values.map((value, i) => ({ value, now: row.values[i]! })).filter(({ value: [name, , , , of] }) => !hidden.includes(name) && name !== "name" && name !== "family" && !of);
  const near = linksOf(scene.kinds[row.kind]!).flatMap(({ name, at }) => {
    const other = frame && row.values[at]! >= 0 ? rowOf(replay, frame, row.values[at]!) : null;
    return other ? [{ name, other }] : [];
  });
  const story = replay.events.filter(({ tick, text, who, other }) => text && (who === entity || other === entity) && (!frame || tick <= frame.tick)).slice(-60).reverse();
  const share = ({ value: [, low, high, options] }: (typeof all)[number]) => low === 0 && high === 1 && !options?.length;
  return (
    <section className="about" aria-label="Selected">
      <h2>
        <span>
          <i className="swatch" style={{ background: shade(scene, row) }} /> {title(scene, row)}
          {!now && " †"}
        </span>
        {now && scene.layers?.length ? (
          <button onClick={() => onStay(!stay)} aria-pressed={stay} title="Keep them in the middle of the view">
            Follow
          </button>
        ) : null}
        <button onClick={onClose} aria-label="Close">
          ✕
        </button>
      </h2>
      {!now && <p className="note">No longer here. This is how it was.</p>}
      {near.map(({ name, other }) => (
        <div className="kv" key={name}>
          <span>{name}</span>
          <button className="tie" onClick={() => onSelect(other.entity)}>
            <i style={{ background: tint(name) }} /> {title(scene, other)}
          </button>
        </div>
      ))}
      {all
        .filter((one) => !share(one))
        .map(({ value: [name, , , options], now }) => (
          <div className="kv" key={name}>
            <span>{name}</span>
            <span>{options?.length ? (options[now] ?? now) : +now.toFixed(1)}</span>
          </div>
        ))}
      {story.length > 0 && (
        <div className="story">
          <h3>Story</h3>
          <div>
            {story.map((event, i) => (
              <Line key={`${event.tick}-${story.length - i}`} {...{ replay, event }} {...(frame ? { frame, onSelect } : {})} besides={entity} />
            ))}
          </div>
        </div>
      )}
      {all.filter(share).map(({ value: [name], now }) => (
        <div className="meter" key={name}>
          <span>{name}</span>
          <i style={{ "--v": now } as React.CSSProperties} />
          <output>{Math.round(now * 100)}</output>
        </div>
      ))}
    </section>
  );
}

/** Those with a side of their own, such as kingdoms, next to each other. */
export function Sides({ replay, frame, selected, onSelect }: { replay: Replay; frame: Frame | null; selected: number | null; onSelect: (entity: number) => void }) {
  if (!frame) return null;
  const { scene } = replay;
  const count = scene.kinds.map((_, k) => frame.kind.reduce((sum, kind) => sum + (kind === k ? 1 : 0), 0));
  const kind = scene.kinds.findIndex(({ side, values }, k) => side && values.length > 4 && count[k]! > 0 && count[k]! <= 24);
  if (kind < 0) return null;
  const shown = scene.kinds[kind]!.values.map(([name, low, high, options], at) => ({ name, at, low, high, options })).filter(({ name }) => !HIDDEN(scene, kind).includes(name) && name !== "name");
  const columns = [...shown.filter(({ high, options }) => high > 1 && !options?.length).slice(0, 5), ...shown.filter(({ high, options }) => high > 1 && options?.length).slice(1, 4)];
  const rows = rowsOf(replay, frame)
    .filter((row) => row.kind === kind)
    .sort((a, b) => b.values[columns[0]!.at]! - a.values[columns[0]!.at]!);
  return (
    <table className="sides">
      <thead>
        <tr>
          <th />
          {columns.map(({ name }) => (
            <th key={name}>{name}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map((row) => (
          <tr key={row.entity} aria-selected={row.entity === selected} onClick={() => onSelect(row.entity)}>
            <th scope="row">
              <i className="swatch" style={{ background: shade(scene, row) }} /> {title(scene, row)}
            </th>
            {columns.map(({ name, at, options }) => (
              <td key={name}>{options?.length ? options[row.values[at]!] : Math.round(row.values[at]!)}</td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** One sentence about what happened. If somebody in it is still there, a click finds them. */
function Line({ replay, event, frame, besides, onSelect }: { replay: Replay; event: SceneEvent; frame?: Frame; besides?: number; onSelect?: (entity: number) => void }) {
  const whom = onSelect && [event.who, event.other].find((one) => one >= 0 && one !== besides && frame?.entity.includes(one));
  return (
    <div className="told" data-what={event.name}>
      <small>{clock(replay, event.tick)}</small>
      {whom !== undefined ? <button onClick={() => onSelect!(whom)}>{event.text}</button> : <span>{event.text}</span>}
    </div>
  );
}

/** What happened, in words, the newest first. */
export function Chronicle({ replay, frame, onSelect }: { replay: Replay; frame: Frame | null; onSelect: (entity: number) => void }) {
  const told = replay.events.filter(({ text, small }) => text && !small).slice(-120).reverse();
  if (!told.length) return <p className="note">Nothing worth telling so far.</p>;
  return told.map((event, i) => <Line key={`${event.tick}-${told.length - i}`} {...{ replay, event }} {...(frame ? { frame, onSelect } : {})} />);
}
