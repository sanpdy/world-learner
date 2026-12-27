/** A world that goes on live: starting it, changing it with powers, and looking closely at who lives in it. */

import { useCallback, useEffect, useRef, useState } from "react";
import { get, post, stream, type Config, type SavedWorld } from "./api";
import { linksOf, tint } from "./links";
import { readLive, type Frame, type Power, type Replay, type Scene, type SceneEvent } from "./replay";

export const PACES = [0.5, 1, 2, 5, 10, 25];

export interface Session {
  id: string;
  replay: Replay | null;
  player: string;
  powers: Power[];
  world: string;
  lasting: boolean;
}

export interface Start {
  world: string;
  /** A saved world that goes on. It knows all the rest itself. */
  saved?: string;
  run?: string;
  step?: number;
  seed: number;
  settings: Config;
}

/** How often to take a picture for a world that somebody leaves, in milliseconds. */
const PICTURES = 20_000;

/** The world that goes on, if there is one. It ends with `end`, or when the page is closed, and is saved then. */
export function useSession(look: { onFrames: () => void; onTrouble: (text: string) => void; picture: () => Promise<string>; onSaved: () => void }) {
  const [session, setSession] = useState<Session | null>(null);
  const going = useRef<{ stop: AbortController; id: string; over: boolean } | null>(null);
  const closing = useRef<Promise<void>>(Promise.resolve());
  const latest = useRef(look);
  latest.current = look;
  const end = useCallback(() => {
    const mine = going.current;
    if (!mine) return;
    going.current = null;
    mine.over = true;
    const picture = mine.id ? latest.current.picture() : null; // while it can still be seen
    setSession(null);
    closing.current = (async () => {
      try {
        if (picture) {
          await post(`/play/${mine.id}`, { do: "picture", data: await picture });
          await post(`/play/${mine.id}/end`);
        }
      } catch {
        // It had stopped already.
      }
      mine.stop.abort();
      latest.current.onSaved();
    })();
  }, []);
  useEffect(() => () => going.current?.stop.abort(), []);
  const begin = useCallback(
    async (start: Start) => {
      end();
      await closing.current;
      const mine = (going.current = { stop: new AbortController(), id: "", over: false });
      const { id } = await post<{ id: string }>("/play", { ...start });
      if (mine.over) return;
      mine.id = id;
      const blank = { id, player: "", powers: [], world: start.world, lasting: false };
      setSession({ ...blank, replay: null });
      const body = await stream(`/play/${id}`, mine.stop.signal);
      readLive(
        body,
        (replay, about) => {
          if (!mine.over) setSession({ ...blank, replay, player: called(about.player), powers: about.powers ?? [], lasting: !!about.lasting });
        },
        () => mine.over || latest.current.onFrames(),
      )
        .catch((error: Error) => mine.over || latest.current.onTrouble(error.message))
        .finally(() => mine.over || end());
    },
    [end],
  );
  const id = session?.id;
  const tell = useCallback((command: Config) => void (id && post(`/play/${id}`, command).catch((error: Error) => going.current?.id === id && latest.current.onTrouble(error.message))), [id]);
  const lasting = !!session?.lasting;
  useEffect(() => {
    if (!lasting) return;
    const take = async () => !document.hidden && tell({ do: "picture", data: await latest.current.picture() });
    const [first, again] = [setTimeout(take, 4000), setInterval(take, PICTURES)];
    return () => (clearTimeout(first), clearInterval(again));
  }, [lasting, tell]);
  const save = useCallback(async () => {
    if (!session) return;
    await post(`/play/${session.id}`, { do: "picture", data: await latest.current.picture() });
    await post(`/play/${session.id}/save`, { world: session.world });
    latest.current.onSaved();
  }, [session]);
  return { session, begin, end, tell, save };
}

const called = (player: { name: string; run: string | null; step: number } | undefined) =>
  !player?.name ? "acts at random" : player.run ? `${player.name}, step ${player.step.toLocaleString("en")}` : `the ${player.name}, who follows fixed rules`;

/** The worlds that were saved, and a way to ask for them again. */
export function useSaved(): [SavedWorld[], () => void] {
  const [saved, setSaved] = useState<SavedWorld[]>([]);
  const ask = useCallback(() => void get<SavedWorld[]>("/saved").then(setSaved, () => {}), []);
  useEffect(ask, [ask]);
  return [saved, ask];
}

const ages = [[86400, "day"], [3600, "hour"], [60, "minute"]] as const;

function ago(created: string): string {
  const seconds = (Date.now() - Date.parse(created)) / 1000;
  const found = ages.find(([size]) => seconds >= size);
  if (!found) return "just now";
  const count = Math.floor(seconds / found[0]);
  return `${count} ${found[1]}${count === 1 ? "" : "s"} ago`;
}

const lasted = (seconds: number) => {
  const [hours, minutes, rest] = [Math.floor(seconds / 3600), Math.floor(seconds / 60) % 60, Math.floor(seconds % 60)];
  return `${hours ? `${hours}:${String(minutes).padStart(2, "0")}` : minutes}:${String(rest).padStart(2, "0")}`;
};

const counted = (name: string, count: number) => `${count} ${count === 1 ? name : name === "person" ? "people" : `${name}s`}`;

/** Worlds to come back to. A click goes on with one. */
export function Saved({ saved, busy, onGoOn, onRemove }: { saved: SavedWorld[]; busy: boolean; onGoOn: (one: SavedWorld) => void; onRemove: (one: SavedWorld) => void }) {
  const [sure, setSure] = useState<string | null>(null);
  if (!saved.length) return null;
  return (
    <section className="saved" aria-label="Saved worlds">
      <h2>Saved worlds</h2>
      {saved.map((one) => (
        <div className="keep" key={one.id} onMouseLeave={() => setSure(null)}>
          <button className="go" disabled={busy} title={`Go on with it. Agents: ${called(one.player)}`} onClick={() => onGoOn(one)}>
            {one.picture ? <img src={one.picture} alt="" /> : <i />}
            <span>
              <b>{Object.entries(one.there).map(([name, count]) => counted(name, count)).join(", ")}</b>
              <small>after {lasted(one.seconds)}</small>
              <small>
                {one.left ? "when you left" : "saved"}, {ago(one.created)}
              </small>
            </span>
          </button>
          <button className="drop" disabled={busy} aria-label={sure === one.id ? "Really delete" : "Delete"} title="Delete this saved world" onClick={() => (sure === one.id ? onRemove(one) : setSure(one.id))}>
            {sure === one.id ? "Delete?" : "✕"}
          </button>
        </div>
      ))}
    </section>
  );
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

/** The color of a side. */
export const sideColor = (scene: Scene, side: number): string | undefined => scene.layers?.find(({ look }) => look === "areas")?.tiles[side]?.[1];

/** The color of the side that a body belongs to. */
function shade(scene: Scene, { kind, values }: Row): string | undefined {
  const { side, values: named } = scene.kinds[kind]!;
  return side ? sideColor(scene, values[named.findIndex(([name]) => name === side)]!) : undefined;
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

export const clock = (replay: Replay, tick: number) => {
  const seconds = Math.floor(tick * replay.scene.seconds_per_tick);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
};

/** Whether there is a family tree of bodies of this kind. */
export const hasFamily = (scene: Scene, kind: number | undefined) => kind !== undefined && !!scene.kinds[kind]?.past?.[0].length;

/** Somebody who was gone before anybody looked: only what is remembered. */
function Gone({ replay, entity, onSelect, onFamily, onClose }: { replay: Replay; entity: number; onSelect: (entity: number) => void; onFamily: () => void; onClose: () => void }) {
  const { scene, past } = replay;
  const one = past.bodies.get(entity);
  if (!one) return null;
  const story = replay.events.filter(({ text, who, other }) => text && (who === entity || other === entity)).slice(-60).reverse();
  const ties: [string, number[]][] = [
    ["child of", one.parents],
    ["married to", one.partners.map(([, who]) => who)],
    ["children", past.children.get(entity) ?? []],
    [scene.kinds[one.kind]!.past![2], one.leaders.map(([, who]) => who)],
  ];
  return (
    <section className="about" aria-label="Selected">
      <h2>
        <span>
          <i className="swatch" style={{ background: sideColor(scene, one.side) }} /> {one.name} †
        </span>
        {hasFamily(scene, one.kind) && <button onClick={onFamily}>Family tree</button>}
        <button onClick={onClose} aria-label="Close">
          ✕
        </button>
      </h2>
      <div className="kv">
        <span>was there</span>
        <span>
          {clock(replay, one.born)} to {clock(replay, one.gone)}
        </span>
      </div>
      {ties
        .map(([name, all]) => [name, [...new Set(all)].flatMap((who) => past.bodies.get(who) ?? [])] as const)
        .filter(([, all]) => all.length)
        .map(([name, all]) => (
          <div className="kv many" key={name}>
            <span>{name}</span>
            <span>
              {all.map((other) => (
                <button className="tie" key={other.entity} onClick={() => onSelect(other.entity)}>
                  <i style={{ background: tint(name) }} /> {other.name}
                </button>
              ))}
            </span>
          </div>
        ))}
      {story.length > 0 && (
        <div className="story">
          <h3>Story</h3>
          <div>
            {story.map((event, i) => (
              <Line key={`${event.tick}-${story.length - i}`} {...{ replay, event, onSelect }} besides={entity} />
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

/** Everything about one body: words, numbers, shares as bars, who matters to it, and its story. */
export function About(props: { replay: Replay; frame: Frame | null; entity: number; stay: boolean; onStay: (stay: boolean) => void; onSelect: (entity: number) => void; onFamily: () => void; onClose: () => void }) {
  const { replay, frame, entity, stay, onStay, onSelect, onFamily, onClose } = props;
  const now = frame && rowOf(replay, frame, entity);
  const kept = useRef<(Row & { scene: Replay["scene"] }) | null>(null);
  if (now) kept.current = { ...now, scene: replay.scene };
  else if (kept.current?.entity !== entity) kept.current = null;
  const row = kept.current;
  if (!row) return <Gone {...{ replay, entity, onSelect, onFamily, onClose }} />;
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
        {hasFamily(scene, row.kind) && replay.past.bodies.has(entity) && (
          <button onClick={onFamily} title="Parents, children, and everybody after them (G)">
            Family tree
          </button>
        )}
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
              <Line key={`${event.tick}-${story.length - i}`} {...{ replay, event }} {...(frame ? { onSelect } : {})} besides={entity} />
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

/** One sentence about what happened. If somebody in it is there or remembered, a click finds them. */
export function Line({ replay, event, besides, onSelect }: { replay: Replay; event: SceneEvent; besides?: number; onSelect?: (entity: number) => void }) {
  const there = (one: number) => !!replay.frames.at(-1)?.entity.includes(one);
  const some = [event.who, event.other].filter((one) => one >= 0 && one !== besides);
  const whom = onSelect && (some.find(there) ?? some.find((one) => replay.past.bodies.has(one)));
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
  return told.map((event, i) => <Line key={`${event.tick}-${told.length - i}`} {...{ replay, event }} {...(frame ? { onSelect } : {})} />);
}
