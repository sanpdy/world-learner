/** What was, drawn over the world: the family of somebody, and how the kingdoms rose and fell. */

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { clock, hasFamily, Line, sideColor } from "./play";
import type { Frame, Past, Remembered, Replay, Scene } from "./replay";

export type View = "family" | "ages";

/** Whether this world has kinds that are drawn over time. */
export const hasAges = (scene: Scene) => scene.kinds.some(({ past }) => past?.[3]);

export function History(props: { replay: Replay; frame: Frame | null; body: number | null; over: View; onOver: (over: View | null) => void; onSelect: (entity: number) => void }) {
  const { replay, frame, body, over, onOver, onSelect } = props;
  const one = body === null ? undefined : replay.past.bodies.get(body);
  const family = hasFamily(replay.scene, one?.kind);
  // A recording knows how it ends, but shows only what has happened by now.
  const until = replay.live ? Infinity : (frame?.tick ?? Infinity);
  return (
    <section className="history" aria-label={over === "family" ? "Family tree" : "Over time"}>
      <h2>
        <span role="tablist">
          <button role="tab" aria-selected={over === "family"} disabled={!family} onClick={() => onOver("family")}>
            Family tree
          </button>
          {hasAges(replay.scene) && (
            <button role="tab" aria-selected={over === "ages"} onClick={() => onOver("ages")}>
              Over time
            </button>
          )}
        </span>
        <button onClick={() => onOver(null)} aria-label="Back to the world">
          Back to the world <kbd>Esc</kbd>
        </button>
      </h2>
      {over === "ages" ? <Ages {...{ replay, body, onSelect }} now={until} /> : one && family ? <Tree {...{ replay, until, onSelect }} focus={one} /> : <p className="note">Click on somebody to see their family.</p>}
    </section>
  );
}

/** For worlds whose kinds have no colors of their own. */
const SERIES = ["#c4912f", "#d8425e", "#4a90c2", "#5aa469", "#9a6bc0", "#c97b3f"];
const [WIDE, HIGH, BESIDE, APART, BELOW] = [128, 42, 12, 26, 46];
/** So wide that one can still find one's way. Whoever has a larger family sees fewer generations. */
const WIDEST = 2600;

interface Card {
  key: string;
  one: Remembered;
  x: number;
  y: number;
  /** How many descendants are not shown. */
  more: number;
}

interface Drawn {
  cards: Card[];
  /** From parents to children, and between partners. */
  lines: string[];
  pairs: string[];
}

/** Where everybody stands: parents above, children below, brothers and sisters beside. */
function arrange(past: Past, focus: Remembered, until: number, up: number, down: number): Drawn {
  const [cards, lines, pairs]: [Card[], string[], string[]] = [[], [], []];
  const times = new Map<number, number>();
  const known = (who: number) => {
    const one = past.bodies.get(who);
    return one && one.born <= until ? one : undefined;
  };
  const everybody = (all: number[]) => [...new Set(all)].flatMap((who) => known(who) ?? []);
  const childrenOf = (one: Remembered) => everybody(past.children.get(one.entity) ?? []).sort((a, b) => a.born - b.born);
  const partnersOf = (one: Remembered) =>
    everybody([...one.partners.filter(([tick]) => tick <= until).map(([, who]) => who), ...childrenOf(one).flatMap(({ parents }) => parents)]).filter(({ entity }) => entity !== one.entity);
  const after = (one: Remembered) => {
    const found = new Set<number>();
    const look = (who: Remembered) => childrenOf(who).forEach((child) => !found.has(child.entity) && (found.add(child.entity), look(child)));
    look(one);
    return found.size;
  };
  const put = (one: Remembered, x: number, y: number, more = 0) => {
    const count = times.get(one.entity) ?? 0;
    times.set(one.entity, count + 1);
    cards.push({ key: `${one.entity}-${count}`, one, x, y, more });
  };
  const line = (x: number, y: number, tx: number, ty: number) => {
    const [middle, round] = [ty - BELOW / 2 + 4, Math.min(6, Math.abs(tx - x) / 2)];
    const way = Math.sign(tx - x);
    lines.push(round < 1 ? `M${x} ${y}V${ty}` : `M${x} ${y}V${middle - round}Q${x} ${middle} ${x + way * round} ${middle}H${tx - way * round}Q${tx} ${middle} ${tx} ${middle + round}V${ty}`);
  };

  /** Somebody with their partners, and all below them. Gives the width, and a way to put them at a place. */
  type Unit = { width: number; put: (left: number, y: number) => number };
  const shown = new Set<number>();
  const below = (one: Remembered, depth: number): Unit => {
    const again = shown.has(one.entity); // cousins may marry, and then their children have two ways here
    shown.add(one.entity);
    const [partners, children] = [again ? [] : partnersOf(one), again ? [] : childrenOf(one)];
    const units = depth > 0 ? children.map((child) => ({ child, unit: below(child, depth - 1) })) : [];
    const own = WIDE + partners.length * (WIDE + BESIDE);
    const under = units.reduce((sum, { unit }) => sum + unit.width, 0) + APART * Math.max(0, units.length - 1);
    const width = Math.max(own, under);
    return {
      width,
      put: (left, y) => {
        const start = left + (width - own) / 2;
        put(one, start, y, depth > 0 ? 0 : after(one));
        partners.forEach((partner, i) => {
          const x = start + (i + 1) * (WIDE + BESIDE);
          put(partner, x, y);
          pairs.push(`M${x - BESIDE} ${y + HIGH / 2}h${BESIDE}`);
        });
        let at = left + (width - under) / 2;
        for (const { child, unit } of units) {
          const x = unit.put(at, y + HIGH + BELOW);
          const other = partners.findIndex(({ entity }) => child.parents.includes(entity));
          // From between its parents, or from the only one.
          if (other < 0) line(start + WIDE / 2, y + HIGH, x, y + HIGH + BELOW);
          else line(start + (other + 1) * (WIDE + BESIDE) - BESIDE / 2, y + HIGH / 2, x, y + HIGH + BELOW);
          at += unit.width + APART;
        }
        return start + WIDE / 2;
      },
    };
  };
  const above = (one: Remembered, depth: number): Unit => {
    const units = depth > 0 ? everybody(one.parents).map((parent) => above(parent, depth - 1)) : [];
    const over = units.reduce((sum, { width }) => sum + width, 0) + BESIDE * Math.max(0, units.length - 1);
    const width = Math.max(WIDE, over);
    return {
      width,
      put: (left, y) => {
        const middle = left + width / 2;
        put(one, middle - WIDE / 2, y);
        ancestors(units, over, middle, y);
        return middle;
      },
    };
  };
  const ancestors = (units: Unit[], over: number, middle: number, y: number) => {
    let at = middle - over / 2;
    const [top, places] = [y - BELOW - HIGH, [] as number[]];
    for (const { width, put } of units) {
      places.push(put(at, top));
      at += width + BESIDE;
    }
    if (places.length === 2) {
      pairs.push(`M${places[0]! + WIDE / 2} ${top + HIGH / 2}H${places[1]! - WIDE / 2}`);
      line((places[0]! + places[1]!) / 2, top + HIGH / 2, middle, y);
    } else if (places.length) line(places[0]!, top + HIGH, middle, y);
    return places;
  };

  const mine = below(focus, down);
  const middle = mine.put(0, 0);
  const parents = everybody(focus.parents);
  const units = parents.map((parent) => above(parent, up - 1));
  const places = ancestors(units, units.reduce((sum, { width }) => sum + width, 0) + BESIDE * Math.max(0, units.length - 1), middle, 0);
  if (parents.length) {
    const others = everybody(parents.flatMap(({ entity }) => past.children.get(entity) ?? [])).filter(({ entity }) => entity !== focus.entity);
    const from = places.length === 2 ? (places[0]! + places[1]!) / 2 : places[0]!;
    const own = WIDE + partnersOf(focus).length * (WIDE + BESIDE);
    const older = others.filter(({ born }) => born <= focus.born).sort((a, b) => b.born - a.born);
    const younger = others.filter(({ born }) => born > focus.born).sort((a, b) => a.born - b.born);
    const beside = (all: Remembered[], x: (i: number) => number) =>
      all.forEach((one, i) => {
        put(one, x(i), 0, after(one));
        line(from, -BELOW, x(i) + WIDE / 2, 0);
      });
    beside(older, (i) => middle - WIDE / 2 - (i + 1) * (WIDE + APART));
    beside(younger, (i) => middle - WIDE / 2 + own + APART + i * (WIDE + APART));
  }
  return { cards, lines, pairs };
}

function Tree({ replay, focus, until, onSelect }: { replay: Replay; focus: Remembered; until: number; onSelect: (entity: number) => void }) {
  const { past, scene } = replay;
  const place = useRef<HTMLDivElement>(null);
  const { version } = past;
  const { cards, lines, pairs, width, height, left, top } = useMemo(() => {
    const spread = ({ cards }: Drawn) => [Math.min(...cards.map(({ x }) => x)), Math.max(...cards.map(({ x }) => x + WIDE))] as const;
    let drawn = arrange(past, focus, until, 3, 3);
    for (let down = 2; down > 0 && spread(drawn)[1] - spread(drawn)[0] > WIDEST; down--) drawn = arrange(past, focus, until, 3, down);
    const [low, high] = spread(drawn);
    const [first, last] = [Math.min(...drawn.cards.map(({ y }) => y)), Math.max(...drawn.cards.map(({ y }) => y + HIGH))];
    return { ...drawn, left: low, top: first, width: high - low, height: last - first };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [past, version, focus, until]);
  const me = cards[0]!;
  const seen = useRef<number | null>(null);
  // Whoever was picked is in the middle, and moves there from where they were.
  useLayoutEffect(() => {
    const box = place.current!;
    const to = { left: me.x - left + WIDE / 2 + EDGE - box.clientWidth / 2, top: me.y - top + HIGH / 2 + EDGE - box.clientHeight / 2 };
    box.scrollTo({ ...to, behavior: seen.current === null ? "instant" : "smooth" });
    seen.current = focus.entity;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [focus.entity]);
  const lived = (one: Remembered) => (one.gone < 0 || one.gone > until ? `since ${clock(replay, one.born)}` : `${clock(replay, one.born)} to ${clock(replay, one.gone)}`);
  const led = (one: Remembered) => [...(past.led.get(one.entity) ?? [])].flatMap((what) => {
    const whole = past.bodies.get(what);
    return whole?.leaders.some(([tick, who]) => who === one.entity && tick <= until) ? [whole.name] : [];
  });
  return (
    <div
      className="tree"
      ref={place}
      onPointerDown={(e) => {
        const box = place.current!;
        if (e.pointerType !== "mouse" || (e.target as Element).closest("button") || e.nativeEvent.offsetX > box.clientWidth) return;
        const [x, y] = [e.clientX + box.scrollLeft, e.clientY + box.scrollTop];
        const move = (to: PointerEvent) => box.scrollTo({ left: x - to.clientX, top: y - to.clientY, behavior: "instant" });
        addEventListener("pointermove", move);
        addEventListener("pointerup", () => removeEventListener("pointermove", move), { once: true });
      }}
    >
      <div style={{ width: width + 2 * EDGE, height: height + 2 * EDGE }}>
        <svg key={focus.entity} viewBox={`${left - EDGE} ${top - EDGE} ${width + 2 * EDGE} ${height + 2 * EDGE}`} width={width + 2 * EDGE} height={height + 2 * EDGE} aria-hidden>
          <path d={lines.join("")} />
          <path className="pair" d={pairs.join("")} />
        </svg>
        {cards.map(({ key, one, x, y, more }) => {
          const crowns = led(one);
          return (
            <button
              key={key}
              className="card"
              aria-pressed={one.entity === focus.entity}
              data-gone={one.gone >= 0 && one.gone <= until}
              title={[one.name, crowns.length ? `ruled ${crowns.join(" and ")}` : "", more ? `${more} descendants` : ""].filter(Boolean).join(", ")}
              style={{ transform: `translate(${x - left + EDGE}px, ${y - top + EDGE}px)`, width: WIDE, height: HIGH, borderLeftColor: sideColor(scene, one.side) }}
              onClick={() => onSelect(one.entity)}
            >
              <b>
                {crowns.length > 0 && <i>♛ </i>}
                {one.name}
              </b>
              <small>
                {lived(one)}
                {more > 0 && <em>+{more}</em>}
              </small>
            </button>
          );
        })}
      </div>
    </div>
  );
}

/** Room around the tree, so that everybody can come to the middle. */
const EDGE = 260;

const [TOP, BOTTOM] = [10, 20];

/** All that were ever there, on top of each other, as large as they were. Below, one row for each. */
function Ages({ replay, body, now, onSelect }: { replay: Replay; body: number | null; now: number; onSelect: (entity: number) => void }) {
  const { past, scene } = replay;
  const canvas = useRef<HTMLCanvasElement>(null);
  const [[width, height], setSize] = useState([0, 0]);
  const [hover, setHover] = useState<[x: number, y: number] | null>(null);
  useEffect(() => {
    const watcher = new ResizeObserver(([entry]) => setSize([entry!.contentRect.width, entry!.contentRect.height]));
    watcher.observe(canvas.current!);
    return () => watcher.disconnect();
  }, []);

  const { version } = past;
  const rows = useMemo(() => {
    const found = [...past.bodies.values()].filter(({ kind }) => scene.kinds[kind]!.past?.[3]).sort((a, b) => a.born - b.born || a.side - b.side);
    const most = new Map<number, number>();
    const last = new Map<number, number>();
    for (const [, sizes] of past.sizes)
      for (const [entity, size] of sizes) {
        most.set(entity, Math.max(most.get(entity) ?? 0, size));
        last.set(entity, size);
      }
    return found.map((one) => ({ one, most: most.get(one.entity) ?? 0, last: last.get(one.entity) ?? 0 }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [past, version, scene]);
  const colors = new Map(rows.map(({ one }, i) => [one.entity, sideColor(scene, one.side) ?? SERIES[i % SERIES.length]!]));

  // More samples than pixels would only cost time.
  const each = Math.max(1, Math.floor((2 * past.sizes.length) / Math.max(1, width)));
  const count = past.sizes.length;
  const samples = useMemo(() => past.sizes.filter((_, i) => i % each === 0 || i === count - 1), [past, count, each]);
  const [first, end] = [samples[0]?.[0] ?? 0, samples.at(-1)?.[0] ?? 1];
  const high = useMemo(() => 1.05 * Math.max(1, ...samples.map(([, sizes]) => sizes.reduce((sum, [, size]) => sum + size, 0))), [samples]);
  const toX = (tick: number) => ((tick - first) / Math.max(1, end - first)) * width;
  const toY = (size: number) => TOP + (1 - size / high) * (height - TOP - BOTTOM);
  /** For each one, how much is below it and how large it is, sample after sample. */
  const bands = useMemo(() => {
    const below = samples.map(() => 0);
    return rows.map(({ one }) => {
      const sizes = samples.map(([, all]) => all.find(([entity]) => entity === one.entity)?.[1] ?? 0);
      const from = [...below];
      sizes.forEach((size, i) => (below[i]! += size));
      return { one, from, sizes };
    });
  }, [rows, samples]);

  const tick = hover ? first + (hover[0] / Math.max(1, width)) * (end - first) : null;
  const near = tick === null ? -1 : samples.reduce((best, [at], i) => (Math.abs(at - tick) < Math.abs(samples[best]![0] - tick) ? i : best), 0);
  const under = near < 0 ? undefined : bands.find(({ from, sizes }) => sizes[near] && hover![1] <= toY(from[near]!) && hover![1] >= toY(from[near]! + sizes[near]!));

  useEffect(() => {
    const element = canvas.current!;
    const scale = devicePixelRatio;
    element.width = Math.round(width * scale);
    element.height = Math.round(height * scale);
    const g = element.getContext("2d")!;
    g.scale(scale, scale);
    if (!samples.length) return;
    g.lineJoin = "round";
    for (const { one, from, sizes } of bands) {
      const start = Math.max(0, sizes.findIndex((size) => size > 0) - 1);
      const stop = Math.min(sizes.length - 1, sizes.findLastIndex((size) => size > 0) + 1);
      if (stop < start) continue;
      g.beginPath();
      for (let i = start; i <= stop; i++) g.lineTo(toX(samples[i]![0]), toY(from[i]! + sizes[i]!));
      for (let i = stop; i >= start; i--) g.lineTo(toX(samples[i]![0]), toY(from[i]!));
      g.closePath();
      g.globalAlpha = (body !== null && colors.has(body) ? one.entity === body : true) ? (under && under.one !== one ? 0.68 : 0.9) : 0.35;
      g.fillStyle = colors.get(one.entity)!;
      g.fill();
      g.globalAlpha = 1;
      g.strokeStyle = "#151213";
      g.lineWidth = 1;
      g.stroke();
    }
    g.textAlign = "center";
    g.textBaseline = "middle";
    for (const { one, from, sizes } of bands) {
      // The name goes where there is most room for it.
      g.font = "600 12px 'Inter Variable', 'Segoe UI', sans-serif";
      const half = g.measureText(one.name).width / 2 + 4;
      let best: [room: number, x: number, y: number] = [17, 0, 0];
      const reach = Math.ceil((half * samples.length) / Math.max(1, width));
      for (let i = reach; i < samples.length - reach; i++) {
        let [low, up] = [-Infinity, Infinity];
        for (let k = i - reach; k <= i + reach; k++) [low, up] = [Math.max(low, from[k]!), Math.min(up, from[k]! + sizes[k]!)];
        const room = toY(low) - toY(up);
        if (room > best[0]) best = [room, toX(samples[i]![0]), (toY(low) + toY(up)) / 2];
      }
      if (!best[1]) continue;
      g.fillStyle = "#fff";
      g.shadowColor = "#000b";
      g.shadowBlur = 4;
      g.fillText(one.name, Math.max(half, Math.min(width - half, best[1])), best[2]);
      g.shadowBlur = 0;
    }
    g.font = "11px 'Inter Variable', 'Segoe UI', sans-serif";
    g.fillStyle = "#8d8381";
    const seconds = ((end - first) * scene.seconds_per_tick) / Math.max(2, width / 110);
    const step = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200].find((s) => s >= seconds) ?? 14400;
    for (let at = Math.ceil((first * scene.seconds_per_tick) / step) * step; at / scene.seconds_per_tick <= end; at += step) {
      const x = toX(at / scene.seconds_per_tick);
      if (x > 18 && x < width - 18) g.fillText(clock(replay, at / scene.seconds_per_tick), x, height - 8);
    }
    const mark = (at: number, color: string) => {
      g.fillStyle = color;
      g.fillRect(Math.round(toX(at)), TOP, 1, height - TOP - BOTTOM);
    };
    if (now < end) mark(now, "#d9a441");
    if (tick !== null) mark(tick, "#ffffff8c");
    // Only if something changed. Everything else follows from these.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [bands, width, height, hover, body, now]);

  const news = tick === null ? [] : replay.events.filter(({ tick: at, text, small, who }) => text && !small && Math.abs(at - tick) <= Math.max(4, ((end - first) / Math.max(1, width)) * 10) && (who < 0 || colors.has(who)));
  if (!past.sizes.length) return <p className="note">Nothing is remembered yet.</p>;
  return (
    <div className="ages">
      <div className="spread">
        <canvas
          ref={canvas}
          role="img"
          aria-label={`${rows.length} over time: ${rows.map(({ one }) => one.name).join(", ")}`}
          onPointerMove={(e) => setHover([e.nativeEvent.offsetX, e.nativeEvent.offsetY])}
          onPointerLeave={() => setHover(null)}
          onClick={() => under && onSelect(under.one.entity)}
        />
        {tick !== null && near >= 0 && (
          <div className="told-then" style={hover![0] > width / 2 ? { right: width - hover![0] + 12 } : { left: hover![0] + 12 }}>
            <b>{clock(replay, tick)}</b>
            {under && (
              <span>
                <i className="swatch" style={{ background: colors.get(under.one.entity) }} /> {under.one.name}: {Math.round(under.sizes[near]!)} {scene.kinds[under.one.kind]!.past![3]}
              </span>
            )}
            {news.slice(0, 6).map((event, i) => (
              <Line key={i} {...{ replay, event }} />
            ))}
          </div>
        )}
      </div>
      <div className="reigns">
        <table>
          <thead>
            <tr>
              {["", "from", "until", "most", "now", "led by, one after the other"].map((name) => (
                <th key={name}>{name}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(({ one, most, last }) => {
              const gone = one.gone >= 0;
              return (
                <tr key={one.entity} aria-selected={one.entity === body} data-gone={gone} onClick={() => onSelect(one.entity)}>
                  <th scope="row">
                    <i className="swatch" style={{ background: colors.get(one.entity) }} /> {one.name}
                  </th>
                  <td>{clock(replay, one.born)}</td>
                  <td>{gone ? clock(replay, one.gone) : ""}</td>
                  <td>{Math.round(most)}</td>
                  <td>{gone ? "" : Math.round(last)}</td>
                  <td>
                    {one.leaders.map(([at, who], i) => {
                      const leader = past.bodies.get(who);
                      return (
                        leader && (
                          <button key={i} data-gone={leader.gone >= 0} title={`from ${clock(replay, at)}`} onClick={(e) => (e.stopPropagation(), onSelect(who))}>
                            {leader.name}
                          </button>
                        )
                      );
                    })}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
