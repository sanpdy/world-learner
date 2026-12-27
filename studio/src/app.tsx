import { Fragment, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { firstWorld, get, post, type Config, type Detail, type Entry, type Json, type Preview, type Status, type World } from "./api";
import { Chart, type Line } from "./chart";
import { Dialog, Menus, Palette, useShortcuts, type Command } from "./commands";
import { useLive, usePreview, useReplay, useServer, type Known, type Live } from "./data";
import { Looks } from "./looks";
import { Assistant, Experiments, Life, useExperiments } from "./make";
import { hasAges, History, type View } from "./history";
import { About, Chronicle, hasFamily, PACES, Saved, Sides, Tools, useSaved, useSession, type Session, type Start } from "./play";
import type { Frame, Power, Replay, Scene } from "./replay";
import type { Wardrobe } from "./models";
import { flatten, Settings, split, wrong, type Flat } from "./settings";
import { Viewport } from "./viewport";

const MODES = ["Build", "Train", "Evaluate", "Play"] as const;
type Mode = (typeof MODES)[number];

const SPEEDS = [0.25, 0.5, 1, 2, 4];
const SERIES = ["#c4912f", "#d8425e", "#4a90c2"];
const MARKS: Record<Status, string> = {
  running: "▶",
  finished: "✓",
  stopped: "■",
  failed: "✕",
  interrupted: "!",
  damaged: "✕",
};

const mean = (values: number[]) => values.reduce((sum, v) => sum + v, 0) / values.length;
const spread = (values: number[]) => Math.sqrt(mean(values.map((v) => (v - mean(values)) ** 2)));
const whole = (value: number) => value.toLocaleString("en", { maximumFractionDigits: 0 });

/** A value that this browser remembers. */
function useKept<T>(name: string, initial: T) {
  const [value, setValue] = useState<T>(() => {
    try {
      return { v: initial, ...(JSON.parse(localStorage.getItem(name) ?? "{}") as { v?: T }) }.v;
    } catch {
      return initial;
    }
  });
  useEffect(() => localStorage.setItem(name, JSON.stringify({ v: value })), [name, value]);
  return [value, setValue] as const;
}

export function App() {
  const [mode, setMode] = useKept<Mode>("mode", "Train");
  useEffect(() => void (firstWorld && setMode("Build")), [setMode]);
  const [chosen, setChosen] = useKept<string | null>("run", null);
  /** The world that everything is about. "" is all of them, and null that nobody has chosen yet. */
  const [place, setPlace] = useKept<string | null>("world", null);
  useEffect(() => void (firstWorld && setPlace(firstWorld)), [setPlace]);
  const [compared, setCompared] = useState<string[]>([]);
  /** The step that is watched, or null to follow the newest Checkpoint. */
  const [step, setStep] = useState<number | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useKept("speed", 1);
  const [loop, setLoop] = useKept("loop", true);
  const [follow, setFollow] = useKept("follow", true);
  const [flat, setFlat] = useKept("flat", false);
  const [models, setModels] = useKept("models", true);
  const [days, setDays] = useKept("days", true);
  const [panels, setPanels] = useKept("panels", { left: true, right: true, lower: true });
  const [window_, setWindow] = useState<"palette" | "keys" | "world" | "assist" | null>(null);
  const [notice, setNotice] = useState<{ text: string; bad: boolean } | null>(null);
  const [busy, setBusy] = useState(false);
  const [changes, setChanges] = useState<Flat>({});
  const [worlds, setWorlds] = useState<Record<string, World>>({});
  const [templates, setTemplates] = useState<Record<string, string>>({});
  const [draft, setDraft] = useState<{ preset: string; name: string; seed: number; changes: Flat }>({
    preset: "",
    name: "",
    seed: 0,
    changes: {},
  });

  const [selected, setSelected] = useState<string | null>(chosen);
  const server = useServer([...new Set([...(selected ? [selected] : []), ...compared])], mode);
  const { runs, jobs, known } = server;
  const view = useRef<Viewport | null>(null);

  useEffect(() => {
    get<{ worlds: Record<string, World>; templates: Record<string, string> }>("/worlds").then(
      (found) => {
        setWorlds(found.worlds);
        setTemplates(found.templates);
      },
      (error: Error) => setNotice({ text: error.message, bad: true }),
    );
    // training.json may be edited meanwhile, and an assistant may make new worlds.
    const again = setInterval(() => {
      if (document.hidden) return;
      get<{ worlds: Record<string, World> }>("/worlds").then(
        (found) => setWorlds((before) => (JSON.stringify(before) === JSON.stringify(found.worlds) ? before : found.worlds)),
        () => {},
      );
    }, 3000);
    return () => clearInterval(again);
  }, [mode]);

  const worldOf = useMemo(() => {
    const names = new Map(Object.entries(worlds).map(([name, { config }]) => [(config.environment as Config | undefined)?.name, name]));
    return (run: Entry) => names.get(run.world) ?? run.world;
  }, [worlds]);
  const ready = runs !== null && Object.keys(worlds).length > 0;
  const places = [...new Set([...Object.keys(worlds), ...(ready ? runs.map(worldOf) : [])])].filter(Boolean);
  const listed = useMemo(() => (runs ?? []).filter((run) => !place || worldOf(run) === place), [runs, place, worldOf]);
  const lost = place === null || (place !== "" && !places.includes(place));
  useEffect(() => {
    if (!ready || !lost) return;
    const run = runs.find((run) => run.id === selected);
    setPlace(run ? worldOf(run) : Object.keys(worlds)[0]!);
  }, [ready, lost, runs, selected, worlds, worldOf, setPlace]);
  useEffect(() => {
    if (ready && !lost && !listed.some((run) => run.id === selected)) setSelected(listed[0]?.id ?? null);
  }, [ready, lost, listed, selected]);
  const nothing = ready && !lost && !listed.length;
  useEffect(() => void (nothing && setMode("Build")), [nothing, place, setMode]);
  const choose = (world: string) => {
    setPlace(world);
    setCompared([]);
  };
  useEffect(() => {
    setChosen(selected);
    setStep(null);
    setPicked(null);
    setChanges({});
  }, [selected, setChosen]);

  const entry = runs?.find((run) => run.id === selected);
  // A new Run is always in the world that is shown.
  const current = place || (entry ? worldOf(entry) : "");
  useEffect(() => {
    if (current) setDraft((d) => (d.preset === current ? d : { preset: current, name: "", seed: 0, changes: {} }));
  }, [current]);
  const run = selected ? known[selected]?.detail : undefined;
  const config = useMemo(() => (run ? runSettings(run) : {}), [run]);
  const samples = useMemo(() => run?.replays.filter((r) => r.label === "sample") ?? [], [run]);
  const watched = step ?? samples.at(-1)?.step ?? run?.checkpoints.at(-1) ?? null;
  const file = picked ?? samples.find((r) => r.step === watched)?.name ?? null;
  const world = worlds[draft.preset];
  const building = mode === "Build" && world?.folder ? draft.preset : null;
  const tried = useMemo(() => {
    const prefix = "environment.settings.";
    const changed = Object.entries(draft.changes).filter(([name]) => name.startsWith(prefix));
    // Of several values to try, the first is shown.
    return Object.fromEntries(changed.map(([name, value]) => [name.slice(prefix.length), Array.isArray(value) ? value[0]! : value]));
  }, [draft.changes]);
  const preview = usePreview(building, tried);
  const played = useRef<Record<string, string>>({});
  if (building && preview?.replay) played.current[building] = `/worlds/${building}/preview/${preview.replay}`;
  const recorded = run && file ? `/runs/${selected}/replays/${file}` : null;
  const { replay: kept, error: unreadable } = useReplay(building ? (played.current[building] ?? null) : recorded);
  // While a Run learns, one of its worlds is shown, unless somebody picked something else.
  const following = !building && run?.status === "running" && step === null && !picked;
  const { live, next } = useLive(following ? run.id : null);
  const [saved, askSaved] = useSaved();
  const { session, begin, end, tell, save } = useSession({
    onFrames: () => view.current?.arrived(),
    onTrouble: (text) => setNotice({ text, bad: true }),
    picture: async () => view.current?.picture() ?? "",
    onSaved: askSaved,
  });
  /** Whether what is shown goes on live and can be changed. */
  const inside = mode === "Play" && !!session;
  const replay = inside ? session.replay : (live?.replay ?? kept);
  const wearing = worlds[current];
  const wardrobe = useMemo(() => (models && wearing?.models ? { world: current, models: wearing.models, looks: wearing.looks ?? {} } : null), [models, current, wearing]);
  const [pace, setPace] = useState(1);
  const [power, setPower] = useState<Power | null>(null);
  const [size, setSize] = useState(2);
  const [body, setBody] = useState<number | null>(null);
  const [stay, setStay] = useState(false);
  const [over, setOver] = useState<View | null>(null);
  const goSee = (who: number) => {
    setBody(who);
    view.current?.visit(who);
  };
  const [liveSettings, setLiveSettings] = useState<Flat>({});
  const hold = (next: Power | null) => {
    setPower(next);
    if (next) setSize(next.brush);
  };
  useEffect(() => view.current?.hold(inside && power ? size : null), [inside, power, size]);
  useEffect(() => view.current?.select(body, stay), [body, stay]);
  useEffect(() => (setBody(null), setOver(null)), [replay]);
  const covered = mode === "Play" && over !== null && !!replay;
  useLayoutEffect(() => view.current?.cover(covered), [covered]);
  useEffect(() => {
    end();
    setLiveSettings({});
  }, [current, selected, end]);
  // Nobody wants to miss what happens while they look at something else.
  useEffect(() => tell({ do: inside && playing ? "go" : "pause" }), [inside, playing, tell]);
  useEffect(() => tell({ do: "speed", times: pace }), [pace, tell]);
  useEffect(() => {
    const put = (e: KeyboardEvent) => e.key === "Escape" && (setPower(null), setOver(null));
    addEventListener("keydown", put);
    return () => removeEventListener("keydown", put);
  }, []);
  const use = (name: string, x: number, y: number) => tell({ do: "power", name, x, y, size });
  const goOn = (start: Start) =>
    act("Starting the world", async () => {
      setPlaying(true);
      await begin(start);
    });
  const playLive = (as: "learned" | "scripted") => {
      const learned = as === "learned" && run && watched !== null;
      const settings = Object.fromEntries(Object.entries(liveSettings).map(([name, value]) => [name.replace("environment.settings.", ""), value]));
      return goOn({ world: current, seed: Math.floor(Math.random() * 1e6), settings, ...(learned ? { run: run.id, step: watched } : {}) });
    };
  const keepWorld = () => act("Saving the world", save);

  /** Go to the Checkpoint nearest to a step. */
  const goTo = (target: number) => {
    const steps = run?.checkpoints ?? [];
    if (!steps.length) return;
    const near = steps.reduce((a, b) => (Math.abs(b - target) < Math.abs(a - target) ? b : a));
    setPicked(null);
    setStep(near === steps.at(-1) && run?.status === "running" ? null : near);
  };
  const beside = (by: number) => {
    const steps = run?.checkpoints ?? [];
    const next = steps[steps.indexOf(watched ?? -1) + by];
    if (next !== undefined) goTo(next);
  };

  const act = async (text: string, work: () => Promise<unknown>) => {
    setBusy(true);
    setNotice({ text, bad: false });
    try {
      await work();
      setNotice(null);
    } catch (error) {
      setNotice({ text: (error as Error).message, bad: true });
    }
    await server.refresh();
    setBusy(false);
  };
  const open = async (work: Promise<{ id: string }>) => {
    const { id } = await work;
    await server.refresh();
    setSelected(id);
    setMode("Train");
  };
  const start = (vary: Record<string, Json[]>, single: Flat, seeds: number) =>
    Object.keys(vary).length
      ? act("Starting the experiment", async () => {
          await post("/experiments", { world: draft.preset, name: draft.name, vary, seeds, changes: single });
          setMode("Evaluate");
        })
      : act("Starting the Run", () => open(post("/runs", { preset: draft.preset, name: draft.name, seed: draft.seed, changes: draft.changes })));
  const create = (name: string, template: string) =>
    act(`Making the world ${name}`, async () => {
      const made = await post<World>("/worlds", { name, template });
      setWorlds((before) => ({ ...before, [name]: made }));
      choose(name);
      setMode("Build");
      setWindow(null);
    });
  const fork = () =>
    run &&
    watched !== null &&
    act(`Forking from step ${whole(watched)}`, () =>
      open(post(`/runs/${run.id}/fork`, { step: watched, seed: run.seed, changes })),
    );
  const stop = () => run && act("Asking the Run to stop", () => post(`/runs/${run.id}/stop`));
  const resume = () => run && act("Resuming the Run", () => post(`/runs/${run.id}/resume`));
  const compare = (id: string) =>
    setCompared((before) => (before.includes(id) ? before.filter((x) => x !== id) : [...before, id].slice(-2)));

  const tries = useExperiments(mode === "Evaluate", busy).filter(({ world }) => !place || world === place);
  const measured = run?.evaluations.filter(({ step }) => step === watched).at(-1);

  const running = run?.status === "running";
  const resumable = run && ["stopped", "failed", "interrupted"].includes(run.status);
  const frame = useRef<Frame | null>(null);
  const before = useRef(replay);
  if (before.current !== replay) {
    // A frame of another scene cannot be described with this one.
    if (JSON.stringify(before.current?.scene) !== JSON.stringify(replay?.scene)) frame.current = null;
    before.current = replay;
  }
  const jump = (by: number) => {
    if (inside) {
      setPlaying(false);
      if (by > 0) tell({ do: "tick" });
      return;
    }
    setPlaying(false);
    if (frame.current) view.current?.seek(frame.current.tick + by);
  };
  const commands: Command[] = [
    { menu: "World", label: "New world", keys: "W", run: () => setWindow("world") },
    { menu: "World", label: "Let an AI make it", keys: "A", run: () => setWindow("assist") },
    {
      menu: "World",
      label: "Copy the path of its code",
      enabled: !!world?.folder,
      run: () => void navigator.clipboard.writeText(world!.folder!),
    },
    { menu: "Run", label: "New Run", keys: "N", run: () => setMode("Build") },
    { menu: "Run", label: "Stop", enabled: running && !busy, apart: true, run: () => void stop() },
    { menu: "Run", label: "Resume", enabled: !!resumable && !busy, run: () => void resume() },
    { menu: "Run", label: "Fork from this Checkpoint", enabled: watched !== null && !busy, run: () => void fork() },
    {
      menu: "Run",
      label: "Copy the Run's id",
      enabled: !!run,
      apart: true,
      run: () => void navigator.clipboard.writeText(run!.id),
    },
    ...MODES.map((name, i) => ({
      menu: "View",
      label: name,
      keys: String(i + 1),
      checked: mode === name,
      run: () => setMode(name),
    })),
    { menu: "View", label: "Runs panel", checked: panels.left, apart: true, run: () => setPanels({ ...panels, left: !panels.left }) },
    { menu: "View", label: "Inspector", checked: panels.right, run: () => setPanels({ ...panels, right: !panels.right }) },
    { menu: "View", label: "Lower panel", checked: panels.lower, run: () => setPanels({ ...panels, lower: !panels.lower }) },
    { menu: "View", label: "Follow the agent", keys: "L", checked: follow, apart: true, run: () => setFollow(!follow) },
    { menu: "View", label: "Flat drawing", keys: "D", checked: flat, run: () => setFlat(!flat) },
    { menu: "View", label: "3D models", keys: "M", checked: models, run: () => setModels(!models) },
    { menu: "View", label: "Day and night on maps", keys: "T", checked: days, run: () => setDays(!days) },
    { menu: "View", label: "Family tree", keys: "G", checked: mode === "Play" && over === "family", enabled: mode === "Play" && !!replay && body !== null && hasFamily(replay.scene, replay.past.bodies.get(body)?.kind), apart: true, run: () => setOver(over === "family" ? null : "family") },
    { menu: "View", label: "Everything over time", keys: "H", checked: mode === "Play" && over === "ages", enabled: mode === "Play" && !!replay && hasAges(replay.scene), run: () => setOver(over === "ages" ? null : "ages") },
    { menu: "View", label: "Frame the whole scene", keys: "F", run: () => view.current?.frameAll() },
    { menu: "Playback", label: "Play this world live", keys: "P", enabled: !session && !busy && !!current && !(selected && !run) && (!!run?.checkpoints.length || !!worlds[current]?.folder), run: () => (setMode("Play"), void playLive(run?.checkpoints.length ? "learned" : "scripted")) },
    { menu: "Playback", label: "Save the live world", keys: "S", enabled: !!session?.lasting && !busy, run: () => void keepWorld() },
    { menu: "Playback", label: "End the live world", enabled: !!session, run: end },
    { menu: "Playback", label: playing ? "Pause" : "Play", keys: "Space", run: () => setPlaying(!playing) },
    { menu: "Playback", label: "Restart", keys: "R", run: () => frame.current && view.current?.seek(replay!.frames[0]!.tick) },
    { menu: "Playback", label: "Step back", keys: ",", run: () => jump(-1) },
    { menu: "Playback", label: "Step forward", keys: ".", run: () => jump(1) },
    { menu: "Playback", label: "Loop", checked: loop, run: () => setLoop(!loop) },
    ...SPEEDS.map((s, i) => ({
      menu: "Playback",
      label: `Speed ${s}×`,
      checked: speed === s,
      apart: i === 0,
      run: () => setSpeed(s),
    })),
    { menu: "Playback", label: "Earlier Checkpoint", keys: "[", apart: true, run: () => beside(-1) },
    { menu: "Playback", label: "Later Checkpoint", keys: "]", run: () => beside(1) },
    { menu: "Help", label: "Find a command", keys: "Ctrl K", run: () => setWindow("palette") },
    { menu: "Help", label: "Keyboard shortcuts", keys: "?", run: () => setWindow("keys") },
  ];
  useShortcuts(commands);

  const failure = jobs.find((job) => job.state === "failed" && job.run === selected);
  const trouble = server.lost ?? (notice?.bad ? notice.text : null) ?? unreadable ?? failure?.said;
  const everything = [selected, ...compared].flatMap((id) => (id && known[id] ? [known[id]] : []));

  return (
    <>
      <div className="top">
        <b className="mark" aria-hidden>
          <svg viewBox="0 0 12 12">
            <path d="M1 2l2.5 8L6 3.5 8.5 10 11 2" fill="none" stroke="#fff" strokeWidth="1.6" />
          </svg>
        </b>
        <Menus commands={commands} />
        <span className="crumb">{entry ? entry.name : "WorldLearner Studio"}</span>
      </div>
      <header>
        <label className="place">
          <span>world</span>
          <select value={place ?? ""} title="Everything below is about this world" onChange={(e) => choose(e.target.value)}>
            {places.map((name) => (
              <option key={name}>{name}</option>
            ))}
            <option value="">All worlds</option>
          </select>
        </label>
        <div role="tablist" className="modes" aria-label="Workspaces">
          {MODES.map((name) => (
            <button key={name} role="tab" aria-selected={mode === name} onClick={() => setMode(name)}>
              {name}
            </button>
          ))}
        </div>
        <button className="find" onClick={() => setWindow("palette")}>
          Find a command <kbd>Ctrl K</kbd>
        </button>
      </header>
      <main className={`${panels.left ? "" : "nl"} ${panels.right ? "" : "nr"} ${panels.lower ? "" : "nb"}`}>
        {panels.left && (
          <RunList runs={ready ? listed : null} world={place ?? ""} worldOf={worldOf} onWorld={choose} selected={selected} compared={compared} onSelect={setSelected} onCompare={compare} onNew={() => setMode("Build")} />
        )}
        <Stage
          replay={replay}
          hint={inside ? "Starting the world" : building ? "Playing the world for the first time" : recorded ? "Loading the episode" : hint(run, runs && listed, watched, mode === "Play" && !!worlds[current]?.folder)}
          onPick={setBody}
          onUse={(x, y) => power && use(power.name, x, y)}
          caption={inside ? `Live, ${session.player}` : building ? playedBy(building, preview) : live ? liveCaption(live, run) : caption(run, watched, picked)}
          onNext={live && !inside ? next : undefined}
          loop={loop && !live}
          speed={live ? live.pace * speed : speed}
          {...{ playing, follow, flat, days, setPlaying, view, frame, wardrobe }}
          onTrouble={(text) => setNotice({ text, bad: true })}
        />
        {covered && <LiveHistory {...{ replay, frame, body, over }} onOver={setOver} onSelect={goSee} />}
        {panels.right &&
          (mode === "Build" ? (
            <Build {...{ worlds, preview, draft, setDraft, busy }} scene={building ? replay?.scene : undefined} onWorld={(world) => setWorlds((before) => ({ ...before, [current]: world }))} onTrouble={(text) => setNotice({ text, bad: true })} onStart={(vary, single, seeds) => void start(vary, single, seeds)} onNew={() => setWindow("world")} />
          ) : mode === "Play" ? (
            <aside className="panel right" aria-label="Play">
              <div className="action">
                {session ? (
                  <button className="primary" onClick={end}>
                    End this world
                  </button>
                ) : (
                  <button className="primary" disabled={busy || !current || (!!selected && !run) || (!run?.checkpoints.length && !worlds[current]?.folder)} onClick={() => void playLive(run?.checkpoints.length ? "learned" : "scripted")}>
                    Play live
                  </button>
                )}
                {session?.lasting && (
                  <button disabled={busy} title="Keep it as it is now, to come back to it later" onClick={() => void keepWorld()}>
                    Save <kbd>S</kbd>
                  </button>
                )}
                {!session && worlds[current]?.folder && !!run?.checkpoints.length && (
                  <button disabled={busy} title="With the players that come with the world, or at random" onClick={() => void playLive("scripted")}>
                    Without learning
                  </button>
                )}
              </div>
              {body !== null && replay && <LiveAbout {...{ replay, frame, body, stay }} onStay={setStay} onSelect={goSee} onFamily={() => setOver("family")} onClose={() => setBody(null)} />}
              {!session && (
                <>
                  <p className="note">
                    The world goes on for as long as you like, with {watched !== null && run ? `the agents of ${run.name} at step ${whole(watched)}` : "the players that come with it"}. You can change it while it runs.
                  </p>
                  <Saved
                    saved={saved.filter(({ world }) => world === current)}
                    busy={busy}
                    onGoOn={(one) => void goOn({ world: one.world, saved: one.id, seed: 0, settings: {} })}
                    onRemove={(one) => void act("Deleting the saved world", async () => (await post(`/saved/${one.id}/remove`), askSaved()))}
                  />
                  <Settings original={Object.fromEntries(Object.entries(config).filter(([name]) => name.startsWith("environment.settings.")))} changes={liveSettings} onChange={setLiveSettings} limits={run?.world?.limits} />
                </>
              )}
              {session && body === null && <p className="note">Click on somebody to see who they are.</p>}
            </aside>
          ) : (
            <Inspector
              tick={replay?.scene.seconds_per_tick}
              steps={entry?.step}
              {...{ run, mode, watched, config, changes, setChanges, busy }}
              onFork={() => void fork()}
              onStop={() => void stop()}
              onResume={resumable ? () => void resume() : undefined}
              onEvaluate={(body) =>
                void act("Evaluating", () => post(`/runs/${run!.id}/evaluate`, { ...body, step: watched! }))
              }
              onRate={() => void act("Rating the Checkpoints", () => post(`/runs/${run!.id}/rate`, { games: 40 }))}
              others={(runs ?? []).filter((other) => other.id !== selected && other.step > 0 && other.world === entry?.world)}
              evaluating={jobs.some((job) => job.run === selected && job.state === "running" && /^wl (evaluate|rate)/.test(job.command))}
            />
          ))}
        <section className="bottom">
          <Timeline
            run={building || inside ? undefined : run}
            watched={building || inside ? null : watched}
            none={inside ? "Live" : building ? "The world as it is now" : "No Checkpoint"}
            following={step === null && !picked}
            live={live?.step ?? null}
            playing={playing}
            speed={inside ? pace : speed}
            onPlay={() => setPlaying(!playing)}
            onSpeed={() => inside ? setPace(PACES[(PACES.indexOf(pace) + 1) % PACES.length]!) : setSpeed(SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]!)}
            onStep={goTo}
            onFollow={() => (setStep(null), setPicked(null))}
          />
          {panels.lower && (
            <div className="lower" role="tabpanel" aria-label={mode}>
              {mode === "Build" &&
                (building ? <World world={preview?.world} preview={preview} /> : <World world={run?.world} weights={run?.config.reward_weights as Config} />)}
              {mode === "Train" && <Curves known={everything} watched={watched} onStep={goTo} />}
              {mode === "Evaluate" && (
                <Experiments
                  found={tries}
                  selected={selected}
                  onOpen={setSelected}
                  onStop={(id) => void act("Asking the experiment to stop", () => post(`/runs/${id}/stop`))}
                  onGoOn={(id) => void act("Going on with the experiment", () => post("/experiments", { id }))}
                />
              )}
              {mode === "Evaluate" && (
                <Results
                  known={everything}
                  selected={selected}
                  watched={watched}
                  onOpen={(id, at) => {
                    if (id === selected) goTo(at);
                  }}
                  onReplay={(name) => (setPicked(name), setPlaying(true))}
                />
              )}
              {mode === "Evaluate" && measured && <Life evaluation={measured} />}
              {inside && session.replay && <LivePanel {...{ session, frame, power, size, body }} onHold={hold} onSize={setSize} onUse={(p) => use(p.name, 0, 0)} onSelect={goSee} onAges={() => setOver("ages")} />}
              {mode === "Play" && !inside && <Watching run={run} replay={replay} file={file} frame={frame} body={body} onSelect={goSee} onPick={setPicked} onSeek={(t) => view.current?.seek(t)} />}
            </div>
          )}
        </section>
      </main>
      <footer role="status">
        {trouble ? (
          <span className="trouble">
            ⚠ {trouble}
            {notice?.bad && !server.lost && <button onClick={() => setNotice(null)}>Dismiss</button>}
          </span>
        ) : (
          <span>{notice?.text ?? (entry ? `${entry.id}: ${entry.status} at step ${whole(entry.step)}` : "No Run selected")}</span>
        )}
        <span id="cost" />
      </footer>
      {window_ === "palette" && <Palette commands={commands} onClose={() => setWindow(null)} />}
      {window_ === "world" && (
        <NewWorld templates={templates} busy={busy} trouble={notice?.bad ? notice.text : null} onAssist={() => setWindow("assist")} onCreate={(name, template) => void create(name, template)} onClose={() => setWindow(null)} />
      )}
      {window_ === "assist" && <Assistant onClose={() => setWindow(null)} />}
      {window_ === "keys" && (
        <Dialog label="Keyboard shortcuts" onClose={() => setWindow(null)}>
          <h2>Keyboard shortcuts</h2>
          {commands
            .filter((c) => c.keys)
            .map((c) => (
              <div className="kv" key={c.label}>
                <span>{c.label}</span>
                <kbd>{c.keys}</kbd>
              </div>
            ))}
        </Dialog>
      )}
    </>
  );
}

/** The settings of a Run, with a row for each reward term even if its weight was never set. */
function runSettings(run: Detail): Flat {
  const weights: Flat = {};
  for (const group of Object.values(run.world?.groups ?? {}))
    for (const term of group.reward_terms) weights[`reward_weights.${term}`] = 1;
  const { environment, ...rest } = run.config as { environment: Config } & Config;
  return { ...weights, ...flatten(rest), ...flatten({ environment }) };
}

function playedBy(world: string, preview: Preview | null): string {
  const player = preview?.player;
  if (preview?.problems.length && !player) return `${world}, the last version that worked`;
  if (!player) return world;
  if (player.run) return `${world} as it is now, played by ${player.name} from step ${whole(player.step)}`;
  if (player.name) return `${world} as it is now, played by its own ${player.name}`;
  return `${world} as it is now, played at random`;
}

function hint(run: Detail | undefined, runs: Entry[] | null, watched: number | null, playable: boolean): string {
  if (!runs) return "Connecting to the Studio server";
  if (!runs.length && playable) return "Play live lets this world go on, and you can change it";
  if (!runs.length) return "Start a Run, and its agent appears here with the first Checkpoint";
  if (!run) return "Loading the Run";
  if (watched === null) return "The first Checkpoint is on its way";
  return "This Checkpoint has no recording";
}

function caption(run: Detail | undefined, watched: number | null, picked: string | null): string {
  if (!run || watched === null) return "";
  if (!picked) return `Checkpoint ${whole(watched)}, sample episode`;
  const file = run.replays.find((r) => r.name === picked);
  return file ? `Checkpoint ${whole(file.step)}, evaluation episode ${file.world + 1}` : "";
}

function liveCaption(live: Live, run: Detail | undefined): string {
  const worlds = Number((run?.config.environment as Config | undefined)?.worlds ?? 1);
  const which = worlds > 1 ? `one of the ${whole(worlds)} worlds it learns in` : "the world it learns in";
  return `Live: ${which}, at step ${whole(live.step)}`;
}

/** How long all agents together have practised. */
function practice(steps: number, tick: number): string {
  const seconds = steps * tick;
  const [size, unit] = ([[86400 * 365, "years"], [86400, "days"], [3600, "hours"], [60, "minutes"]] as const).find(([size]) => seconds >= 2 * size) ?? [1, "seconds"];
  return `${(seconds / size).toFixed(seconds / size < 10 ? 1 : 0)} ${unit}`;
}

function RunList(props: {
  runs: Entry[] | null;
  /** Whose Runs these are, or "" for those of all worlds. */
  world: string;
  worldOf: (run: Entry) => string;
  onWorld: (world: string) => void;
  selected: string | null;
  compared: string[];
  onSelect: (id: string) => void;
  onCompare: (id: string) => void;
  onNew: () => void;
}) {
  const runs = props.runs ?? [];
  const known = new Set(runs.map((run) => run.id));
  const parentOf = (run: Entry) => run.parent?.split("@")[0] ?? "";
  const rows: [Entry, number][] = [];
  const add = (run: Entry, depth: number) => {
    rows.push([run, depth]);
    for (const child of runs) if (parentOf(child) === run.id) add(child, depth + 1);
  };
  // Each world together, and the one with the newest Run first.
  const worlds = [...new Set(runs.map(props.worldOf))];
  for (const world of worlds)
    for (const run of runs) if (props.worldOf(run) === world && !known.has(parentOf(run))) add(run, 0);
  const starts = (i: number) => !props.world && (i === 0 || props.worldOf(rows[i]![0]) !== props.worldOf(rows[i - 1]![0]));
  return (
    <aside className="panel left" aria-label="Runs">
      <h2>
        <span>{props.world ? `Runs in ${props.world}` : "Runs in all worlds"}</span>
        <button onClick={props.onNew}>New</button>
      </h2>
      {rows.map(([run, depth], i) => {
        const at = props.compared.indexOf(run.id);
        const color = run.id === props.selected ? SERIES[0] : at >= 0 ? SERIES[at + 1] : undefined;
        return (
          <Fragment key={run.id}>
          {starts(i) && (
            <h3>
              <button title="Show only this world" onClick={() => props.onWorld(props.worldOf(run))}>
                {props.worldOf(run) || "damaged"}
              </button>
            </h3>
          )}
          <div className="row" data-selected={run.id === props.selected} style={{ paddingLeft: 10 + depth * 14 }}>
            <button className="name" aria-pressed={run.id === props.selected} title={run.id} onClick={() => props.onSelect(run.id)}>
              <i className={`state ${run.status}`} title={run.status}>
                {MARKS[run.status]}
              </i>
              <span>{run.name}</span>
              <small>{whole(run.step)}</small>
            </button>
            <button
              className="compare"
              aria-pressed={at >= 0}
              disabled={run.id === props.selected}
              title={run.id === props.selected ? "Shown in the charts" : "Compare in the charts"}
              aria-label={`Compare ${run.name}`}
              onClick={() => props.onCompare(run.id)}
            >
              <i style={color ? { background: color, borderColor: color } : undefined} />
            </button>
          </div>
          </Fragment>
        );
      })}
      {props.runs && !rows.length && <p className="note">No Runs yet. Each training of this world will be one.</p>}
    </aside>
  );
}

function Stage(props: {
  replay: Replay | null;
  hint: string;
  caption: string;
  playing: boolean;
  speed: number;
  loop: boolean;
  follow: boolean;
  flat: boolean;
  days: boolean;
  wardrobe: Wardrobe | null;
  onTrouble: (text: string) => void;
  /** What to do at the end, instead of stopping there. */
  onNext?: () => void;
  setPlaying: (playing: boolean) => void;
  onPick: (entity: number | null) => void;
  onUse: (x: number, y: number) => void;
  view: React.RefObject<Viewport | null>;
  frame: React.RefObject<Frame | null>;
}) {
  const doing = useRef(props);
  doing.current = props;
  const canvas = useRef<HTMLCanvasElement>(null);
  const hud = useRef<HTMLSpanElement>(null);
  const bars = useRef<HTMLDivElement>(null);
  const seek = useRef<HTMLInputElement>(null);
  const { replay, view, frame, setPlaying } = props;
  const now = useRef(replay);
  now.current = replay;
  const playingNow = useRef(props.playing);
  playingNow.current = props.playing;
  const onNext = useRef(props.onNext);
  onNext.current = props.onNext;

  // All of this happens together with the page. Later, a picture could be drawn in between, of the replay before.
  useLayoutEffect(() => {
    const viewport = new Viewport(canvas.current!);
    let written = 0;
    view.current = viewport;
    viewport.onEnd = () => (onNext.current ? onNext.current() : setPlaying(false));
    viewport.onPick = (entity) => doing.current.onPick(entity);
    viewport.onTrouble = (text) => doing.current.onTrouble(text);
    viewport.onUse = (x, y) => doing.current.onUse(x, y);
    viewport.onDraw = (shown, cost, drawn) => {
      if (drawn !== now.current) return; // the page is already at the next replay, whose scene does not fit this frame
      frame.current = shown;
      if (seek.current && shown) seek.current.value = String(shown.tick);
      if (bars.current) drawBars(bars.current, now.current, shown);
      const time = performance.now();
      if (viewport.playing && time - written < 125) return; // text at eight times a second
      written = time;
      const scene = now.current?.scene;
      if (hud.current)
        hud.current.textContent =
          shown && scene ? `${(scene.numbers.length > 6 ? [] : scene.numbers).map(([name], i) => `${name.replaceAll("_", " ")} ${+shown.numbers[i]!.toFixed(2)}, `).join("")}tick ${shown.tick}${now.current!.live ? "" : ` of ${now.current!.frames.at(-1)!.tick}`}, ${(shown.tick * scene.seconds_per_tick).toFixed(1)} s` : "";
      const place = document.getElementById("cost");
      if (place) place.textContent = `drawn in ${cost.toFixed(1)} ms`;
    };
    return () => {
      viewport.dispose();
      view.current = null;
    };
  }, [view, frame, setPlaying]);
  useLayoutEffect(() => {
    view.current?.show(replay);
    if (playingNow.current) view.current?.play(true); // it had come to its end
  }, [replay, view]);
  useLayoutEffect(() => view.current?.play(props.playing), [props.playing, view]);
  useLayoutEffect(() => {
    if (view.current) Object.assign(view.current, { speed: props.speed, loop: props.loop, follow: props.follow, days: props.days });
    view.current?.wake();
  }, [props.speed, props.loop, props.follow, props.days, view]);
  useLayoutEffect(() => view.current?.drawFlat(props.flat), [props.flat, view]);
  useLayoutEffect(() => view.current?.dress(props.wardrobe), [props.wardrobe, view]);

  return (
    <section className="stage" aria-label="Viewport">
      <canvas ref={canvas} aria-label="The agent in its world" role="img" />
      <div className="bars" ref={bars} aria-hidden />
      {replay ? (
        <div className="hud">
          <span>{props.caption}</span>
          <span ref={hud} />
          {!replay.live && <input
            ref={seek}
            type="range"
            aria-label="Position in the episode"
            min={replay.frames[0]?.tick}
            max={replay.frames.at(-1)?.tick}
            defaultValue={0}
            onInput={(e) => {
              setPlaying(false);
              view.current?.seek(Number(e.currentTarget.value));
            }}
          />}
        </div>
      ) : (
        <p className="hint">{props.hint}</p>
      )}
    </section>
  );
}

/** The energy of up to four agents, on top of the picture. The Play panel has the same as text. */
function drawBars(place: HTMLElement, replay: Replay | null, shown: Frame | null) {
  const rows: { name: string; value: string; low: number; high: number; now: number }[][] = [];
  if (replay && shown && shown.kind.length <= 24)
    shown.kind.forEach((kind, i) => {
      const values = replay.scene.kinds[kind]?.values ?? [];
      if (values.length) rows.push(values.map(([value, low, high], v) => ({ name: replay.scene.kinds[kind]!.name, value, low, high, now: shown.values[i * replay.width + v] ?? 0 })));
    });
  if (rows.length > 4) rows.length = 0;
  const built = rows.map((row, i) => `${row[0]!.name} ${i + 1}: ${row.map(({ value }) => value).join(", ")}`).join("; ");
  if (place.dataset.built !== built) {
    place.dataset.built = built;
    place.replaceChildren(
      ...rows.map((row, i) => {
        const block = document.createElement("div");
        block.append(rows.length > 1 ? `${row[0]!.name} ${i + 1}` : row[0]!.name);
        for (const { value } of row) block.append(Object.assign(document.createElement("i"), { title: value }));
        return block;
      }),
    );
  }
  place.querySelectorAll("i").forEach((bar, k) => {
    const { low, high, now } = rows.flat()[k]!;
    bar.style.setProperty("--v", String(Math.max(0, Math.min(1, (now - low) / (high - low)))));
  });
}

function Timeline(props: {
  run: Detail | undefined;
  watched: number | null;
  /** What to say when nothing is watched. */
  none: string;
  following: boolean;
  /** The step of what is shown, if it is from the training itself and not from a Checkpoint. */
  live: number | null;
  playing: boolean;
  speed: number;
  onPlay: () => void;
  onSpeed: () => void;
  onStep: (step: number) => void;
  onFollow: () => void;
}) {
  const { run, watched } = props;
  const end = Math.max(Number(run?.config.steps ?? 1), run?.checkpoints.at(-1) ?? 1);
  return (
    <div className="timeline">
      <button className="icon" aria-label={props.playing ? "Pause" : "Play"} title="Space" onClick={props.onPlay}>
        <svg viewBox="0 0 14 14">{props.playing ? <path d="M4 2.5v9M10 2.5v9" /> : <path d="M4 2.5l7 4.5-7 4.5z" fill="currentColor" />}</svg>
      </button>
      <button onClick={props.onSpeed} title="Playback speed">
        {props.speed}×
      </button>
      <div className="track">
        {run?.checkpoints.map((s) => <s key={s} data-on={s === watched && props.live === null} style={{ left: `${(s / end) * 100}%` }} />)}
        <input
          type="range"
          aria-label="Training step to watch"
          aria-valuetext={watched === null ? "none" : `Checkpoint ${whole(watched)}`}
          disabled={!run?.checkpoints.length}
          min={0}
          max={end}
          step={1}
          value={props.live ?? watched ?? 0}
          onChange={(e) => props.onStep(Number(e.target.value))}
          onKeyDown={(e) => {
            const by = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
            const next = by && run?.checkpoints[run.checkpoints.indexOf(watched ?? -1) + by];
            if (!by) return;
            e.preventDefault();
            if (next !== undefined) props.onStep(next);
          }}
        />
      </div>
      <span className="at">{props.live !== null ? `Step ${whole(props.live)}` : watched === null ? props.none : `Checkpoint ${whole(watched)}`}</span>
      {run?.status === "running" && (
        <button aria-pressed={props.following} title="Watch one of the worlds that it learns in right now" onClick={props.onFollow}>
          Live
        </button>
      )}
    </div>
  );
}

function Curves({ known, watched, onStep }: { known: Known[]; watched: number | null; onStep: (step: number) => void }) {
  if (!known.length) return <p className="note">Curves appear here while a Run trains.</p>;
  const end = Math.max(...known.map(({ detail, metrics }) => Math.max(Number(detail.config.steps ?? 1), metrics.steps.at(-1) ?? 0)));
  const groups = Object.keys(known[0]!.detail.world?.groups ?? {});
  const opponents = (group: string) => {
    const start = `${group}/score_against_`;
    const found = new Set(known.flatMap(({ metrics }) => Object.keys(metrics.series).filter((name) => name.startsWith(start))));
    return ["random", ...(known[0]!.detail.world?.scripted ?? [])].filter((who) => found.has(start + who));
  };
  // Teams of several groups win together, and then one curve is enough.
  const alike = (name: string, who: string) =>
    known.every(({ metrics }) => JSON.stringify(metrics.series[name]) === JSON.stringify(metrics.series[`${groups[0]}/score_against_${who}`]));
  const together = groups.length > 1 && groups.every((group) => opponents(group).length > 0 && opponents(group).every((who) => alike(`${group}/score_against_${who}`, who)));
  const wanted = [
    ...groups.flatMap((group, index) => [
      // Rivals always break even among themselves, so that curve would be flat.
      ...(opponents(group).length
        ? (together && index > 0 ? [] : opponents(group)).map((who) => [`${group}/score_against_${who}`, `Won against ${who === "random" ? "random play" : `the ${who}`} (1 is always)`])
        : [[`${group}/return`, "Return per episode, while exploring"]]),
      [`${group}/length`, "Episode length in ticks"],
      [`${group}/entropy`, "Entropy: how undecided it is"],
    ]),
    // Only if there were any, but then before the speed, because nothing is learned from them.
    ...(known.some(({ metrics }) => metrics.series.failed_worlds?.some((count) => (count ?? 0) > 0))
      ? [["failed_worlds", "⚠ Simulations that broke down, per update"]]
      : []),
    ["steps_per_second", "Steps per second"],
  ] as [string, string][];
  return (
    <div className="charts">
      {wanted.map(([name, title]) => {
        const lines: Line[] = known.map(({ detail, metrics }, i) => ({
          label: detail.name,
          color: SERIES[i]!,
          steps: metrics.steps,
          values: metrics.series[name] ?? [],
        }));
        const prefix = groups.length > 1 && name.includes("/") && !(together && name.includes("/score_against_")) ? `${name.split("/")[0]}: ` : "";
        return <Chart key={name} title={prefix + title} lines={lines} end={end} step={watched} zero onStep={onStep} />;
      })}
    </div>
  );
}

function Results(props: {
  known: Known[];
  selected: string | null;
  watched: number | null;
  onOpen: (run: string, step: number) => void;
  onReplay: (name: string) => void;
}) {
  const rows = props.known.flatMap(({ detail }) =>
    detail.evaluations.flatMap((evaluation) =>
      Object.entries(evaluation.returns)
        .filter(([, returns]) => returns.length)
        .map(([group, returns]) => ({ detail, evaluation, group, returns })),
    ),
  );
  const rated = props.known.filter(({ detail }) => detail.ratings);
  if (!rows.length && !rated.length)
    return <p className="note">Nothing is measured yet. Choose a Checkpoint on the timeline and evaluate it on the right.</p>;
  const rivals = rows.some(({ evaluation, group }) => evaluation.scores?.[group]);
  const won = (score: number | undefined) => (score === undefined ? "" : `${whole(100 * score)}%`);
  rows.sort((a, b) => b.evaluation.step - a.evaluation.step || a.detail.id.localeCompare(b.detail.id));
  return (
    <>
      {rows.length > 0 && <div className={rated.length > 0 ? "some" : undefined}><table>
      <thead>
        <tr>
          {["Run", "Checkpoint", "Agents", ...(rivals ? ["Opponent", "Won"] : []), "Average return", "All at random", "Spread", "Lowest", "Highest", "Agents measured", "Seed", "Actions", "Replays"].map((h) => (
            <th key={h}>{h}</th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map(({ detail, evaluation, group, returns }) => (
          <tr
            key={detail.id + evaluation.time + group}
            data-on={detail.id === props.selected && evaluation.step === props.watched}
            onClick={() => props.onOpen(detail.id, evaluation.step)}
          >
            <td>{detail.name}</td>
            <td>{whole(evaluation.step)}</td>
            <td>{group}</td>
            {rivals && <td>{evaluation.against || "itself"}</td>}
            {rivals && (
              <td>
                {evaluation.against
                  ? won(evaluation.scores?.[group] && mean(evaluation.scores[group]))
                  : Object.entries(evaluation.compared ?? {})
                      .filter(([way, found]) => way.startsWith("against ") && found[group]?.score !== undefined)
                      .map(([way, found]) => `${way.slice(8)} ${won(found[group]!.score)}`)
                      .join(", ")}
              </td>
            )}
            <td>
              <b>{mean(returns).toFixed(1)}</b>
            </td>
            <td>{evaluation.compared?.random?.[group]?.return.toFixed(1)}</td>
            <td>{spread(returns).toFixed(1)}</td>
            <td>{Math.min(...returns).toFixed(1)}</td>
            <td>{Math.max(...returns).toFixed(1)}</td>
            <td>
              {returns.length}
              {evaluation.failed_worlds > 0 && ` (⚠ ${evaluation.failed_worlds} worlds failed)`}
            </td>
            <td>{evaluation.seed}</td>
            <td>{evaluation.sample ? "sampled" : "most likely"}</td>
            <td>
              {detail.id === props.selected
                ? evaluation.replays.map((name, i) => (
                    <button key={name} aria-label={`Watch episode ${i + 1}`} onClick={(e) => (e.stopPropagation(), props.onReplay(name))}>
                      {i + 1}
                    </button>
                  ))
                : evaluation.replays.length}
            </td>
          </tr>
        ))}
      </tbody>
    </table></div>}
      {rated.length > 0 && <Strength known={rated} watched={props.watched} />}
    </>
  );
}

/** How strong the Checkpoints are, as ratings like those of chess players. */
function Strength({ known, watched }: { known: Known[]; watched: number | null }) {
  const lines: Line[] = known.map(({ detail }, i) => {
    const own = detail.ratings!.players.filter((p) => p.run === detail.id).sort((a, b) => a.step! - b.step!);
    return { label: detail.name, color: SERIES[i]!, steps: own.map((p) => p.step!), values: own.map((p) => p.rating) };
  });
  const end = Math.max(1, ...lines.flatMap((line) => line.steps));
  const first = known[0]!.detail;
  const players = [...first.ratings!.players].sort((a, b) => b.rating - a.rating);
  const top = Math.max(1, ...players.map((p) => p.rating));
  return (
    <div className="columns strength">
      <Chart title="Strength: 200 points more win three times out of four" lines={lines} end={end} step={watched} zero onStep={() => {}} />
      <div>
        <h2>
          Ratings in {first.name} ({first.ratings!.games} games for each pair)
        </h2>
        {players.map((p) => (
          <div className="meter" key={`${p.name}${p.run}`}>
            <span>{p.run === first.id ? `Checkpoint ${whole(p.step!)}` : p.name}</span>
            <i style={{ "--v": Math.max(0, p.rating / top) } as React.CSSProperties} />
            <output>{whole(p.rating)}</output>
          </div>
        ))}
      </div>
    </div>
  );
}

/** The recordings of a Run, the numbers of the frame that is shown, and what happened in it. */
function Watching(props: {
  run: Detail | undefined;
  replay: Replay | null;
  file: string | null;
  frame: React.RefObject<Frame | null>;
  body: number | null;
  onPick: (name: string) => void;
  onSeek: (tick: number) => void;
  onSelect: (entity: number) => void;
}) {
  const { run, replay, frame } = props;
  const shown = useShown(frame);
  // Where news is told in words, the rest would only hide it.
  const words = replay?.events.some(({ text }) => text);
  const events = (replay?.events ?? []).filter(({ text, small }) => !small && (!words || text)).slice(0, 500);
  return (
    <div className="columns">
      <div>
        <h2>Recordings</h2>
        {run?.replays.map((r) => (
          <button key={r.name} className="row" aria-pressed={r.name === props.file} onClick={() => props.onPick(r.name)}>
            <span>{r.label === "sample" ? "Sample" : `Evaluation episode ${r.world + 1}`}</span>
            <small>{whole(r.step)}</small>
          </button>
        ))}
        {!run?.replays.length && <p className="note">No recordings yet.</p>}
      </div>
      <div>
        <h2>Values</h2>
        {replay &&
          shown &&
          shown.kind.length <= 12 &&
          [...shown.kind].flatMap((kind, i) =>
            (replay.scene.kinds[kind]?.values ?? []).map(([name, low, high], v) => {
              const value = shown.values[i * replay.width + v] ?? 0;
              const part = Math.max(0, Math.min(1, (value - low) / (high - low)));
              return (
                <div className="meter" key={`${shown.entity[i]}-${name}`}>
                  <span>
                    {replay.scene.kinds[kind]!.name} {name}
                  </span>
                  <i style={{ "--v": part } as React.CSSProperties} />
                  <output>{value.toFixed(2)}</output>
                </div>
              );
            }),
          )}
      </div>
      <div>
        <h2>Events</h2>
        {events.map((event, i) => (
          <button key={i} className="row" onClick={() => props.onSeek(event.tick)}>
            <span>
              {event.text || event.name}
            </span>
            <small>{event.tick}</small>
          </button>
        ))}
        {replay && !!shown && shown.kind.length > 12 && <Sides {...{ replay }} frame={shown} selected={props.body} onSelect={props.onSelect} />}
        {replay && !replay.events.length && <p className="note">This world reports no events.</p>}
      </div>
    </div>
  );
}

/** The frame that is shown, eight times a second. */
function useShown(frame: React.RefObject<Frame | null>): Frame | null {
  const [, turn] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => turn((n) => n + 1), 125);
    return () => clearInterval(timer);
  }, []);
  return frame.current;
}

function LiveAbout({ frame, body, ...rest }: { replay: Replay; frame: React.RefObject<Frame | null>; body: number; stay: boolean; onStay: (stay: boolean) => void; onSelect: (entity: number) => void; onFamily: () => void; onClose: () => void }) {
  return <About frame={useShown(frame)} entity={body} {...rest} />;
}

function LiveHistory({ frame, ...rest }: { replay: Replay; frame: React.RefObject<Frame | null>; body: number | null; over: View; onOver: (over: View | null) => void; onSelect: (entity: number) => void }) {
  return <History frame={useShown(frame)} {...rest} />;
}

/** The lower panel while a world goes on live. */
function LivePanel(props: {
  session: Session;
  frame: React.RefObject<Frame | null>;
  power: Power | null;
  size: number;
  body: number | null;
  onHold: (power: Power | null) => void;
  onSize: (size: number) => void;
  onUse: (power: Power) => void;
  onSelect: (entity: number) => void;
  onAges: () => void;
}) {
  const shown = useShown(props.frame);
  const replay = props.session.replay!;
  return (
    <div className="columns live">
      <div>
        <h2>Powers</h2>
        <Tools session={props.session} frame={shown} held={props.power?.name ?? null} size={props.size} onHold={props.onHold} onSize={props.onSize} onUse={props.onUse} />
      </div>
      <div>
        <h2>
          Who is there
          {hasAges(replay.scene) && (
            <button title="How large they were until now (H)" onClick={props.onAges}>
              Over time
            </button>
          )}
        </h2>
        <Sides replay={replay} frame={shown} selected={props.body} onSelect={props.onSelect} />
      </div>
      <div>
        <h2>What happened</h2>
        <Chronicle replay={replay} frame={shown} onSelect={props.onSelect} />
      </div>
    </div>
  );
}

/** What a world is made of. With a preview also what is wrong with it. */
function World({ world, preview, weights }: { world: Detail["world"] | undefined; preview?: Preview | null; weights?: Config }) {
  const groups = Object.entries(world?.groups ?? {});
  const troubles = preview?.problems.length ? (
    <div className="problems" role="alert">
      <h2>{preview.problems.length === 1 ? "1 problem" : `${preview.problems.length} problems`}</h2>
      {preview.problems.map((p) => (
        <p key={p.where + p.message}>
          <b>⚠ {[p.tick !== null && `tick ${p.tick}`, p.where].filter(Boolean).join(", ")}</b> {p.message}
          {p.fix && <small> Likely fix: {p.fix}</small>}
        </p>
      ))}
    </div>
  ) : null;
  if (!groups.length)
    return troubles ?? <p className="note">What agents see, do and are rewarded for appears here once {preview === undefined ? "a Run has started" : "the world was played"}.</p>;
  const tables = groups.map(([name, group], i) => (
    <div className="columns" key={name}>
      <div>
        <h2>
          What {name} sees{group.slots > 1 && ` (${group.slots} per world)`}
        </h2>
        {Object.entries(group.observation).map(([part, { shape, meaning }]) => (
          <div className="kv" key={part}>
            <span>{part}</span>
            <span>
              {shape.length ? shape.join(" × ") : "1"} numbers{meaning && `: ${meaning}`}
            </span>
          </div>
        ))}
      </div>
      <div>
        <h2>What it can do</h2>
        {Object.entries(group.action).map(([part, { options, size, low, high }]) => (
          <div className="kv" key={part}>
            <span>{part}</span>
            <span>{options ? `one of ${options.length > 12 ? `${options.length}: ` : ""}${options.slice(0, 12).join(", ")}${options.length > 12 ? " and so on" : ""}` : `${size} numbers from ${low} to ${high}`}</span>
          </div>
        ))}
      </div>
      <div>
        <h2>What is rewarded</h2>
        {group.reward_terms.map((term) => (
          <div className="kv" key={term}>
            <span>{term}</span>
            <span>
              {preview ? `${preview.earned?.[name]?.[term]?.toFixed(1) ?? "0.0"} in this episode` : `counts ${String(weights?.[term] ?? 1)}×`}
            </span>
          </div>
        ))}
        {i === 0 && preview?.player?.misfit && <p className="note">The trained policy does not fit any more: {preview.player.misfit}.</p>}
        {i === 0 && preview?.checked && !preview.problems.length && (
          <p className="note">✓ No problems found{preview.endings ? ` in ${preview.endings} finished episodes` : ", but no episode ended while checking"}.</p>
        )}
      </div>
    </div>
  ));
  return (
    <>
      {troubles}
      {tables}
    </>
  );
}

function NewWorld(props: { templates: Record<string, string>; busy: boolean; trouble: string | null; onAssist: () => void; onCreate: (name: string, template: string) => void; onClose: () => void }) {
  const names = Object.keys(props.templates);
  const [form, setForm] = useState({ name: "", template: names[0] ?? "" });
  return (
    <Dialog label="New world" onClose={props.onClose}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          props.onCreate(form.name, form.template);
        }}
      >
        <h2>New world</h2>
        <label className="setting">
          <span>name</span>
          <input autoFocus required pattern="[a-z][a-z0-9_]*" title="Small letters, digits and _, starting with a letter" placeholder="my_world" value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
        </label>
        <label className="setting">
          <span>start from</span>
          <select value={form.template} onChange={(e) => setForm({ ...form, template: e.target.value })}>
            {names.map((name) => (
              <option key={name}>{name}</option>
            ))}
          </select>
        </label>
        <p className="note">{props.templates[form.template]}. It runs and trains right away, and its code is yours to change.</p>
        {props.trouble && <p className="note">⚠ {props.trouble}</p>}
        <div className="action">
          <button className="primary" disabled={props.busy}>
            Make it
          </button>
          <button type="button" onClick={props.onAssist}>
            Use an AI assistant
          </button>
          <button type="button" onClick={props.onClose}>
            Cancel
          </button>
        </div>
      </form>
    </Dialog>
  );
}

function Build(props: {
  worlds: Record<string, World>;
  preview: Preview | null;
  onNew: () => void;
  /** What the world shows, once it has played. */
  scene: Scene | undefined;
  onWorld: (world: World) => void;
  onTrouble: (text: string) => void;
  draft: { preset: string; name: string; seed: number; changes: Flat };
  setDraft: (draft: { preset: string; name: string; seed: number; changes: Flat }) => void;
  busy: boolean;
  /** With several values in `vary`, it is an experiment with `seeds` Runs of each. */
  onStart: (vary: Record<string, Json[]>, single: Flat, seeds: number) => void;
}) {
  const { worlds, preview, draft, setDraft } = props;
  const world = worlds[draft.preset];
  const limits = preview?.limits;
  const refused = Object.entries(draft.changes).some(([name, value]) => wrong(name, value, limits));
  // While its code has a mistake, a world cannot say what its settings and rewards are.
  const known = useRef<Record<string, Preview>>({});
  if (preview?.defaults && preview.world) known.current[draft.preset] = preview;
  const about = known.current[draft.preset];
  const original = useMemo(() => {
    const weights: Flat = {};
    for (const group of Object.values(about?.world?.groups ?? {}))
      for (const term of group.reward_terms) weights[`reward_weights.${term}`] = 1;
    const own = flatten({ environment: { settings: about?.defaults ?? {} } });
    const { "environment.name": _, ...saved } = flatten(world?.config ?? {});
    return { ...weights, ...saved, ...own };
  }, [world, about]);
  const [seeds, setSeeds] = useState(1);
  const { vary, single } = split(original, draft.changes);
  const count = Object.values(vary).reduce((product, values) => product * values.length, 1) * seeds;
  const many = Object.keys(vary).length > 0;
  return (
    <form
      className="panel right"
      aria-label="New Run"
      onSubmit={(e) => {
        e.preventDefault();
        props.onStart(vary, single, seeds);
      }}
    >
      <div className="action">
        <button className="primary" disabled={props.busy || !world || !!world.error || refused}>
          {many ? `Try all, ${count} Runs` : "Start Run"}
        </button>
        <button type="button" onClick={props.onNew}>
          New world
        </button>
      </div>
      <section>
        <h2>New Run{draft.preset && ` in ${draft.preset}`}</h2>
        <label className="setting">
          <span>name</span>
          <input value={draft.name} placeholder={draft.preset} onChange={(e) => setDraft({ ...draft, name: e.target.value })} />
        </label>
        {many ? (
          <label className="setting changed">
            <span>seeds for each</span>
            <input type="number" min={1} max={20} value={seeds} onChange={(e) => setSeeds(Math.min(20, Math.max(1, Math.trunc(e.target.valueAsNumber || 1))))} />
          </label>
        ) : (
        <label className="setting">
          <span>seed</span>
          <input type="number" min={0} value={draft.seed} onChange={(e) => setDraft({ ...draft, seed: Math.max(0, Math.trunc(e.target.valueAsNumber || 0)) })} />
        </label>
        )}
      </section>
      {draft.preset && !world && <p className="note">The folder of {draft.preset} is not here. Its Runs can still be watched.</p>}
      {world?.error && <p className="note">⚠ {world.error}</p>}
      {world?.folder && (
        <p className="note path" title={world.folder}>
          Edit <span>{world.folder}</span>
          {" and it plays again here when you save."}
        </p>
      )}
      {world && !many && <p className="note">Type several values, such as 0.001, 0.0003, to try them all and see which works best.</p>}
      {world?.folder && props.scene && <Looks name={draft.preset} world={world} scene={props.scene} onWorld={props.onWorld} onTrouble={props.onTrouble} />}
      {world && <Settings several original={original} limits={limits} changes={draft.changes} onChange={(changes) => setDraft({ ...draft, changes })} />}
    </form>
  );
}

function Inspector(props: {
  /** Seconds of simulated time in a tick. */
  tick?: number;
  /** How many decisions were learned from. */
  steps?: number;
  run: Detail | undefined;
  mode: Mode;
  watched: number | null;
  config: Flat;
  changes: Flat;
  setChanges: (changes: Flat) => void;
  busy: boolean;
  evaluating: boolean;
  onFork: () => void;
  onStop: () => void;
  onResume: (() => void) | undefined;
  onEvaluate: (body: { episodes: number; seed: number; record: number; against: string }) => void;
  /** Rate all Checkpoints, if this is a game of one against one. */
  onRate: () => void;
  /** Other Runs of the same world, whose agents can be opponents. */
  others: Entry[];
}) {
  const { run, watched } = props;
  const [form, setForm] = useState({ episodes: 100, seed: 0, record: 3, against: "" });
  if (!run) return <aside className="panel right" aria-label="Inspector" />;
  const count = Object.keys(props.changes).length;
  const error = run.events.at(-1)?.error;
  const rivals = Object.values(run.world?.groups ?? {}).filter((group) => group.rivals);
  const opponents: [string, string][] = [
    ["", "itself"],
    ["random", "random play"],
    ...(run.world?.scripted ?? []).map((name): [string, string] => [name, `the ${name}`]),
    ...run.checkpoints.map((step): [string, string] => [`${run.id}@${step}`, `Checkpoint ${whole(step)}`]),
    ...props.others.map((other): [string, string] => [`${other.id}@${other.step}`, `${other.name} at ${whole(other.step)}`]),
  ];
  const against = opponents.some(([value]) => value === form.against) ? form.against : "";
  return (
    <aside className="panel right" aria-label="Inspector">
      {props.mode === "Evaluate" ? (
        <form
          onSubmit={(e) => {
            e.preventDefault();
            props.onEvaluate({ ...form, against });
          }}
        >
          <div className="action">
            <button className="primary" disabled={props.busy || props.evaluating || watched === null}>
              {props.evaluating ? "Evaluating" : "Evaluate this Checkpoint"}
            </button>
            {(run.world?.sides ?? Math.max(0, ...rivals.map((group) => group.slots))) === 2 && (
              <button type="button" disabled={props.busy || props.evaluating || watched === null} title="Checkpoints from the whole Run play each other and everybody else" onClick={props.onRate}>
                Rate all
              </button>
            )}
          </div>
          <h2>Evaluation</h2>
          {rivals.length > 0 && (
            <label className="setting">
              <span>opponent</span>
              <select value={against} onChange={(e) => setForm({ ...form, against: e.target.value })}>
                {opponents.map(([value, label]) => (
                  <option key={value} value={value}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
          )}
          {(["episodes", "seed", "record"] as const).map((name) => (
            <label className="setting" key={name}>
              <span>{name === "record" ? "episodes to record" : name}</span>
              <input
                type="number"
                min={name === "episodes" ? 1 : 0}
                max={name === "record" ? 100 : 10000}
                value={form[name]}
                onChange={(e) => setForm({ ...form, [name]: Math.trunc(e.target.valueAsNumber || 0) })}
              />
            </label>
          ))}
          <p className="note">With the same seed, every Checkpoint and every Fork meets the same starts. None of them were used in training.</p>
        </form>
      ) : (
        <div className="action">
          <button className="primary" disabled={props.busy || watched === null} onClick={props.onFork}>
            {count ? `Fork with ${count} change${count > 1 ? "s" : ""}` : "Fork from here"}
          </button>
          {run.status === "running" && (
            <button disabled={props.busy} onClick={props.onStop}>
              Stop
            </button>
          )}
          {props.onResume && (
            <button disabled={props.busy} onClick={props.onResume}>
              Resume
            </button>
          )}
          {count > 0 && <button onClick={() => props.setChanges({})}>Undo changes</button>}
        </div>
      )}
      <section>
        <h2>Run</h2>
        {[
          ["status", run.status],
          ["world", run.world?.name ?? "starting"],
          ...(run.code === "changed" ? [["rules", "edited since. A Fork learns the new ones"]] : []),
          ["seed", String(run.seed)],
          ["started", new Date(run.created).toLocaleString()],
          ...(props.tick && props.steps ? [["practice", `${practice(props.steps, props.tick)}, all agents together`]] : []),
          ...(run.parent ? [["forked from", `step ${whole(run.parent.step)}`]] : []),
        ].map(([name, value]) => (
          <div className="kv" key={name}>
            <span>{name}</span>
            <span>{value}</span>
          </div>
        ))}
        {error && (
          <div className="problems" role="alert">
            <p>
              <b>⚠ It stopped:</b> {error.trim().split("\n").at(-1)!.replace(/^[\w.]+(Error|Exception|Config): /, "")}
            </p>
            <details>
              <summary>Where in the code</summary>
              <pre>{error}</pre>
            </details>
          </div>
        )}
      </section>
      {props.mode !== "Evaluate" && <Settings original={props.config} limits={run.world?.limits} changes={props.changes} onChange={props.setChanges} />}
    </aside>
  );
}
