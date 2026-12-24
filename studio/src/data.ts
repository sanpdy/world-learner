/** What the server knows, kept up to date while the Studio is open. */

import { useCallback, useEffect, useRef, useState } from "react";
import { bytes, get, post, type Config, type Detail, type Entry, type Job, type Metrics, type Preview } from "./api";
import { readReplay, type Replay } from "./replay";

const PAUSE = 1000;

export interface Known {
  detail: Detail;
  metrics: Metrics;
}

/** Runs and jobs, asked for once a second, and the details of the Runs in `wanted`.
 * Those are read again when `place` changes, because the world of a Run may have been edited. */
export function useServer(wanted: string[], place: string) {
  const [runs, setRuns] = useState<Entry[] | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [known, setKnown] = useState<Record<string, Known>>({});
  const [lost, setLost] = useState<string | null>(null);
  const seen = useRef<Record<string, string>>({});
  const wantedNow = useRef(wanted);
  wantedNow.current = wanted;

  const refresh = useCallback(async () => {
    try {
      const listing = await get<{ runs: Entry[]; jobs: Job[] }>("/runs");
      keep(setRuns, listing.runs);
      keep(setJobs, listing.jobs);
      await Promise.all(
        wantedNow.current.map(async (id) => {
          const entry = listing.runs.find((run) => run.id === id);
          if (!entry) return;
          // A Run that is over changes only when a job for it ends.
          const mark = JSON.stringify([entry, listing.jobs.filter((job) => job.run === id)]);
          if (entry.status !== "running" && seen.current[id] === mark) return;
          const [detail, metrics] = await Promise.all([
            get<Detail>(`/runs/${id}`),
            get<Metrics>(`/runs/${id}/metrics`),
          ]);
          seen.current[id] = mark;
          setKnown((before) =>
            JSON.stringify(before[id]) === JSON.stringify({ detail, metrics })
              ? before
              : { ...before, [id]: { detail, metrics } },
          );
        }),
      );
      setLost(null);
    } catch (error) {
      setLost(error instanceof TypeError ? "The Studio server is not answering" : (error as Error).message);
    }
  }, []);

  useEffect(() => {
    let timer = 0;
    let over = false;
    const turn = async () => {
      if (!document.hidden) await refresh();
      if (!over) timer = window.setTimeout(turn, PAUSE);
    };
    void turn();
    return () => {
      over = true;
      clearTimeout(timer);
    };
  }, [refresh]);

  const names = wanted.join();
  useEffect(() => {
    seen.current = {};
    void refresh();
  }, [names, place, refresh]);
  return { runs, jobs, known, lost, refresh };
}

/** Set a state only if the value is different, so that nothing is drawn again without a reason. */
function keep<T>(set: (change: (before: T) => T) => void, value: NonNullable<T>) {
  set((before) => (JSON.stringify(before) === JSON.stringify(value) ? before : value));
}

const loaded = new Map<string, Replay>();

/** A replay by its address. The one before stays until the next is ready. */
export function useReplay(path: string | null) {
  const [state, setState] = useState<{ replay: Replay | null; error: string | null }>({ replay: null, error: null });
  useEffect(() => {
    if (!path) {
      setState({ replay: null, error: null });
      return;
    }
    let over = false;
    const load = async () => {
      const replay = loaded.get(path) ?? (await readReplay(await bytes(path)));
      loaded.delete(path); // to the end, so that the oldest is dropped first
      loaded.set(path, replay);
      if (loaded.size > 30) loaded.delete(loaded.keys().next().value!);
      if (!over) setState({ replay, error: null });
    };
    load().catch((error: Error) => !over && setState({ replay: null, error: error.message }));
    return () => {
      over = true;
    };
  }, [path]);
  return state;
}

/** How a world plays with these settings, asked for again and again while it is on the screen. */
export function usePreview(world: string | null, settings: Config): Preview | null {
  const [state, setState] = useState<{ world: string; preview: Preview } | null>(null);
  const wanted = JSON.stringify(settings);
  useEffect(() => {
    if (!world) return;
    let timer = 0;
    let over = false;
    const turn = async () => {
      if (!document.hidden) {
        try {
          const preview = await post<Preview>(`/worlds/${world}/preview`, { settings: JSON.parse(wanted) as Config });
          if (over) return;
          // While there is a mistake, the last episode that worked stays on the screen.
          keep(setState, { world, preview });
        } catch {
          // The list of Runs is asked for as well, and says that the server is gone.
        }
      }
      if (!over) timer = window.setTimeout(turn, 300);
    };
    void turn();
    return () => {
      over = true;
      clearTimeout(timer);
    };
  }, [world, wanted]);
  return state?.world === world ? state.preview : null;
}
