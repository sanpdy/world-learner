/** Choosing 3D models for what a world shows, without touching its code. */

import { useRef, useState } from "react";
import { get, post, upload, type Look, type World } from "./api";
import { mapped } from "./models";
import type { Scene } from "./replay";

const PLAIN: Look = { model: "", scale: 1, turn: 0, up: 0 };
const FINE = [
  ["scale", "size", 0.05, 0.001],
  ["turn", "turn", 15, -360],
  ["up", "raise", 0.05, -1000],
] as const;

export function Looks({ name, world, scene, onWorld, onTrouble }: { name: string; world: World; scene: Scene; onWorld: (world: World) => void; onTrouble: (text: string) => void }) {
  const file = useRef<HTMLInputElement>(null);
  const [adding, setAdding] = useState(false);
  const models = Object.keys(world.models ?? {}).sort();
  const wardrobe = { world: name, models: world.models ?? {}, looks: {} };
  const byName = (thing: string) => ({ name: thing, own: mapped(thing, [1, 1], wardrobe).map((one) => one.name).join(", "), plain: "picture" });
  const shown = scene.layers?.length
    ? [
        ...scene.kinds.filter((kind) => kind.pictures?.length).map((kind) => byName(kind.name)),
        ...scene.layers.filter(({ look }) => look === "things" || look === "effects").flatMap(({ tiles }) => tiles.filter(([, , , drawn]) => drawn.length).map(([tile]) => byName(tile))),
      ]
    : scene.kinds.filter((kind) => !kind.model?.[1] || world.looks?.[kind.name]).map((kind) => ({ name: kind.name, own: kind.model && models.includes(kind.model[0]) ? kind.model[0] : "", plain: "shapes" }));
  if (!shown.length) return null;
  const wear = (kind: string, look: Look | null) =>
    void post<World>(`/worlds/${name}/looks`, { kind, look: look && { ...look } }).then(onWorld, (error: Error) => onTrouble(error.message));
  const add = async (files: FileList | null) => {
    setAdding(true);
    try {
      for (const one of files ?? []) await upload(`/models/${encodeURIComponent(one.name)}`, one);
      onWorld((await get<{ worlds: Record<string, World> }>("/worlds")).worlds[name]!);
    } catch (error) {
      onTrouble((error as Error).message);
    }
    setAdding(false);
    if (file.current) file.current.value = "";
  };
  return (
    <details className="looks" open={shown.length <= 8}>
      <summary>Looks</summary>
      {shown.map((kind) => {
        const chosen = world.looks?.[kind.name];
        const { own, plain } = kind;
        return (
          <div key={kind.name}>
            <label className={`setting${chosen ? " changed" : ""}`}>
              <span>{kind.name.replaceAll("_", " ")}</span>
              <select
                aria-label={`look of ${kind.name}`}
                value={chosen ? chosen.model || "-" : ""}
                onChange={({ target: { value } }) => wear(kind.name, value ? { ...(chosen ?? PLAIN), model: value === "-" ? "" : value } : null)}
              >
                <option value="">{own ? `${own} (default)` : plain}</option>
                {own && <option value="-">{plain}</option>}
                {!own && chosen && !chosen.model && <option value="-">{plain}, always</option>}
                {models.map((model) => (
                  <option key={model}>{model}</option>
                ))}
                {chosen?.model && !models.includes(chosen.model) && <option value={chosen.model}>{chosen.model} (missing)</option>}
              </select>
            </label>
            {chosen?.model && (
              <div className="fine">
                {FINE.map(([field, title, step, min]) => (
                  <label key={field}>
                    {title}
                    <input
                      key={chosen[field]}
                      type="number"
                      aria-label={`${title} of ${kind.name}`}
                      {...{ step, min }}
                      defaultValue={chosen[field]}
                      onBlur={({ target }) => Number.isFinite(target.valueAsNumber) && target.valueAsNumber !== chosen[field] && wear(kind.name, { ...chosen, [field]: target.valueAsNumber })}
                      onKeyDown={(e) => {
                        if (e.key !== "Enter") return;
                        e.preventDefault(); // or it would start a Run
                        e.currentTarget.blur();
                      }}
                    />
                  </label>
                ))}
              </div>
            )}
          </div>
        );
      })}
      <div className="action">
        <button type="button" disabled={adding} onClick={() => file.current?.click()}>
          {adding ? "Adding" : "Add models"}
        </button>
        <input ref={file} type="file" accept=".glb" multiple hidden aria-label="GLB files" onChange={(e) => void add(e.target.files)} />
      </div>
      <p className="note">{models.length ? "Only looks change, never the rules. Models stay on this computer." : "Add 3D models as GLB files. They stay on this computer."}</p>
    </details>
  );
}
