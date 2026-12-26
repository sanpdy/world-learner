/** 3D models from the folder of the person who watches, drawn in place of the plain shapes. */

import * as T from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { clone } from "three/addons/utils/SkeletonUtils.js";
import { bytes, type Look } from "./api";
import type { Frame, Kind, Scene } from "./replay";

/** What the kinds of a world can wear. */
export interface Wardrobe {
  world: string;
  /** All models by name, with something that changes when the file does. */
  models: Record<string, string>;
  looks: Record<string, Look>;
}

const COVERED = "-";
/** Materials with such a name take the color of whoever they belong to. */
const SIDE = /^side/i;
/** Materials with such a name shine in the dark: windows, lanterns and flames. */
const GLOW = /^glow/i;
/** Poses of a clip that are worked out in advance. */
const POSES = 32;
/** Clips of a model that are read, besides walking and standing. */
const ACTS = 24;
/** With skins there is a copy for each body, and more than this would be slow. */
const COPIES = 150;
/** Files have y up and look along z. Worlds have z up and look along x. */
const AXES = new T.Matrix4().set(0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1);

interface Clip {
  seconds: number;
  /** A matrix for each node, for each pose. */
  poses: Float32Array;
  /** How far the model gets in one round, judged by its feet. */
  stride: number;
}

interface Piece {
  node: number;
  geometry: T.BufferGeometry;
  material: T.Material;
}

interface Model {
  names: string[];
  parents: number[];
  rest: Float32Array;
  pieces: Piece[];
  walk?: Clip;
  idle?: Clip;
  /** Other clips by name, such as fight. They play while somebody does what they are called. */
  acts: Map<string, Clip>;
  low: T.Vector3;
  high: T.Vector3;
  /** Only for models with a skin, which are drawn one by one. */
  skinned?: { root: T.Object3D; walk?: T.AnimationClip; idle?: T.AnimationClip; acts: Map<string, T.AnimationClip> };
}

const loaded = new Map<string, Promise<Model>>();

function load(world: string, name: string, version: string): Promise<Model> {
  const key = `/worlds/${world}/models/${encodeURIComponent(name)}?${version}`;
  let found = loaded.get(key);
  if (!found) {
    found = bytes(key).then(read);
    loaded.set(key, found);
    if (loaded.size > 80) loaded.delete(loaded.keys().next().value!);
  }
  return found;
}

async function read(file: ArrayBuffer): Promise<Model> {
  const { scene, animations } = await new GLTFLoader().parseAsync(file, "");
  const root = new T.Group().add(scene);
  root.applyMatrix4(AXES);
  root.updateMatrixWorld(true);
  const box = new T.Box3().setFromObject(root, true);
  const clip = (pattern: RegExp) => animations.find(({ name }) => pattern.test(name));
  const walk = clip(/walk/i) ?? clip(/run|move|gallop|fly|swim/i);
  const idle = clip(/idle|stand|rest/i) ?? animations.find((one) => one !== walk);
  const nodes: T.Object3D[] = [];
  let skin = false;
  root.traverse((node) => {
    nodes.push(node);
    skin ||= (node as T.SkinnedMesh).isSkinnedMesh;
  });
  const parents = nodes.map((node) => nodes.indexOf(node.parent!));
  const model: Model = { names: nodes.map(({ name }) => name), parents, rest: matrices(nodes), pieces: [], acts: new Map(), low: box.min, high: box.max };
  const others = animations.filter((one) => one !== walk && one !== idle).slice(0, ACTS);
  if (skin) {
    model.skinned = { root, walk, idle, acts: new Map(others.map((one) => [one.name.toLowerCase(), one])) };
    return model;
  }
  nodes.forEach((node, i) => {
    const mesh = node as T.Mesh;
    if (!mesh.isMesh) return;
    // Several materials are several groups of one geometry, and instances can only have one.
    const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    materials.forEach((material) => model.pieces.push({ node: i, geometry: mesh.geometry, material }));
  });
  const mixer = new T.AnimationMixer(root);
  const sample = (clip: T.AnimationClip): Clip => {
    const action = mixer.clipAction(clip).play();
    const poses = new Float32Array(POSES * nodes.length * 16);
    for (let k = 0; k < POSES; k++) {
      mixer.setTime((clip.duration * k) / POSES);
      root.updateMatrixWorld(true);
      poses.set(matrices(nodes), k * nodes.length * 16);
    }
    action.stop();
    mixer.uncacheAction(clip);
    return { seconds: clip.duration, poses, stride: strideOf(model, poses) };
  };
  if (walk) model.walk = sample(walk);
  if (idle) model.idle = sample(idle);
  for (const one of others) model.acts.set(one.name.toLowerCase(), sample(one));
  return model;
}

function matrices(nodes: T.Object3D[]): Float32Array {
  const all = new Float32Array(nodes.length * 16);
  nodes.forEach((node, i) => node.matrixWorld.toArray(all, i * 16));
  return all;
}

/** A foot on the ground goes back as fast as the body goes forward, for half of each round. */
function strideOf(model: Model, poses: Float32Array): number {
  const high = model.high.z - model.low.z;
  const count = model.names.length;
  const point = new T.Vector3();
  let far = 0;
  for (const { node, geometry } of model.pieces) {
    const spots = geometry.getAttribute("position");
    const lowest = new T.Vector3(0, 0, Infinity);
    const own = new T.Vector3();
    M.fromArray(model.rest, node * 16);
    for (let i = 0; i < spots.count; i++) {
      point.fromBufferAttribute(spots, i).applyMatrix4(M);
      if (point.z < lowest.z) {
        lowest.copy(point);
        own.fromBufferAttribute(spots, i);
      }
    }
    if (lowest.z > model.low.z + 0.12 * high) continue;
    let [back, front] = [Infinity, -Infinity];
    for (let k = 0; k < POSES; k++) {
      const { x } = point.copy(own).applyMatrix4(M.fromArray(poses, (k * count + node) * 16));
      [back, front] = [Math.min(back, x), Math.max(front, x)];
    }
    far = Math.max(far, front - back);
  }
  return Math.max(2 * far, 0.25 * high);
}

/** How somebody has moved, for turning and for their steps. */
interface Motion {
  heading: number;
  /** Rounds of the walk so far. */
  walked: number;
  /** From 0, standing, to 1, walking. */
  going: number;
  /** What they do, what they did before, and how far they have changed over, from 0 to 1. */
  act: string;
  before: string;
  changed: number;
  seen: number;
}

/** A body at one moment. `x`, `y` is its speed along the ground, in metres a second. */
export interface Stance {
  entity: number;
  matrix: T.Matrix4;
  rotation: T.Quaternion;
  position: T.Vector3;
  x: number;
  y: number;
  /** The color of its side, if that is not the same for the whole kind. */
  tint?: T.Color | undefined;
  /** Colors all of it, such as somebody who is sick. */
  shade?: T.Color | undefined;
  /** What it is doing, which is played if the model has a clip with that name. */
  act?: string | undefined;
  /** Where it looks while it does not walk, in radians, if that is known. */
  toward?: number | undefined;
}

interface Dressed {
  model: Model;
  /** From the axes and size of the model to those of the body. */
  base: T.Matrix4;
  scale: number;
  /** One piece of a model, which only moves as its body does. */
  stiff: boolean;
  meshes: { mesh: T.InstancedMesh; node: number; side: boolean; glow: boolean }[];
  copies: Map<number, { root: T.Object3D; walk?: T.AnimationAction; idle?: T.AnimationAction; mixer: T.AnimationMixer; acts: Map<string, T.AnimationAction> }>;
  spare: Dressed["copies"] extends Map<number, infer Copy> ? Copy[] : never;
  used: number;
  color: string;
}

export class Models {
  readonly group = new T.Group();
  /** By the number of the kind. */
  private readonly worn = new Map<number, Dressed>();
  private readonly covered = new Set<number>();
  /** Kinds whose bodies say themselves where they look. */
  private readonly turning = new Set<number>();
  private readonly motions = new Map<number, Motion>();
  private time = 0;
  private passed = 0;
  private draws = 0;

  /** Load what the kinds of a scene wear. Until then, and if that fails, they keep their shapes. */
  static async dress(scene: Scene, colors: string[], room: number, wardrobe: Wardrobe, frames: Frame[], onTrouble: (text: string) => void): Promise<Models> {
    const models = new Models(scene.dimensions === 2 && scene.seen_from !== "above");
    const every = Math.ceil(frames.length / 60);
    for (let f = 0; f < frames.length; f += every)
      frames[f]!.kind.forEach((kind, i) => Math.abs(frames[f]!.rotation[i * 4 + 3]!) > 1e-3 && models.turning.add(kind));
    const wanted = scene.kinds.map((kind) => wornBy(kind, wardrobe));
    // A kind that others draw is hidden only if they are there.
    const claimed = new Map<string, Set<string>>();
    wanted.forEach((look) => look?.part && look.part !== COVERED && claimed.set(look.name, (claimed.get(look.name) ?? new Set()).add(look.part)));
    await Promise.all(
      wanted.map(async (look, index) => {
        if (!look) return;
        try {
          const model = await load(wardrobe.world, look.name, wardrobe.models[look.name]!);
          if (look.part === COVERED) models.covered.add(index);
          else models.put(index, scene.kinds[index]!, model, look, claimed.get(look.name) ?? new Set(), colors[index]!, room);
        } catch (error) {
          onTrouble(`${look.name}: ${(error as Error).message}`);
        }
      }),
    );
    return models;
  }

  /** Load models for other things than the kinds of a scene. Each has the number of its place here. */
  static async wear(all: Worn[], wardrobe: Wardrobe, onTrouble: (text: string) => void): Promise<Models> {
    const models = new Models(false);
    await Promise.all(
      all.map(async (look, index) => {
        try {
          models.put(index, null, await load(wardrobe.world, look.name, wardrobe.models[look.name]!), look, new Set(), "#ffffff", 64);
        } catch (error) {
          onTrouble(`${look.name}: ${(error as Error).message}`);
        }
      }),
    );
    return models;
  }

  private constructor(private readonly sideways: boolean) {}

  /** Whether a model has the color of an owner, and whether it fills a square. */
  about(kind: number): { owned: boolean; square: boolean } {
    const dressed = this.worn.get(kind);
    if (!dressed) return { owned: false, square: false };
    const { low, high } = dressed.model;
    const [x, y] = [high.x - low.x, high.y - low.y];
    return { owned: dressed.meshes.some(({ side }) => side), square: Math.abs(x - 1) < 0.03 && Math.abs(y - 1) < 0.03 };
  }

  /** Where a model has an empty node with this name, seen from where the model stands. */
  spots(kind: number, name: string): T.Vector3[] {
    const dressed = this.worn.get(kind);
    if (!dressed) return [];
    const { names, rest } = dressed.model;
    return names.flatMap((own, i) => (own.toLowerCase().startsWith(name) ? [new T.Vector3().setFromMatrixPosition(M.fromArray(rest, i * 16)).applyMatrix4(dressed.base)] : []));
  }

  /** Whether a part of a model shines in the dark. */
  glows(kind: number): boolean {
    return !!this.worn.get(kind)?.meshes.some(({ glow }) => glow);
  }

  /** Whether a model has a clip for something that is done. */
  can(kind: number, act: string): boolean {
    const model = this.worn.get(kind)?.model;
    return !!(model?.acts.has(act) || model?.skinned?.acts.has(act));
  }

  /** Let everything shine that does so in the dark, from 0 to 1. */
  dim(dark: number) {
    for (const { meshes } of this.worn.values()) for (const { mesh, glow } of meshes) if (glow) (mesh.material as T.MeshStandardMaterial).emissiveIntensity = 1.35 * dark;
  }

  has(kind: number): boolean {
    return this.worn.has(kind) || this.covered.has(kind);
  }

  private put(index: number, kind: Kind | null, model: Model, look: Worn, claimed: Set<string>, color: string, room: number) {
    const size = model.high.z - model.low.z;
    const [low, high] = kind ? extent(kind) : [0, look.fit![1]];
    let scale = look.exact || (high > low && size > 0 ? ((high - low) / size) * look.scale : look.scale);
    if (look.fit) scale = Math.min(scale, (look.fit[0] / Math.max(model.high.x - model.low.x, model.high.y - model.low.y)) * look.scale);
    // As high as the shapes, it stands where they do.
    const floor = look.exact || high <= low ? 0 : low - model.low.z * scale;
    const base = new T.Matrix4()
      .makeTranslation(look.at[0]!, look.at[1]!, look.at[2]! + floor)
      .multiply(M.makeRotationZ(look.turn))
      .multiply(M2.makeScale(scale, scale, scale));
    const dressed: Dressed = { model, base, scale, stiff: !!look.part, meshes: [], copies: new Map(), spare: [], used: 0, color };
    this.worn.set(index, dressed);
    if (model.skinned) return;
    const within = pieceOf(model, look.part, claimed);
    for (const { node, geometry, material } of model.pieces) {
      if (!within[node]) continue;
      const mesh = new T.InstancedMesh(geometry, tinted(material, color), room);
      mesh.castShadow = !material.transparent; // such as water
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      mesh.count = 0;
      dressed.meshes.push({ mesh, node, side: SIDE.test(material.name), glow: GLOW.test(material.name) });
      this.group.add(mesh);
    }
  }

  /** Begin a new picture. `time` is in seconds of the world. */
  begin(time: number) {
    const passed = time - this.time;
    // After a jump, everybody just stands where they are.
    this.passed = passed >= 0 && passed < 1 ? passed : 0;
    this.time = time;
    this.draws++;
    for (const dressed of this.worn.values()) dressed.used = 0;
  }

  /** Draw a body. Returns whether a model does that. */
  add(kind: number, body: Stance): boolean {
    if (this.covered.has(kind)) return true;
    const dressed = this.worn.get(kind);
    if (!dressed) return false;
    const { model } = dressed;
    const moves = !dressed.stiff && !!(model.walk ?? model.skinned?.walk);
    let motion: Motion | undefined;
    M.copy(body.matrix);
    if (moves || (model.idle && !dressed.stiff) || model.skinned) {
      motion = this.motion(body, moves ? (model.walk?.stride ?? (model.high.z - model.low.z) * 0.9) * dressed.scale : 1);
      if (Math.abs(body.rotation.z) > 1e-3) this.turning.add(kind);
      if (moves && !this.turning.has(kind)) M.multiply(M2.makeRotationZ(motion.heading));
    }
    M.multiply(dressed.base);
    if (model.skinned) {
      this.puppet(dressed, body.entity, motion!);
      return true;
    }
    const i = dressed.used++;
    const count = model.names.length;
    const going = motion && model.walk ? motion.going : 0;
    // What to do with the whole body, from the least to the most important.
    const layers: [Clip, number, number][] = LAYERS;
    layers.length = 0;
    if (motion && going < 0.99) {
      const clip = (act: string) => model.acts.get(act) ?? model.idle;
      const [now, before] = [clip(motion.act), clip(motion.before)];
      const own = body.entity * 0.37;
      if (before && before !== now && motion.changed < 1) layers.push([before, this.time / before.seconds + own, 1]);
      if (now) layers.push([now, this.time / now.seconds + own, layers.length ? motion.changed : 1]);
    }
    if (going > 0.01) layers.push([model.walk!, motion!.walked, layers.length ? going : 1]);
    if (dressed.meshes[0] && i >= dressed.meshes[0].mesh.instanceMatrix.count) this.grow(dressed);
    for (const { mesh, node, side } of dressed.meshes) {
      if (!layers.length) M2.fromArray(model.rest as unknown as number[], node * 16);
      for (const [{ poses }, rounds, much] of layers) {
        // Between two poses, the pieces turn so little that their matrices can be mixed.
        const place = (((rounds % 1) + 1) % 1) * POSES;
        const pose = Math.floor(place) % POSES;
        const [a, b, part] = [(pose * count + node) * 16, (((pose + 1) % POSES) * count + node) * 16, place - Math.floor(place)];
        const to = M2.elements;
        for (let k = 0; k < 16; k++) {
          const step = poses[a + k]! + (poses[b + k]! - poses[a + k]!) * part;
          to[k] = much === 1 ? step : to[k]! + (step - to[k]!) * much;
        }
      }
      mesh.setMatrixAt(i, M2.premultiply(M));
      const own = side ? body.tint : undefined;
      if (body.shade) mesh.setColorAt(i, own ? SHADE.copy(own).multiply(body.shade) : body.shade);
      else if (own || mesh.instanceColor) mesh.setColorAt(i, own ?? WHITE);
    }
    return true;
  }

  end() {
    for (const { meshes, used, copies, spare } of this.worn.values()) {
      for (const { mesh } of meshes) {
        mesh.count = used;
        mesh.visible = used > 0;
        mesh.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      }
      for (const [entity, copy] of copies)
        if (this.motions.get(entity)?.seen !== this.draws) {
          copy.root.visible = false;
          copies.delete(entity);
          spare.push(copy);
        }
    }
    if (this.draws % 200 === 0) for (const [entity, { seen }] of this.motions) if (seen < this.draws - 200) this.motions.delete(entity);
  }

  dispose() {
    for (const { meshes, copies, spare } of this.worn.values()) {
      for (const { mesh } of meshes) {
        (mesh.material as T.Material).dispose(); // the geometry is kept for the next scene
        mesh.dispose();
      }
      for (const { mixer } of [...copies.values(), ...spare]) mixer.stopAllAction();
    }
  }

  /** Make room for twice as many. */
  private grow(dressed: Dressed) {
    for (const one of dressed.meshes) {
      const { mesh: old } = one;
      const mesh = new T.InstancedMesh(old.geometry, old.material, old.instanceMatrix.count * 2);
      mesh.instanceMatrix.array.set(old.instanceMatrix.array);
      if (old.instanceColor) {
        mesh.setColorAt(0, WHITE);
        mesh.instanceColor!.array.set(old.instanceColor.array);
      }
      mesh.castShadow = old.castShadow;
      mesh.receiveShadow = true;
      mesh.frustumCulled = false;
      this.group.remove(old);
      old.dispose();
      this.group.add(mesh);
      one.mesh = mesh;
    }
  }

  private motion(body: Stance, stride: number): Motion {
    const speed = Math.hypot(body.x, body.y);
    const moving = speed > 0.02 * stride;
    const way = this.sideways ? (body.x < 0 ? Math.PI : 0) : Math.atan2(body.y, body.x);
    let motion = this.motions.get(body.entity);
    if (!motion) {
      const heading = moving ? way : this.sideways ? 0 : body.entity * 2.4;
      this.motions.set(body.entity, (motion = { heading, walked: body.entity * 0.37, going: moving ? 1 : 0, act: body.act ?? "", before: "", changed: 1, seen: 0 }));
    }
    if (motion.act !== (body.act ?? "")) [motion.before, motion.act, motion.changed] = [motion.act, body.act ?? "", 0];
    motion.changed = this.passed ? Math.min(1, motion.changed + this.passed / 0.3) : 1;
    motion.seen = this.draws;
    motion.walked += (speed * this.passed) / stride;
    motion.going += ((moving ? 1 : 0) - motion.going) * (1 - Math.exp(-9 * this.passed));
    if (moving || body.toward !== undefined) {
      const to = moving ? way : body.toward!;
      const turn = Math.atan2(Math.sin(to - motion.heading), Math.cos(to - motion.heading));
      motion.heading += turn * (this.passed ? 1 - Math.exp(-11 * this.passed) : 1);
    }
    return motion;
  }

  /** Models with a skin bend, so each body has a copy of its own. */
  private puppet(dressed: Dressed, entity: number, motion: Motion) {
    const { root, walk, idle, acts } = dressed.model.skinned!;
    let copy = dressed.copies.get(entity);
    if (!copy) {
      copy = dressed.spare.pop();
      if (!copy) {
        if (dressed.copies.size >= COPIES) return;
        const made = clone(root);
        made.matrixAutoUpdate = false;
        made.traverse((node) => {
          const mesh = node as T.Mesh;
          if (!mesh.isMesh) return;
          mesh.castShadow = mesh.receiveShadow = true;
          mesh.frustumCulled = false;
          mesh.material = Array.isArray(mesh.material) ? mesh.material.map((one) => tinted(one, dressed.color)) : tinted(mesh.material, dressed.color);
        });
        const mixer = new T.AnimationMixer(made);
        const play = (clip?: T.AnimationClip) => clip && mixer.clipAction(clip).play();
        copy = { root: made, mixer, walk: play(walk), idle: play(idle), acts: new Map([...acts].map(([name, clip]) => [name, play(clip)!])) };
        this.group.add(made);
      }
      dressed.copies.set(entity, copy);
      copy.root.visible = true;
    }
    const still = walk ? 1 - motion.going : 1;
    const shares = new Map<T.AnimationAction | undefined, number>();
    const share = (act: string, much: number) => {
      const action = copy!.acts.get(act) ?? copy!.idle;
      shares.set(action, (shares.get(action) ?? 0) + much * still);
    };
    share(motion.act, motion.changed);
    share(motion.before, 1 - motion.changed);
    for (const action of [copy.idle, ...copy.acts.values()]) {
      action?.setEffectiveWeight(shares.get(action) ?? 0);
      if (action && action !== copy.idle) action.time = (this.time + entity * 0.37) % action.getClip().duration;
    }
    copy.walk?.setEffectiveWeight(idle ? motion.going : 1);
    if (copy.walk) copy.walk.time = (((motion.walked % 1) + 1) % 1) * walk!.duration;
    if (copy.idle) copy.idle.time = (this.time + entity * 0.37) % idle!.duration;
    copy.mixer.update(0);
    copy.root.matrix.multiplyMatrices(M, AXES);
    copy.root.matrixWorldNeedsUpdate = true;
  }
}

export interface Worn {
  name: string;
  part: string;
  scale: number;
  /** A scale that has nothing to do with the shapes, or 0. */
  exact: number;
  turn: number;
  at: number[];
  /** How wide and high it may be, for what has no shapes. */
  fit?: [number, number];
}

/** The models for something on a map: the chosen one, or those with its name, such as tree or
 * tree_pine. A kind with several looks can have a model for each, with its number: person_4. */
export function mapped(name: string, fit: [number, number], { models, looks }: Wardrobe, look = -1): Worn[] {
  const chosen = looks[name];
  const own = name.replaceAll(" ", "_");
  const names = chosen ? [chosen.model] : `${own}_${look}` in models ? [`${own}_${look}`] : own in models ? [own] : Object.keys(models).filter((one) => one.startsWith(`${own}_`) && !/_\d+$/.test(one)).sort();
  return names
    .filter((one) => one in models)
    .map((one) => ({ name: one, part: "", scale: chosen?.scale ?? 1, exact: 0, turn: T.MathUtils.degToRad(chosen?.turn ?? 0), at: [0, 0, chosen?.up ?? 0], fit }));
}

/** The model of a kind, if this person has it: the one that was chosen, or else what the world says. */
function wornBy(kind: Kind, { models, looks }: Wardrobe): Worn | null {
  const chosen = looks[kind.name];
  if (chosen) {
    if (!(chosen.model in models)) return null;
    return { name: chosen.model, part: "", scale: chosen.scale, exact: 0, turn: T.MathUtils.degToRad(chosen.turn), at: [0, 0, chosen.up] };
  }
  if (!kind.model || !(kind.model[0] in models)) return null;
  const [name, part, scale, turn, at] = kind.model;
  return { name, part, scale: 1, exact: scale, turn, at };
}

/** From where to where the shapes of a kind reach, upwards. */
function extent({ shapes }: Kind): [number, number] {
  let [low, high] = [Infinity, -Infinity];
  for (const [form, size, [, , z = 0]] of shapes) {
    const tall = form === "box" ? (size[2] ?? 1) : form === "sphere" ? size[0]! : size[1]!;
    [low, high] = [Math.min(low, z - tall / 2), Math.max(high, z + tall / 2)];
  }
  return [low, high];
}

/** Which nodes belong to a part: what hangs on it, except for the parts that other kinds draw. */
function pieceOf(model: Model, part: string, claimed: Set<string>): boolean[] {
  const within: boolean[] = [];
  model.names.forEach((name, i) => {
    const parent = model.parents[i]!; // comes before its children
    within[i] = name === part || (!claimed.has(name) && (parent < 0 ? !part : within[parent]!));
  });
  return within;
}

/** A material of its own. One called side takes the color of whoever it belongs to. */
function tinted(material: T.Material, color: string): T.Material {
  const own = material.clone();
  if (SIDE.test(material.name)) (own as T.MeshStandardMaterial).color.set(color);
  if (GLOW.test(material.name)) {
    const shining = own as T.MeshStandardMaterial;
    shining.emissive?.set("#ffffff");
    shining.emissiveIntensity = 0.45;
    // It shines in its own color, which is that of its corners.
    shining.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n\ttotalEmissiveRadiance *= diffuseColor.rgb;");
    };
  }
  return own;
}

const LAYERS: [Clip, number, number][] = [];
const WHITE = new T.Color(1, 1, 1);
const SHADE = new T.Color();
const M = new T.Matrix4();
const M2 = new T.Matrix4();
