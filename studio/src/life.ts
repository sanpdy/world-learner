/** What makes a landscape look alive, and changes nothing in its world: the time of day, smoke from
 * chimneys, light around windows and fires, birds, and bubbles above those who are sick. */

import * as T from "three";
import { chance } from "./pixels";

/** Seconds from one morning to the next. */
const DAY = 120;
/** Every replay begins on a morning. */
const MORNING = 0.1;
const FLOCKS = 4;
const FLOCK = 9;
/** Chimneys that smoke at most, and puffs above each. */
const CHIMNEYS = 220;
const PUFFS = 9;

/** The light at some time of day. */
export interface Hour {
  /** From 0 by day to 1 at night. */
  dark: number;
  /** Where the sun or the moon is, seen from the ground. */
  from: T.Vector3;
  sun: T.Color;
  strength: number;
  above: T.Color;
  below: T.Color;
  soft: number;
  high: T.Color;
  low: T.Color;
}

type Stop = [at: number, sun: string, strength: number, above: string, below: string, soft: number, high: string, low: string];
const NOON: Stop = [0.09, "#fff1d6", 2.9, "#e4f0fb", "#5a7f3b", 1.9, "#a9cbe0", "#dbe6da"];
const GOLDEN: Stop = [0, "#ffb877", 2.5, "#efd3c0", "#6b6a3e", 1.55, "#7fa0c8", "#f4c596"];
const NIGHT: Stop = [0.79, "#a9c0ff", 1.25, "#7f95d6", "#26324f", 1.25, "#0d1838", "#2a3b68"];
const STOPS: Stop[] = [
  GOLDEN,
  NOON,
  [0.54, ...rest(NOON)],
  [0.64, ...rest(GOLDEN)],
  // The sun and the moon change places while neither shines.
  [0.72, "#d77f8c", 0, "#a795c4", "#3b3f4d", 1.35, "#3b4a80", "#b98096"],
  NIGHT,
  [0.9, ...rest(NIGHT)],
  [0.95, "#d9a0a0", 0, "#a99dc6", "#3b434d", 1.35, "#4a5c92", "#d0a0a0"],
  [1, ...rest(GOLDEN)],
];

function rest([, ...all]: Stop): [string, number, string, string, number, string, string] {
  return all;
}

/** What the light is like after so many seconds, or by day if it never gets dark. */
export function hourAt(time: number, changes: boolean): Hour {
  const at = changes ? (time / DAY + MORNING) % 1 : 0.4;
  const next = Math.max(1, STOPS.findIndex(([when]) => when > at));
  const [a, b] = [STOPS[next - 1]!, STOPS[next]!];
  const part = (at - a[0]) / (b[0] - a[0]);
  const mix = (x: string, y: string) => new T.Color(x).lerp(new T.Color(y), part);
  const night = at > 0.72 && at < 0.95;
  const way = night ? (at - 0.72) / 0.23 : ((at < 0.95 ? at : at - 1) + 0.05) / 0.77;
  return {
    dark: at < 0.72 ? T.MathUtils.smoothstep(at, 0.6, 0.72) : 1 - T.MathUtils.smoothstep(at, 0.91, 1),
    from: changes ? new T.Vector3(night ? 0.5 - 0.7 * way : 0.95 - 1.9 * way, -0.6, 0.5 + 0.65 * Math.sin(Math.PI * way)) : new T.Vector3(-0.55, -0.6, 1.05),
    sun: mix(a[1], b[1]),
    strength: a[2] + (b[2] - a[2]) * part,
    above: mix(a[3], b[3]),
    below: mix(a[4], b[4]),
    soft: a[5] + (b[5] - a[5]) * part,
    high: mix(a[6], b[6]),
    low: mix(a[7], b[7]),
  };
}

export class Life {
  readonly group = new T.Group();
  private readonly puffs: T.InstancedMesh<T.IcosahedronGeometry, T.MeshStandardMaterial>;
  private readonly halos: T.InstancedMesh<T.PlaneGeometry, T.MeshBasicMaterial>;
  private readonly birds: T.InstancedMesh<T.BufferGeometry, T.MeshStandardMaterial>[];
  private puffed = 0;
  private shone = 0;

  /** For a map around `middle` of `wide` by `deep`, with squares as large as `cell`. */
  constructor(
    private readonly middle: T.Vector3,
    private readonly wide: number,
    private readonly deep: number,
    private readonly cell: number,
  ) {
    this.puffs = new T.InstancedMesh(new T.IcosahedronGeometry(0.5, 1), new T.MeshStandardMaterial({ roughness: 1, flatShading: true }), CHIMNEYS * PUFFS + 1200);
    this.halos = new T.InstancedMesh(new T.PlaneGeometry(1, 1), new T.MeshBasicMaterial({ map: glow(), transparent: true, blending: T.AdditiveBlending, depthWrite: false, fog: false }), 3000);
    this.halos.renderOrder = 2;
    this.puffs.castShadow = true;
    const feathers = new T.MeshStandardMaterial({ color: "#f3f1ea", roughness: 0.9, side: T.DoubleSide, flatShading: true });
    this.birds = [body(), wing(1), wing(-1)].map((shape) => new T.InstancedMesh(shape, feathers, FLOCKS * FLOCK));
    for (const mesh of [this.puffs, this.halos, ...this.birds]) {
      mesh.frustumCulled = false;
      mesh.count = 0;
      this.group.add(mesh);
    }
    for (const mesh of this.birds) mesh.castShadow = true;
  }

  dispose() {
    this.halos.material.map!.dispose();
    for (const mesh of [this.puffs, this.halos, ...this.birds]) {
      mesh.geometry.dispose();
      mesh.material.dispose();
      mesh.dispose();
    }
  }

  begin() {
    this.puffed = this.shone = 0;
  }

  end() {
    for (const [mesh, count] of [[this.puffs, this.puffed], [this.halos, this.shone]] as const) {
      mesh.count = count;
      mesh.visible = count > 0;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }

  private puff(x: number, y: number, z: number, size: number, color: T.Color) {
    if (this.puffed >= this.puffs.instanceMatrix.count) return;
    this.puffs.setMatrixAt(this.puffed, M.makeScale(size, size, size).setPosition(x, y, z));
    this.puffs.setColorAt(this.puffed++, color);
  }

  /** Puffs that rise from the chimneys, drift with the wind and vanish. */
  smoke(chimneys: T.Vector3[], time: number) {
    const { cell } = this;
    // On a large map with many towns, only some of the chimneys smoke.
    const every = Math.ceil(chimneys.length / CHIMNEYS);
    for (let c = 0; c < chimneys.length; c += every) {
      const at = chimneys[c]!;
      const own = chance(Math.round(at.x * 16), Math.round(at.y * 16), 21);
      for (let k = 0; k < PUFFS; k++) {
        const age = (time / 6 + own + k / PUFFS) % 1;
        const size = 0.25 * cell * Math.min(1, age * 6) * (0.6 + 1.1 * age) * Math.min(1, (1 - age) * 1.8);
        const sway = 0.09 * Math.sin(age * 7 + own * 30 + k);
        this.puff(at.x + (0.95 * age * age + sway) * cell, at.y + (0.35 * age * age + sway * 0.6) * cell, at.z + 1.5 * age * cell, size, SHADE.lerpColors(ASH, STEAM, 0.35 + 0.65 * age));
      }
    }
  }

  /** Whoever is sick has a few green bubbles above the head. */
  bubbles(entity: number, x: number, y: number, z: number, time: number) {
    const { cell } = this;
    for (let k = 0; k < 3; k++) {
      const age = (time / 1.7 + entity * 0.37 + k / 3) % 1;
      const turn = entity + k * 2.1 + age * 3;
      const size = 0.13 * cell * Math.sin(Math.PI * Math.min(1, age * 1.05));
      this.puff(x + 0.13 * cell * Math.cos(turn), y + 0.13 * cell * Math.sin(turn), z + (0.5 * age + 0.08) * cell, size, k % 2 ? BILE : MOSS);
    }
  }

  /** Light on the ground around something. */
  shine(x: number, y: number, z: number, size: number, color: T.Color, much: number) {
    if (much < 0.01 || this.shone >= this.halos.instanceMatrix.count) return;
    this.halos.setMatrixAt(this.shone, M.makeScale(size, size, 1).setPosition(x, y, z));
    this.halos.setColorAt(this.shone++, SHADE.copy(color).multiplyScalar(much));
  }

  /** Flocks that cross the land by day. */
  fly(time: number, dark: number) {
    const { middle, wide, deep, cell } = this;
    const count = dark > 0.6 ? 0 : FLOCKS * FLOCK;
    const size = cell * 0.62 * (1 - T.MathUtils.smoothstep(dark, 0.2, 0.6));
    const place = (flock: number, when: number, to: T.Vector3) => {
      const [a, b] = [when * (0.031 + 0.006 * flock) + flock * 1.9, when * (0.043 - 0.005 * flock) + flock * 2.7];
      return to.set(middle.x + wide * 0.5 * Math.sin(a), middle.y + deep * 0.5 * Math.sin(b), middle.z + cell * (6 + flock + 0.8 * Math.sin(when * 0.3 + flock)));
    };
    for (let i = 0; i < count; i++) {
      const flock = Math.floor(i / FLOCK);
      const k = i % FLOCK;
      place(flock, time, AT);
      place(flock, time + 0.4, TO).sub(AT);
      const heading = Math.atan2(TO.y, TO.x);
      // One in front, and the others behind it to both sides, never quite in line.
      const [row, side] = [Math.ceil(k / 2), k % 2 ? 1 : -1];
      const [back, off] = [-row * 0.85 + 0.25 * Math.sin(time * 0.7 + i), side * row * 0.75 + 0.25 * Math.cos(time * 0.6 + i * 2)];
      AT.x += cell * (back * Math.cos(heading) - off * Math.sin(heading));
      AT.y += cell * (back * Math.sin(heading) + off * Math.cos(heading));
      AT.z += cell * 0.2 * Math.sin(time * 1.3 + i * 1.7);
      // A few beats of the wings, and then a glide.
      const beats = T.MathUtils.smoothstep(Math.sin(time * 0.9 + i * 0.9 + flock), -0.5, 0.2);
      const flap = 0.12 + beats * 0.65 * Math.sin(time * 13 + i * 2.1);
      Q.setFromAxisAngle(UP, heading);
      M.compose(AT, Q, S.setScalar(size));
      this.birds[0]!.setMatrixAt(i, M);
      this.birds[1]!.setMatrixAt(i, M2.makeRotationX(flap).premultiply(M));
      this.birds[2]!.setMatrixAt(i, M2.makeRotationX(-flap).premultiply(M));
    }
    for (const mesh of this.birds) {
      mesh.count = count;
      mesh.visible = count > 0;
      mesh.instanceMatrix.needsUpdate = true;
    }
  }
}

function triangles(...points: number[]): T.BufferGeometry {
  const shape = new T.BufferGeometry().setAttribute("position", new T.Float32BufferAttribute(points, 3));
  shape.computeVertexNormals();
  return shape;
}

/** The body of a bird that flies along x: a slim diamond with a tail. */
function body(): T.BufferGeometry {
  const [nose, end, left, right, top, low] = [[0.36, 0, 0.02], [-0.3, 0, 0], [0.05, 0.075, 0], [0.05, -0.075, 0], [0.05, 0, 0.07], [0.05, 0, -0.06]] as const;
  const tail = [[-0.2, 0, 0.01], [-0.5, 0.12, 0.01], [-0.5, -0.12, 0.01]] as const;
  return triangles(...[nose, left, top, nose, top, right, nose, right, low, nose, low, left, end, top, left, end, right, top, end, low, right, end, left, low, ...tail].flat());
}

/** A wing to one side, with a bend. */
function wing(side: number): T.BufferGeometry {
  const at = (x: number, y: number, z: number) => [x, y * side, z];
  const [a, b, c, d, e] = [at(0.15, 0.03, 0.02), at(-0.12, 0.03, 0.02), at(0.17, 0.42, 0.07), at(-0.08, 0.4, 0.07), at(-0.12, 0.92, 0.01)];
  return triangles(...[a!, c!, b!, b!, c!, d!, c!, e!, d!].flat());
}

/** A soft round light. */
function glow(): T.Texture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const g = canvas.getContext("2d")!;
  const soft = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  for (const [at, light] of [[0, 1], [0.25, 0.62], [0.55, 0.2], [0.8, 0.05], [1, 0]] as const) soft.addColorStop(at, `rgba(255,255,255,${light})`);
  g.fillStyle = soft;
  g.fillRect(0, 0, 128, 128);
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  return texture;
}

export const LAMP = new T.Color("#ffb347");
export const BLAZE = new T.Color("#ff7a2a");
const ASH = new T.Color("#8d8a8a");
const STEAM = new T.Color("#e9e6e2");
const BILE = new T.Color("#a6cf4a");
const MOSS = new T.Color("#6fa63a");
const SHADE = new T.Color();
const UP = new T.Vector3(0, 0, 1);
const AT = new T.Vector3();
const TO = new T.Vector3();
const S = new T.Vector3();
const Q = new T.Quaternion();
const M = new T.Matrix4();
const M2 = new T.Matrix4();
