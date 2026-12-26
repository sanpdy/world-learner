/** Draws worlds that are made of squares, in pixels: the ground, what stands on it, borders and
 * everybody who walks about. The colors and pictures come with the world. */

import * as T from "three";
import type { Layer, Picture, Scene } from "./replay";

/** Pixels along the side of a square. */
export const SIZE = 8;
export type Color = [number, number, number];

export const color = (text: string): Color => [1, 3, 5].map((at) => parseInt(text.slice(at, at + 2), 16)) as Color;

/** The same number from 0 to 1 for the same place, always. */
export function chance(x: number, y: number, salt = 0): number {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(salt, 2147483647);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 2 ** 32;
}

interface Drawn {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** All pictures in one texture. */
export class Sheet {
  readonly texture: T.DataTexture;
  readonly width = 512;
  readonly height: number;
  private readonly places = new Map<string, Drawn>();

  constructor(pictures: Picture[], colors: Record<string, string>) {
    let [x, y, row] = [0, 0, 0];
    for (const picture of pictures) {
      const [width, height] = [picture[0]?.length ?? 0, picture.length];
      if (x + width > this.width) [x, y, row] = [0, y + row + 1, 0];
      this.places.set(picture.join("/"), { x, y, width, height });
      x += width + 1;
      row = Math.max(row, height);
    }
    this.height = y + row + 1;
    const data = new Uint8Array(this.width * this.height * 4);
    for (const picture of pictures) {
      const at = this.find(picture);
      picture.forEach((letters, down) =>
        [...letters].forEach((letter, across) => {
          if (letter === ".") return;
          // From the bottom up, as textures are. The colors of a side are filled in later.
          const k = ((at.y + at.height - 1 - down) * this.width + at.x + across) * 4;
          if (letter === "1" || letter === "2") data.set([letter === "1" ? 255 : 0, 0, 0, 128], k);
          else data.set([...color(colors[letter]!), 255], k);
        }),
      );
    }
    this.texture = new T.DataTexture(data, this.width, this.height);
    this.texture.needsUpdate = true;
  }

  find(picture: Picture): Drawn {
    return this.places.get(picture.join("/"))!;
  }
}

const SPRITES = {
  vertexShader: `
    attribute vec3 place; attribute vec4 part; attribute vec3 side; attribute float mirror;
    uniform vec2 sheet; uniform float pixel; uniform bool upright;
    varying vec2 at; varying vec3 mine;
    void main() {
      vec2 corner = position.xy + vec2(0.5, 0.0);
      at = (part.xy + vec2(mix(corner.x, 1.0 - corner.x, mirror), corner.y) * part.zw) / sheet;
      mine = side;
      vec2 far = position.xy * part.zw * pixel;
      vec4 seen = modelViewMatrix * vec4(upright ? place : place + vec3(far, 0.0), 1.0);
      if (upright) seen.xy += far; // it faces whoever looks
      gl_Position = projectionMatrix * seen;
    }`,
  fragmentShader: `
    uniform sampler2D map; varying vec2 at; varying vec3 mine;
    void main() {
      vec4 seen = texture2D(map, at);
      if (seen.a < 0.25) discard;
      gl_FragColor = vec4(seen.a < 0.75 ? mine * (0.62 + 0.38 * seen.r) : seen.rgb, 1.0);
    }`,
};

const GROUND = {
  vertexShader: `varying vec2 at; void main() { at = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: `
    uniform sampler2D map; uniform vec2 size; uniform float time; varying vec2 at;
    float chance(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
    float smoothly(vec2 p) {
      vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
      return mix(mix(chance(i), chance(i + vec2(1, 0)), f.x), mix(chance(i + vec2(0, 1)), chance(i + vec2(1, 1)), f.x), f.y);
    }
    void main() {
      vec4 seen = texture2D(map, at);
      vec2 p = floor(at * size);
      vec3 shown = seen.rgb;
      if (seen.a < 0.9) { // water: small waves that drift
        float wave = smoothly(vec2(p.x * 0.11 + time * 0.35, p.y * 0.55 - time * 0.2));
        shown += step(0.8, wave) * 0.07 - step(wave, 0.14) * 0.03;
      }
      float cloud = smoothly(p / 90.0 + vec2(time * 0.05, time * 0.02)) * 0.65 + smoothly(p / 34.0 + vec2(time * 0.07, 0.0)) * 0.35;
      shown *= 1.0 - 0.1 * step(0.6, cloud);
      gl_FragColor = vec4(shown, 1.0);
    }`,
};

export class PixelMap {
  readonly group = new T.Group();
  private readonly sheet: Sheet;
  private readonly image: Uint8Array;
  private readonly ground: T.Mesh<T.PlaneGeometry, T.ShaderMaterial>;
  private readonly texture: T.DataTexture;
  private readonly columns: number;
  private readonly rows: number;
  /** How wide a pixel is in the world. */
  private readonly pixel: number;
  private readonly sides: Color[];
  private readonly still: Sprites;
  private readonly moving: Sprites;
  private cells: Uint8Array | null = null;
  /** Fire and the like, which moves although nobody does. */
  private effects: { x: number; y: number; drawn: Picture[] }[] = [];

  constructor(private readonly scene: Scene, room: number) {
    const layers = scene.layers!;
    this.columns = layers[0]!.columns;
    this.rows = layers[0]!.rows;
    this.pixel = (scene.high[0] - scene.low[0]) / this.columns / SIZE;
    this.sides = (layers.find(({ look }) => look === "areas")?.tiles ?? []).map(([, shade]) => color(shade || "#d8cfca"));
    const pictures = [...layers.flatMap(({ tiles }) => tiles.flatMap(([, , , drawn]) => drawn)), ...scene.kinds.flatMap((kind) => kind.pictures ?? [])];
    this.sheet = new Sheet(pictures, scene.colors ?? {});
    const [width, height] = [this.columns * SIZE, this.rows * SIZE];
    this.image = new Uint8Array(width * height * 4);
    this.texture = new T.DataTexture(this.image, width, height);
    this.texture.generateMipmaps = true;
    this.texture.minFilter = T.LinearMipmapLinearFilter;
    const [wide, deep] = [scene.high[0] - scene.low[0], scene.high[1] - scene.low[1]];
    const material = new T.ShaderMaterial({ ...GROUND, uniforms: { map: { value: this.texture }, size: { value: new T.Vector2(width, height) }, time: { value: 0 } } });
    this.ground = new T.Mesh(new T.PlaneGeometry(wide, deep), material);
    this.ground.position.set(scene.low[0] + wide / 2, scene.low[1] + deep / 2, scene.low[2]);
    const things = layers.filter(({ look }) => look === "things").reduce((sum, layer) => sum + layer.columns * layer.rows, 0);
    this.still = new Sprites(this.sheet, things, this.pixel);
    const effects = layers.some(({ look }) => look === "effects") ? 4000 : 0;
    this.moving = new Sprites(this.sheet, room + effects, this.pixel);
    this.group.add(this.ground, this.still.mesh, this.moving.mesh);
  }

  dispose() {
    this.ground.geometry.dispose();
    this.ground.material.dispose();
    this.texture.dispose();
    this.sheet.texture.dispose();
    this.still.dispose();
    this.moving.dispose();
  }

  /** Show the map as it is in this frame, and start again with those who move. */
  begin(cells: Uint8Array, time: number) {
    this.ground.material.uniforms.time!.value = time;
    this.moving.begin();
    if (cells !== this.cells) this.draw(cells);
    this.cells = cells;
    const beat = Math.floor(performance.now() / 110);
    for (const { x, y, drawn } of this.effects) {
      const picture = drawn[(beat + Math.floor(chance(x, y, 7) * 97)) % drawn.length]!;
      this.moving.add(this.sheet.find(picture), x, y, this.depth(y) + 5e-3, undefined, chance(x, beat) > 0.5);
    }
  }

  /** Somebody of a kind with pictures. `step` counts up while they walk. */
  add(kind: number, x: number, y: number, z: number, side: number, look: number, step: number, mirror: boolean) {
    const { pictures: all, looks = 1 } = this.scene.kinds[kind]!;
    const each = all!.length / looks;
    const pictures = all!.slice(look * each, (look + 1) * each);
    const walk = pictures.length > 1 && step >= 0 ? 1 + (Math.floor(step) % (pictures.length - 1)) : 0;
    this.moving.add(this.sheet.find(pictures[walk]!), x, y, this.depth(y) + 1e-3 + z, this.sides[side], mirror);
  }

  end() {
    this.moving.end();
  }

  /** What is nearer to the lower edge hides what is behind it. */
  private depth(y: number) {
    const { low, high } = this.scene;
    return low[2] + (0.02 + (0.05 * (high[1] - y)) / (high[1] - low[1])) * (high[1] - low[1]);
  }

  private draw(cells: Uint8Array) {
    const before = this.cells;
    const { columns, rows } = this;
    // A square depends on those around it too.
    const stale = new Uint8Array(columns * rows);
    let start = 0;
    let things = false;
    for (const layer of this.scene.layers!) {
      const count = layer.columns * layer.rows;
      for (let i = 0; i < count; i++) {
        if (before && before[start + i] === cells[start + i]) continue;
        things ||= layer.look !== "ground";
        const [x, y] = [i % columns, Math.floor(i / columns)];
        for (let v = Math.max(0, y - 1); v <= Math.min(rows - 1, y + 1); v++)
          for (let u = Math.max(0, x - 1); u <= Math.min(columns - 1, x + 1); u++) stale[v * columns + u] = 1;
      }
      start += count;
    }
    stale.forEach((is, i) => is && this.square(cells, i % columns, Math.floor(i / columns)));
    this.texture.needsUpdate = true;
    if (things) this.stand(cells);
    let from = 0;
    this.effects = [];
    for (const layer of this.scene.layers!) {
      const count = layer.columns * layer.rows;
      if (layer.look === "effects")
        for (let i = 0; i < count; i++) {
          const drawn = layer.tiles[cells[from + i]!]![3];
          const cell = this.pixel * SIZE;
          if (drawn.length) this.effects.push({ x: this.scene.low[0] + ((i % columns) + 0.5) * cell, y: this.scene.low[1] + (Math.floor(i / columns) + 0.05) * cell, drawn });
        }
      from += count;
    }
  }

  /** The pixels of the ground in one square. */
  private square(cells: Uint8Array, x: number, y: number) {
    const { columns, rows, image } = this;
    const layers = this.scene.layers!;
    const at = (layer: Layer, start: number, u: number, v: number) =>
      layer.tiles[cells[start + Math.max(0, Math.min(rows - 1, v)) * columns + Math.max(0, Math.min(columns - 1, u))]!]!;
    for (let q = 0; q < SIZE; q++)
      for (let p = 0; p < SIZE; p++) {
        const [px, py] = [x * SIZE + p, y * SIZE + q];
        let shown: Color = [0, 0, 0];
        let water = false;
        let start = 0;
        for (const layer of layers) {
          const mine = at(layer, start, x, y);
          // The nearest neighbours sideways, and up or down.
          const [across, down] = [p < SIZE / 2 ? -1 : 1, q < SIZE / 2 ? -1 : 1];
          const [far, off] = [p < SIZE / 2 ? p : SIZE - 1 - p, q < SIZE / 2 ? q : SIZE - 1 - q];
          if (layer.look === "ground") {
            const [beside, above] = [at(layer, start, x + across, y), at(layer, start, x, y + down)];
            let tile = mine;
            // Ragged edges, so that the squares do not show.
            const rough = chance(px, py, 1);
            if (far === 0 && rough < 0.45 && beside[2] < 0 === mine[2] < 0) tile = beside;
            else if (off === 0 && rough > 0.55 && above[2] < 0 === mine[2] < 0) tile = above;
            const grain = chance(px, py);
            let light = grain < 0.12 ? 0.93 : grain > 0.9 ? 1.06 : 1;
            water = mine[2] < 0;
            const lower = at(layer, start, x, y - 1);
            const upper = at(layer, start, x, y + 1);
            if (!water) {
              if (lower[2] < mine[2] && q < (lower[2] < 0 ? 1 : 3)) light *= q === 0 ? 0.62 : 0.74; // the face of a step
              else if (upper[2] < mine[2] && q === SIZE - 1) light *= 1.12; // its lit edge
              if (upper[2] > mine[2] && q >= SIZE - 2) light *= 0.86; // and its shadow
            } else {
              const shore = (far === 0 && beside[2] >= 0) || (off === 0 && above[2] >= 0);
              const close = (far <= 2 && beside[2] >= 0) || (off <= 2 && above[2] >= 0);
              light = shore ? 1.6 : close && rough < 0.7 ? 1.22 : 1;
            }
            const base = color(tile[1]);
            shown = base.map((part) => Math.min(255, part * light + (light > 1.5 ? 40 : 0))) as Color;
          } else if (layer.look === "things") {
            // A small shadow, to the lower right.
            if ((mine[3][0]?.length ?? 0) > 6 && q < 3 && p > 1 && (q < 2 || p > 3)) shown = shown.map((part) => part * 0.78) as Color;
          } else if (layer.look === "areas" && mine[1]) {
            const own = color(mine[1]);
            const other = (u: number, v: number) => at(layer, start, u, v) !== mine;
            const edge = (far === 0 && other(x + across, y)) || (off === 0 && other(x, y + down));
            const much = edge ? 0.8 : 0.13;
            shown = shown.map((part, k) => part + (own[k]! - part) * much) as Color;
          }
          start += layer.columns * layer.rows;
        }
        image.set([...shown, water ? 128 : 255], (py * columns * SIZE + px) * 4);
      }
  }

  /** Everything that stands on the ground. */
  private stand(cells: Uint8Array) {
    const { scene, columns } = this;
    const areas = scene.layers!.reduce<[Layer | null, number]>(([found, at], layer) => (found ? [found, at] : layer.look === "areas" ? [layer, at] : [null, at + layer.columns * layer.rows]), [null, 0]);
    const cell = this.pixel * SIZE;
    this.still.begin();
    let start = 0;
    for (const layer of scene.layers!) {
      const count = layer.columns * layer.rows;
      if (layer.look === "things")
        for (let i = 0; i < count; i++) {
          const drawn = layer.tiles[cells[start + i]!]![3];
          if (!drawn.length) continue;
          const [x, y] = [i % columns, Math.floor(i / columns)];
          const picture = drawn[Math.floor(chance(x, y, 5) * drawn.length)]!;
          const bottom = scene.low[1] + y * cell;
          this.still.add(this.sheet.find(picture), scene.low[0] + (x + 0.5) * cell, bottom, this.depth(bottom), this.sides[areas[0] ? cells[areas[1] + i]! : 0], false);
        }
      start += count;
    }
    this.still.end();
  }
}

/** Many flat pictures at once. */
export class Sprites {
  readonly mesh: T.Mesh<T.InstancedBufferGeometry, T.ShaderMaterial>;
  private readonly place: T.InstancedBufferAttribute;
  private readonly part: T.InstancedBufferAttribute;
  private readonly side: T.InstancedBufferAttribute;
  private readonly mirror: T.InstancedBufferAttribute;
  private count = 0;

  constructor(sheet: Sheet, private readonly room: number, pixel: number, upright = false) {
    const plane = new T.PlaneGeometry(1, 1).translate(0, 0.5, 0);
    const shape = new T.InstancedBufferGeometry();
    shape.index = plane.index;
    shape.setAttribute("position", plane.getAttribute("position"));
    const add = (name: string, width: number) => {
      const made = new T.InstancedBufferAttribute(new Float32Array(Math.max(1, room) * width), width);
      made.setUsage(T.DynamicDrawUsage);
      shape.setAttribute(name, made);
      return made;
    };
    this.place = add("place", 3);
    this.part = add("part", 4);
    this.side = add("side", 3);
    this.mirror = add("mirror", 1);
    const uniforms = { map: { value: sheet.texture }, sheet: { value: new T.Vector2(sheet.width, sheet.height) }, pixel: { value: pixel }, upright: { value: upright } };
    this.mesh = new T.Mesh(shape, new T.ShaderMaterial({ ...SPRITES, uniforms }));
    this.mesh.frustumCulled = false;
  }

  begin() {
    this.count = 0;
  }

  add(drawn: Drawn, x: number, y: number, z: number, side: Color | undefined, mirror: boolean) {
    if (this.count >= this.room) return;
    const i = this.count++;
    this.place.setXYZ(i, x, y, z);
    this.part.setXYZW(i, drawn.x, drawn.y, drawn.width, drawn.height);
    const [r, g, b] = side ?? [216, 207, 202];
    this.side.setXYZ(i, r / 255, g / 255, b / 255);
    this.mirror.setX(i, mirror ? 1 : 0);
  }

  end() {
    this.mesh.geometry.instanceCount = this.count;
    for (const attribute of [this.place, this.part, this.side, this.mirror]) attribute.needsUpdate = true;
  }

  dispose() {
    this.mesh.geometry.dispose();
    this.mesh.material.dispose();
  }
}
