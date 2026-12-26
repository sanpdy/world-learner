/** Draws worlds that are made of squares as a landscape: ground that rises and falls, the sea around
 * it, and models for what stands and walks there. Without a model, its picture stands up instead. */

import * as T from "three";
import { BLAZE, LAMP, Life } from "./life";
import { mapped, Models, type Stance, type Wardrobe, type Worn } from "./models";
import { chance, color, Sheet, SIZE, Sprites, type Color } from "./pixels";
import type { Layer, Picture, Scene } from "./replay";

/** Points of the ground for each square: 8 triangles around its middle. */
const POINTS = 24;
const FAN = [[0, 0], [1, 0], [2, 0], [2, 1], [2, 2], [1, 2], [0, 2], [0, 1], [0, 0]] as const;
/** What carries those who cross the sea, if there is such a model. */
const BOAT = "boat";

/** How high ground is, in squares. Mountains are steeper than hills, and the sea is at 0. */
const level = (height: number) => (height < 0 ? 0.55 * height : 0.12 + 0.16 * height + 0.13 * height * height);

/** How wide and high the pictures of something are, in squares. */
const extent = (pictures: Picture[]): [number, number] => [Math.max(...pictures.map((one) => one[0]?.length ?? 0)) / SIZE, Math.max(...pictures.map((one) => one.length)) / SIZE];

const things = (scene: Scene) => scene.layers!.filter(({ look }) => look === "things" || look === "effects").flatMap(({ tiles }) => tiles.filter(([, , , drawn]) => drawn.length));

interface Placed {
  layer: Layer;
  start: number;
}

export class Land {
  readonly group = new T.Group();
  private readonly columns: number;
  private readonly rows: number;
  private readonly cell: number;
  private readonly layers: Placed[];
  /** Heights at the corners, edges and middles of the squares. */
  private readonly heights: Float32Array;
  private readonly ground: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>;
  private readonly bed: T.Mesh<T.PlaneGeometry, T.MeshStandardMaterial>;
  private readonly water: T.Mesh<T.PlaneGeometry, T.MeshStandardMaterial>;
  private readonly borders: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>;
  private readonly sheet: Sheet;
  private readonly standing: Sprites;
  private readonly walking: Sprites;
  private readonly sides: Color[];
  private readonly tints: T.Color[];
  private readonly life: Life;
  private chimneys: T.Vector3[] = [];
  private lamps: T.Vector3[] = [];
  private time = 0;
  private cells: Uint8Array | null = null;
  private fires: { x: number; y: number; name: string; drawn: Picture[] }[] = [];
  private readonly stance: Stance = { entity: 0, matrix: new T.Matrix4(), rotation: new T.Quaternion(), position: new T.Vector3(), x: 0, y: 0 };

  /** Whether there is a model for anything in this world. */
  static possible(scene: Scene, wardrobe: Wardrobe): boolean {
    return [...things(scene).map(([name]) => name), ...scene.kinds.filter((kind) => kind.pictures?.length).map(({ name }) => name)].some((name) => mapped(name, [1, 1], wardrobe).length);
  }

  static async make(scene: Scene, room: number, wardrobe: Wardrobe, onTrouble: (text: string) => void): Promise<Land> {
    const rows = new Map<string, number[]>();
    const gather = (all: [string, Picture[], number?][]) => {
      const worn: Worn[] = [];
      const known = new Map<string, number>();
      for (const [name, pictures, look = -1] of all) {
        const key = look < 0 ? name : `${name}#${look}`;
        if (rows.has(key)) continue;
        // Several looks can share a model.
        const found = mapped(name, extent(pictures), wardrobe, look).map((one) => {
          const same = `${name}/${one.name}`;
          if (!known.has(same)) known.set(same, worn.push(one) - 1);
          return known.get(same)!;
        });
        rows.set(key, found);
      }
      return Models.wear(worn, wardrobe, onTrouble);
    };
    const kinds = scene.kinds
      .filter((kind) => kind.pictures?.length)
      .flatMap((kind) => {
        const first = kind.pictures!.slice(0, kind.pictures!.length / (kind.looks ?? 1));
        return Array.from({ length: kind.looks ?? 1 }, (_, look): [string, Picture[], number] => [kind.name, first, (kind.looks ?? 1) > 1 ? look : -1]);
      });
    const tiles = (look: string) => scene.layers!.filter((layer) => layer.look === look).flatMap((layer) => layer.tiles.map(([name, , , drawn]): [string, Picture[]] => [name, drawn]).filter(([, drawn]) => drawn.length));
    const [still, moving] = await Promise.all([gather(tiles("things")), gather([...kinds, ...tiles("effects"), [BOAT, [["........"]]]])]);
    return new Land(scene, room, rows, still, moving);
  }

  private constructor(
    private readonly scene: Scene,
    room: number,
    /** Which models there are for a name. */
    private readonly rowsOf: Map<string, number[]>,
    private readonly still: Models,
    private readonly moving: Models,
  ) {
    let start = 0;
    this.layers = scene.layers!.map((layer) => {
      const placed = { layer, start };
      start += layer.columns * layer.rows;
      return placed;
    });
    this.columns = this.layers[0]!.layer.columns;
    this.rows = this.layers[0]!.layer.rows;
    this.cell = (scene.high[0] - scene.low[0]) / this.columns;
    this.heights = new Float32Array((2 * this.columns + 1) * (2 * this.rows + 1));
    this.sides = (this.find("areas")?.layer.tiles ?? []).map(([, shade]) => color(shade || "#d8cfca"));
    this.tints = this.sides.map(([r, g, b]) => new T.Color().setRGB(r / 255, g / 255, b / 255, T.SRGBColorSpace));

    const count = this.columns * this.rows;
    const shape = new T.BufferGeometry();
    shape.setAttribute("position", new T.BufferAttribute(new Float32Array(count * POINTS * 3), 3));
    shape.setAttribute("color", new T.BufferAttribute(new Float32Array(count * POINTS * 3), 3));
    this.ground = new T.Mesh(shape, new T.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 0.95 }));
    this.ground.receiveShadow = this.ground.castShadow = true;
    this.borders = new T.Mesh(new T.BufferGeometry(), new T.MeshStandardMaterial({ vertexColors: true, flatShading: true, roughness: 0.9, side: T.DoubleSide }));
    this.borders.receiveShadow = true;

    // Beyond the map there is more of what is at its edge: the first tile.
    const [, edge, height] = this.layers[0]!.layer.tiles[0]!;
    const wide = Math.max(this.columns, this.rows) * this.cell * 24;
    const middle = [(scene.low[0] + scene.high[0]) / 2, (scene.low[1] + scene.high[1]) / 2] as const;
    this.bed = new T.Mesh(new T.PlaneGeometry(wide, wide), new T.MeshStandardMaterial({ color: edge || "#444444", roughness: 1 }));
    this.bed.position.set(...middle, scene.low[2] + (level(height) - 0.03) * this.cell);
    const sea = this.layers[0]!.layer.tiles.filter((tile) => tile[2] < 0).at(-1);
    this.water = new T.Mesh(height < 0 ? this.bed.geometry : new T.PlaneGeometry(this.columns * this.cell, this.rows * this.cell), new T.MeshStandardMaterial({ color: sea?.[1] || "#3a6f9f", map: ripples(), transparent: true, opacity: 0.66, roughness: 0.4 }));
    this.water.material.color.lerp(new T.Color("#7fc4e0"), 0.35);
    this.water.material.map!.repeat.setScalar((height < 0 ? wide : this.columns * this.cell) / (12 * this.cell));
    this.water.position.set(...middle, scene.low[2]);
    this.water.receiveShadow = true;
    this.water.visible = !!sea;

    const pictures = [...scene.layers!.flatMap(({ tiles }) => tiles.flatMap(([, , , drawn]) => drawn)), ...scene.kinds.flatMap((kind) => kind.pictures ?? [])];
    this.sheet = new Sheet(pictures, scene.colors ?? {});
    this.standing = new Sprites(this.sheet, count, this.cell / SIZE, true);
    this.walking = new Sprites(this.sheet, room + 4000, this.cell / SIZE, true);
    for (const one of [this.ground, this.bed, this.water, this.borders]) one.frustumCulled = false;
    this.group.add(this.bed, this.ground, this.borders, this.water, this.standing.mesh, this.walking.mesh, still.group, moving.group);
    this.life = new Life(new T.Vector3(...middle, scene.low[2]), this.columns * this.cell, this.rows * this.cell, this.cell);
    this.group.add(this.life.group);
  }

  dispose() {
    for (const { geometry, material } of [this.ground, this.bed, this.water, this.borders]) {
      geometry.dispose();
      material.map?.dispose();
      material.dispose();
    }
    this.sheet.texture.dispose();
    this.standing.dispose();
    this.walking.dispose();
    this.life.dispose();
    this.still.dispose();
    this.moving.dispose();
  }

  private find(look: Layer["look"]): Placed | undefined {
    return this.layers.find(({ layer }) => layer.look === look);
  }

  /** How high the ground is at a place, or the sea if that is higher. */
  heightAt(x: number, y: number, dry = true): number {
    const { low } = this.scene;
    const wide = 2 * this.columns + 1;
    const u = Math.max(0, Math.min(2 * this.columns - 1e-3, (2 * (x - low[0])) / this.cell));
    const v = Math.max(0, Math.min(2 * this.rows - 1e-3, (2 * (y - low[1])) / this.cell));
    const [i, j] = [Math.floor(u), Math.floor(v)];
    const [p, q, k] = [u - i, v - j, j * wide + i];
    const h = this.heights;
    const z = (h[k]! * (1 - p) + h[k + 1]! * p) * (1 - q) + (h[k + wide]! * (1 - p) + h[k + wide + 1]! * p) * q;
    return low[2] + (dry ? Math.max(0, z) : z) * this.cell;
  }

  /** Where a ray meets the ground. */
  hit(ray: T.Ray): T.Vector3 | null {
    const plane = new T.Plane(new T.Vector3(0, 0, 1), -this.scene.low[2]);
    let found = ray.intersectPlane(plane, new T.Vector3());
    for (let i = 0; i < 6 && found; i++) {
      plane.constant = -this.heightAt(found.x, found.y);
      found = ray.intersectPlane(plane, new T.Vector3());
    }
    return found;
  }

  /** Show the land as it is in this frame, and start again with those who move. `time` in
   * seconds, and `dark` from 0 by day to 1 at night. */
  begin(cells: Uint8Array, time: number, dark: number) {
    if (cells !== this.cells) this.draw(cells);
    this.cells = cells;
    this.water.material.map!.offset.set((time * 0.012) % 1, (time * 0.007) % 1);
    this.moving.begin(time);
    this.walking.begin();
    const { life, cell } = this;
    this.time = time;
    this.still.dim(dark);
    this.moving.dim(0.25 + 0.75 * dark);
    life.begin();
    life.fly(time, dark);
    life.smoke(this.chimneys, time);
    for (const { x, y, z } of this.lamps) life.shine(x, y, z + 0.16 * cell, 3.9 * cell, LAMP, 0.7 * dark);
    const now = performance.now() / 1000;
    for (const { x, y, name, drawn } of this.fires) {
      const phase = chance(Math.round(x * 8), Math.round(y * 8), 7);
      const z = this.heightAt(x, y);
      life.shine(x, y, z + 0.2 * cell, 5 * cell, BLAZE, (0.2 + 0.6 * dark) * (0.85 + 0.15 * Math.sin(now * 9 + phase * 60)));
      if (this.rowsOf.get(name)?.length) {
        const high = 0.95 + 0.22 * Math.sin(now * 11 + phase * 40) + 0.1 * Math.sin(now * 23 + phase * 90);
        this.model(this.moving, name, 0, x, y, z, phase * 6.28, undefined, high);
      } else this.walking.add(this.sheet.find(drawn[Math.floor(now * 9 + phase * 97) % drawn.length]!), x, y, z, undefined, false);
    }
  }

  /** Somebody of a kind with pictures. `vx` and `vy` say how fast they go. */
  add(kind: number, entity: number, at: T.Vector3, side: number, look: number, vx: number, vy: number, act?: string, toward?: number, sick = false) {
    const { name, pictures: all, looks = 1 } = this.scene.kinds[kind]!;
    const each = all!.length / looks;
    const picture = all![look * each]!;
    const found = this.rowsOf.get(looks > 1 ? `${name}#${look}` : name) ?? [];
    const swims = at.z <= this.scene.low[2] && this.heightAt(at.x, at.y, false) < this.scene.low[2] - 0.05 * this.cell;
    if (!found.length) {
      this.walking.add(this.sheet.find(picture), at.x, at.y, at.z, this.sides[side], false);
      return;
    }
    // Children are smaller, as their pictures are.
    const size = Math.min(1, picture.length / all![0]!.length);
    const carried = swims && !!this.rowsOf.get(BOAT)?.length;
    if (carried) this.model(this.moving, BOAT, 0, at.x, at.y, at.z, Math.atan2(vy, vx), this.tints[side]);
    const { stance } = this;
    stance.entity = entity;
    stance.position.copy(at);
    if (swims) stance.position.z += (carried ? 0.08 : -0.35) * this.cell;
    stance.rotation.identity();
    stance.matrix.compose(stance.position, stance.rotation, S.setScalar(size));
    [stance.x, stance.y, stance.tint] = [carried ? vx * 1e-3 : vx, carried ? vy * 1e-3 : vy, this.tints[side]];
    const model = found[entity % found.length]!;
    if (sick && act !== "fight" && this.moving.can(model, "sick")) act = "sick";
    [stance.act, stance.toward, stance.shade] = [swims ? undefined : act, toward, sick ? SICK : undefined];
    this.moving.add(model, stance);
    [stance.act, stance.toward, stance.shade] = [undefined, undefined, undefined];
    if (sick) this.life.bubbles(entity, stance.position.x, stance.position.y, stance.position.z + size * extent([picture])[1] * this.cell, this.time);
  }

  end() {
    this.life.end();
    this.moving.end();
    this.walking.end();
  }

  /** Something that does not walk. */
  private model(models: Models, name: string, which: number, x: number, y: number, z: number, turn: number, tint: T.Color | undefined, high = 1) {
    const { stance } = this;
    stance.entity = which;
    stance.position.set(x, y, z);
    stance.rotation.setFromAxisAngle(UP, turn);
    stance.matrix.compose(stance.position, stance.rotation, S.set(1, 1, high));
    [stance.x, stance.y, stance.tint] = [0, 0, tint];
    const found = this.rowsOf.get(name)!;
    models.add(found[which % found.length]!, stance);
  }

  private draw(cells: Uint8Array) {
    const { columns, rows, cells: before } = this;
    const changed = new Set<string>();
    const stale = new Uint8Array(columns * rows);
    for (const { layer, start } of this.layers)
      for (let i = 0; i < columns * rows; i++) {
        if (before && before[start + i] === cells[start + i]) continue;
        changed.add(layer.look);
        if (layer.look !== "ground" && layer.look !== "areas") continue;
        const [x, y] = [i % columns, Math.floor(i / columns)];
        for (let v = Math.max(0, y - 1); v <= Math.min(rows - 1, y + 1); v++) for (let u = Math.max(0, x - 1); u <= Math.min(columns - 1, x + 1); u++) stale[v * columns + u] = 1;
      }
    if (changed.has("ground")) this.raise(cells);
    if (changed.has("ground") || changed.has("areas")) {
      let [first, last] = [Infinity, -1];
      stale.forEach((is, i) => {
        if (!is) return;
        this.square(cells, i);
        [first, last] = [Math.min(first, i), i];
      });
      for (const name of ["position", "color"]) {
        const attribute = this.ground.geometry.getAttribute(name) as T.BufferAttribute;
        attribute.clearUpdateRanges();
        attribute.addUpdateRange(first * POINTS * 3, (last - first + 1) * POINTS * 3);
        attribute.needsUpdate = true;
      }
      this.border(cells);
    }
    if (changed.has("ground") || changed.has("areas") || changed.has("things")) this.stand(cells);
    if (changed.has("effects")) this.burn(cells);
  }

  /** Work out how high the ground is everywhere. */
  private raise(cells: Uint8Array) {
    const { columns, rows, heights } = this;
    const { layer, start } = this.find("ground") ?? this.layers[0]!;
    const own = new Float32Array(columns * rows);
    for (let i = 0; i < own.length; i++) {
      const height = layer.tiles[cells[start + i]!]![2];
      const rough = height >= 2 ? 0.16 * height * (chance(i % columns, Math.floor(i / columns), 3) - 0.5) : 0;
      own[i] = level(height) + rough;
    }
    const at = (x: number, y: number) => own[Math.max(0, Math.min(rows - 1, y)) * columns + Math.max(0, Math.min(columns - 1, x))]!;
    for (let j = 0; j <= 2 * rows; j++)
      for (let i = 0; i <= 2 * columns; i++) {
        // Between squares it is as high as they are on average.
        const [x, y, x2, y2] = [(i - 1) >> 1, (j - 1) >> 1, i >> 1, j >> 1];
        const [u, v] = [i % 2 ? x2 : x, j % 2 ? y2 : y];
        heights[j * (2 * columns + 1) + i] = (at(u, v) + at(x2, v) + at(u, y2) + at(x2, y2)) / 4;
      }
  }

  /** Between squares the ground is a little crooked, so that they do not show. */
  private bent(i: number, j: number, salt: number): number {
    if ((i % 2 && j % 2) || i <= 0 || j <= 0 || i >= 2 * this.columns || j >= 2 * this.rows) return 0;
    return 0.34 * (chance(i, j, salt) - 0.5);
  }

  /** The triangles of one square of the ground. */
  private square(cells: Uint8Array, i: number) {
    const { columns, heights, cell } = this;
    const { low } = this.scene;
    const [x, y] = [i % columns, Math.floor(i / columns)];
    const { layer, start } = this.find("ground") ?? this.layers[0]!;
    const areas = this.find("areas");
    const mine = layer.tiles[cells[start + i]!]!;
    const owner = areas && areas.layer.tiles[cells[areas.start + i]!]![1];
    const spots = this.ground.geometry.getAttribute("position").array as Float32Array;
    const shades = this.ground.geometry.getAttribute("color").array as Float32Array;
    let k = i * POINTS * 3;
    for (let t = 0; t < 8; t++) {
      SHADE.set(mine[1] || "#777777");
      if (owner) SHADE.lerp(OTHER.set(owner), 0.14);
      SHADE.multiplyScalar(0.93 + 0.14 * chance(x * 8 + t, y, 2));
      for (const [u, v] of [[1, 1] as const, FAN[t]!, FAN[t + 1]!]) {
        spots[k] = low[0] + (x + u / 2 + this.bent(2 * x + u, 2 * y + v, 11)) * cell;
        spots[k + 1] = low[1] + (y + v / 2 + this.bent(2 * x + u, 2 * y + v, 12)) * cell;
        spots[k + 2] = low[2] + heights[(2 * y + v) * (2 * columns + 1) + 2 * x + u]! * cell;
        [shades[k], shades[k + 1], shades[k + 2]] = [SHADE.r, SHADE.g, SHADE.b];
        k += 3;
      }
    }
  }

  /** Ribbons along the borders, in the color of whoever owns the land. */
  private border(cells: Uint8Array) {
    const areas = this.find("areas");
    if (!areas) return;
    const { columns, rows, cell } = this;
    const { low } = this.scene;
    const spots: number[] = [];
    const shades: number[] = [];
    const owner = (x: number, y: number) => (x < 0 || y < 0 || x >= columns || y >= rows ? 0 : cells[areas.start + y * columns + x]!);
    const point = (x: number, y: number) => {
      const [i, j] = [Math.round(2 * x), Math.round(2 * y)];
      const high = this.heights[j * (2 * columns + 1) + i]!;
      spots.push(low[0] + (x + this.bent(i, j, 11)) * cell, low[1] + (y + this.bent(i, j, 12)) * cell, low[2] + (Math.max(0, high) + 0.05) * cell);
    };
    for (let y = 0; y < rows; y++)
      for (let x = 0; x < columns; x++) {
        const own = owner(x, y);
        if (!areas.layer.tiles[own]![1]) continue;
        const tint = this.tints[own]!;
        for (const [u, v] of [[1, 0], [-1, 0], [0, 1], [0, -1]] as const) {
          if (owner(x + u, y + v) === own) continue;
          const [mx, my] = [x + 0.5 + u * 0.5, y + 0.5 + v * 0.5];
          for (const part of [-0.5, 0]) {
            const at = (along: number, inside: number) => point(mx + Math.abs(v) * along - u * inside, my + Math.abs(u) * along - v * inside);
            for (const [along, inside] of [[part, 0.02], [part + 0.5, 0.02], [part + 0.5, 0.15], [part, 0.02], [part + 0.5, 0.15], [part, 0.15]] as const) {
              at(along, inside);
              shades.push(tint.r, tint.g, tint.b);
            }
          }
        }
      }
    this.borders.geometry.dispose();
    this.borders.geometry = new T.BufferGeometry().setAttribute("position", new T.Float32BufferAttribute(spots, 3)).setAttribute("color", new T.Float32BufferAttribute(shades, 3));
    this.borders.visible = spots.length > 0;
  }

  /** Everything that stands on the ground. */
  private stand(cells: Uint8Array) {
    const { columns, cell, scene } = this;
    const areas = this.find("areas");
    this.still.begin(0);
    this.standing.begin();
    [this.chimneys, this.lamps] = [[], []];
    for (const { layer, start } of this.layers) {
      if (layer.look !== "things") continue;
      for (let i = 0; i < columns * this.rows; i++) {
        const [name, , , drawn] = layer.tiles[cells[start + i]!]!;
        if (!drawn.length) continue;
        const [u, v] = [i % columns, Math.floor(i / columns)];
        const [x, y] = [scene.low[0] + (u + 0.5) * cell, scene.low[1] + (v + 0.5) * cell];
        const side = areas ? cells[areas.start + i]! : 0;
        const found = this.rowsOf.get(name) ?? [];
        const luck = chance(u, v, 5);
        if (!found.length) {
          this.standing.add(this.sheet.find(drawn[Math.floor(luck * drawn.length)]!), x, y, this.heightAt(x, y), this.sides[side], false);
          continue;
        }
        // Of several models, those close to each other mostly have the same one.
        const which = chance(u, v, 6) < 0.75 ? chance(u >> 3, v >> 3, 8) : luck;
        const row = Math.floor(which * found.length);
        const { owned, square } = this.still.about(found[row]!);
        // Houses look at the viewer or sideways, fields fit to each other, and all else is turned anyhow.
        const turn = owned ? (Math.floor(luck * 3) - 2) * (Math.PI / 2) : square ? 0 : luck * 2 * Math.PI;
        const z = this.heightAt(x, y);
        this.model(this.still, name, row, x, y, z, turn, this.tints[side]);
        for (const spot of this.still.spots(found[row]!, "smoke")) this.chimneys.push(spot.applyAxisAngle(UP, turn).add(OFF.set(x, y, z)));
        if (this.still.glows(found[row]!)) this.lamps.push(new T.Vector3(x, y, z));
      }
    }
    this.still.end();
    this.standing.end();
  }

  private burn(cells: Uint8Array) {
    const { columns, cell, scene } = this;
    this.fires = [];
    for (const { layer, start } of this.layers) {
      if (layer.look !== "effects") continue;
      for (let i = 0; i < columns * this.rows; i++) {
        const [name, , , drawn] = layer.tiles[cells[start + i]!]!;
        if (drawn.length) this.fires.push({ x: scene.low[0] + ((i % columns) + 0.5) * cell, y: scene.low[1] + (Math.floor(i / columns) + 0.45) * cell, name, drawn });
      }
    }
  }
}

/** Small light strokes that drift over the water. */
function ripples(): T.Texture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 512;
  const g = canvas.getContext("2d")!;
  g.fillStyle = "#d6e2ea";
  g.fillRect(0, 0, 512, 512);
  g.lineCap = "round";
  for (let i = 0; i < 90; i++) {
    const [x, y, wide] = [chance(i, 1) * 512, chance(i, 2) * 512, 12 + chance(i, 3) * 34];
    g.strokeStyle = chance(i, 4) < 0.6 ? "#ffffff" : "#c3d3df";
    g.lineWidth = 1.5 + chance(i, 5) * 2;
    for (const u of [x - 512, x, x + 512])
      for (const v of [y - 512, y, y + 512]) {
        g.beginPath();
        g.moveTo(u, v);
        g.quadraticCurveTo(u + wide / 2, v - 5, u + wide, v);
        g.stroke();
      }
  }
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  texture.wrapS = texture.wrapT = T.RepeatWrapping;
  texture.anisotropy = 8;
  return texture;
}

const UP = new T.Vector3(0, 0, 1);
const S = new T.Vector3();
const OFF = new T.Vector3();
const SICK = new T.Color("#9cc46a");
const SHADE = new T.Color();
const OTHER = new T.Color();
