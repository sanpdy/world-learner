/** Draws a replay. Motion is interpolated between ticks, and nothing is drawn while nothing changes. */

import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Land } from "./land";
import { Links, linksOf, tint } from "./links";
import { hourAt, type Hour } from "./life";
import { Models, type Stance, type Wardrobe } from "./models";
import { PixelMap } from "./pixels";
import type { Frame, Kind, Replay, Shape } from "./replay";

const COLORS: Record<string, string> = {
  gray: "#8b8280",
  white: "#d8cfca",
  red: "#c2455c",
  blue: "#5b8fbf",
  gold: "#c4912f",
  green: "#7d9a6c",
  orange: "#d5703a",
  purple: "#8d76b3",
  dark: "#4d4647",
};
/** Seconds that a ring marks something that happened. */
const MARK = 0.45;
/** Seconds to rest on the last frame before starting again. */
const REST = 0.8;

interface Part {
  kind: number;
  mesh: T.InstancedMesh;
  offset: T.Matrix4;
}

function geometry([form, size]: Shape): T.BufferGeometry {
  const [a = 1, b = 1, c = 1] = size;
  if (form === "box") return new T.BoxGeometry(a, b, c);
  if (form === "sphere") return new T.SphereGeometry(a / 2, 24, 16);
  const made =
    form === "capsule"
      ? new T.CapsuleGeometry(a / 2, Math.max(0, b - a), 8, 20)
      : new T.CylinderGeometry(a / 2, a / 2, b, 64);
  return made.rotateX(Math.PI / 2); // these stand along y in three.js, and along z here
}

/** What the ground looks like outdoors: its colors, from dark to light, and the sky above it. */
const OUTDOORS: Record<string, { shades: string[]; sky: string; low: string; blades: boolean }> = {
  grass: { shades: ["#5a7f3b", "#648a41", "#6b9345", "#759d4c"], sky: "#a9cbe0", low: "#dbe6da", blades: true },
  sand: { shades: ["#b99a68", "#c2a470", "#c9ac78", "#d1b581"], sky: "#b3cfe0", low: "#ecdfc4", blades: false },
  snow: { shades: ["#ccd6df", "#d5dee6", "#dde5eb", "#e6edf1"], sky: "#a8c1d6", low: "#e6edf1", blades: false },
  stone: { shades: ["#6f6d73", "#77757b", "#7f7d83", "#87858b"], sky: "#9fb3c2", low: "#c5cace", blades: false },
};
const INDOORS = "#1c191a";

/** Two by two floor tiles, quiet enough to stay behind everything, or soft patches outdoors. */
function floorOf(ground: string): T.Texture {
  const canvas = document.createElement("canvas");
  const out = OUTDOORS[ground];
  const wide = out ? 1024 : 256;
  canvas.width = canvas.height = wide;
  const g = canvas.getContext("2d")!;
  if (out) {
    let seed = 7;
    const dice = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    // Everything that crosses an edge comes in again on the other side.
    const around = (x: number, y: number, far: number, draw: (x: number, y: number) => void) => {
      for (const u of [x - wide, x, x + wide]) for (const v of [y - wide, y, y + wide]) if (u > -far && u < wide + far && v > -far && v < wide + far) draw(u, v);
    };
    g.fillStyle = out.shades[1]!;
    g.fillRect(0, 0, wide, wide);
    for (let i = 0; i < 260; i++) {
      const [x, y, far] = [dice() * wide, dice() * wide, 40 + dice() * 110];
      const shade = out.shades[Math.floor(dice() * out.shades.length)]!;
      around(x, y, far, (u, v) => {
        const soft = g.createRadialGradient(u, v, 0, u, v, far);
        soft.addColorStop(0, `${shade}66`);
        soft.addColorStop(1, `${shade}00`);
        g.fillStyle = soft;
        g.fillRect(u - far, v - far, 2 * far, 2 * far);
      });
    }
    for (let i = 0; i < (out.blades ? 5200 : 2200); i++) {
      const [x, y] = [dice() * wide, dice() * wide];
      g.strokeStyle = g.fillStyle = `${out.shades[dice() < 0.5 ? 0 : 3]!}${out.blades ? "b0" : "80"}`;
      if (!out.blades) around(x, y, 3, (u, v) => g.fillRect(u, v, 1.5 + dice(), 1.5));
      else {
        const [lean, high] = [(dice() - 0.5) * 5, 4 + dice() * 5];
        around(x, y, 10, (u, v) => {
          g.beginPath();
          g.moveTo(u, v);
          g.lineTo(u + lean, v - high);
          g.stroke();
        });
      }
    }
  } else {
    g.fillStyle = "#302c2d";
    g.fillRect(0, 0, 256, 256);
    g.fillStyle = "#353132";
    g.fillRect(0, 0, 128, 128);
    g.fillRect(128, 128, 128, 128);
    g.fillStyle = "#403b3c";
    for (const at of [0, 128]) {
      g.fillRect(at, 0, 1, 256);
      g.fillRect(0, at, 256, 1);
    }
  }
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  texture.wrapS = texture.wrapT = T.RepeatWrapping;
  texture.anisotropy = 8;
  return texture;
}

/** The sky is a large ball around everything. It is lighter where it meets the ground. */
const SKY = {
  vertexShader: `varying vec3 way; void main() { way = position; vec4 at = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_Position = at.xyww; }`,
  fragmentShader: `
    uniform vec3 high; uniform vec3 low; uniform float stars; varying vec3 way;
    void main() {
      vec3 to = normalize(way);
      vec3 at = to * 90.0;
      float luck = fract(sin(dot(floor(at), vec3(12.99, 78.23, 37.72))) * 43758.55);
      float star = step(0.994, luck) * smoothstep(0.32, 0.05, length(fract(at) - 0.5)) * smoothstep(0.02, 0.2, to.z);
      gl_FragColor = vec4(mix(low, high, smoothstep(0.0, 0.42, to.z)) + star * stars, 1.0);
      #include <colorspace_fragment>
    }`,
};

/** How sharp pictures are, in pixels for each of the page, and whether there are shadows. */
const EASE = [
  { sharp: 2, shadows: true },
  { sharp: 1, shadows: true },
  { sharp: 0.75, shadows: false },
];

export class Viewport {
  playing = true;
  speed = 1;
  loop = true;
  /** Move along with the agent, in the scenes that name one. */
  follow = true;
  /** Whether it gets dark now and then in a landscape. */
  days = true;
  /** Called after each drawing, with the frame that is shown, how long drawing took, and what it is a frame of. */
  onDraw: (frame: Frame | null, milliseconds: number, replay: Replay | null) => void = () => {};
  /** Called when the end is reached and `loop` is off. */
  onEnd: () => void = () => {};

  /** Called when a model cannot be shown. */
  onTrouble: (text: string) => void = () => {};
  /** Called when somebody clicks on a body, or on a place where none is. */
  onPick: (entity: number | null, x: number, y: number) => void = () => {};
  /** Called where a brush is used, also while it is pulled along. */
  onUse: (x: number, y: number) => void = () => {};

  /** Nobody can see it now. It goes on, but nothing is drawn. */
  private covered = false;
  /** How large the brush is, or null for the hand, which moves the map and picks. */
  private brush: number | null = null;
  private pointer: { x: number; y: number } | null = null;
  private used: { x: number; y: number; time: number } | null = null;
  private selected: number | null = null;
  private stay = false;
  /** Where the selected body is, if it is there. */
  private held: T.Vector3 | null = null;
  private readonly links = new Links();
  private readonly circle = new T.Mesh(new T.RingGeometry(0.93, 1, 64), new T.MeshBasicMaterial({ color: "#fff4d6", transparent: true, opacity: 0.8, depthTest: false }));
  private readonly corners = new T.LineSegments(brackets(), new T.LineBasicMaterial({ color: "#ffd873", depthTest: false }));
  /** For a world that goes on: ticks per second, and between one frame and the next. */
  private pace = 0;
  private gap = 1;
  private came = 0;

  private readonly renderer: T.WebGLRenderer;
  private readonly stage = new T.Scene();
  private readonly camera = new T.PerspectiveCamera(32, 1, 0.01, 2000);
  private readonly controls: OrbitControls;
  private readonly light = new T.DirectionalLight(0xfff4e6, 2.4);
  private readonly floor: T.Mesh<T.PlaneGeometry, T.MeshLambertMaterial>;
  private readonly sky = new T.Mesh(new T.SphereGeometry(1, 32, 16), new T.ShaderMaterial({ ...SKY, side: T.BackSide, depthWrite: false, uniforms: { high: { value: new T.Color() }, low: { value: new T.Color() }, stars: { value: 0 } } }));
  private readonly around = new T.HemisphereLight(0xf4f1ee, 0x474344, 1.6);
  private ground = "tiles";
  private readonly watcher: ResizeObserver;
  private parts: Part[] = [];
  private replay: Replay | null = null;
  /** For worlds that are made of squares. */
  private map: PixelMap | null = null;
  /** The same as a landscape, if there are models for it. */
  private land: Land | null = null;
  /** How many bodies of a kind can be drawn at most. */
  private room = -1;
  private flat = false;
  private models: Models | null = null;
  private wardrobe: Wardrobe | null = null;
  /** Counts the times that somebody was dressed, because models arrive late. */
  private dressing = 0;
  /** Where the followed agent is. */
  private leader: T.Vector3 | null = null;
  /** The frame that is shown. */
  private now: Frame | null = null;
  private marks: { time: number; at: T.Vector3 }[] = [];
  private readonly rings = Array.from({ length: 6 }, () => {
    const material = new T.MeshBasicMaterial({ color: "#f0c56a", transparent: true, depthTest: false });
    return new T.Mesh(new T.RingGeometry(0.88, 1, 48), material);
  });
  /** Seconds of simulated time since the first frame. */
  private time = 0;
  private request = 0;
  /** The longest side of the scene. */
  private size = 1;
  private last = 0;
  /** Where the followed agent was when the camera last moved along. */
  private focus: T.Vector3 | null = null;
  /** How long pictures take while things move, in milliseconds, and since how many pictures. */
  private lag = { mean: 16, count: 0, last: 0 };
  /** The place in EASE: on slow computers there is less to draw. */
  private ease = 0;
  /** Whether not even that was enough for a landscape. */
  private tooMuch = false;
  /** On the way to somebody. */
  private trip: { began: number; from: T.Vector3; to: T.Vector3; eye: T.Vector3; end: T.Vector3 } | null = null;

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, EASE[0]!.sharp));
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = T.PCFShadowMap;
    this.stage.background = new T.Color(INDOORS);
    this.camera.up.set(0, 0, 1);
    this.light.castShadow = true;
    this.light.shadow.mapSize.set(2048, 2048);
    this.light.shadow.normalBias = 0.02;
    this.stage.add(this.around, this.sky, this.light, this.light.target);
    this.floor = new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshLambertMaterial({ map: floorOf("tiles") }));
    this.floor.receiveShadow = true;
    this.sky.visible = this.circle.visible = this.corners.visible = false;
    this.sky.frustumCulled = false;
    this.sky.renderOrder = -1;
    this.circle.renderOrder = this.corners.renderOrder = 9;
    this.stage.add(this.floor, ...this.rings, this.circle, this.corners, this.links.mesh);
    this.listen();
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener("change", () => this.wake());
    this.controls.addEventListener("start", () => (this.trip = null));
    this.watcher = new ResizeObserver(() => this.resize());
    this.watcher.observe(canvas.parentElement!);
  }

  /** Take a brush of this size, or none. */
  hold(brush: number | null) {
    this.brush = brush;
    this.canvas.style.cursor = brush === null ? "" : "crosshair";
    this.controls.mouseButtons.LEFT = brush !== null ? undefined : this.map ? T.MOUSE.PAN : T.MOUSE.ROTATE;
    this.controls.mouseButtons.RIGHT = this.land ? T.MOUSE.ROTATE : T.MOUSE.PAN;
    this.controls.touches.ONE = brush !== null ? undefined : this.map ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    this.wake();
  }

  /** Mark a body, and with `stay` keep it in the middle. */
  select(entity: number | null, stay = false) {
    [this.selected, this.stay] = [entity, stay];
    this.wake();
  }

  cover(covered: boolean) {
    this.covered = covered;
    this.wake();
  }

  /** Go to where a body is, closer than now if it could hardly be seen from here. */
  visit(entity: number) {
    const i = this.now?.entity.indexOf(entity) ?? -1;
    if (i < 0 || !this.map) return;
    const [x, y] = [this.now!.position[i * 3]!, this.now!.position[i * 3 + 1]!];
    const target = new T.Vector3(x, y, this.land ? this.land.heightAt(x, y) : this.controls.target.z);
    const way = this.camera.position.clone().sub(this.controls.target);
    const near = this.land ? 24 : this.size * 0.75;
    if (way.length() > near) way.setLength(near);
    this.trip = { began: performance.now(), from: this.controls.target.clone(), to: target, eye: this.camera.position.clone(), end: target.clone().add(way) };
    this.wake();
  }

  /** Take the models from here, or draw plain shapes. */
  dress(wardrobe: Wardrobe | null) {
    if (JSON.stringify(wardrobe) === JSON.stringify(this.wardrobe)) return;
    this.wardrobe = wardrobe;
    if (!wardrobe) this.tooMuch = false;
    this.fit();
  }

  /** Put the models on. Whoever wears one already keeps it until the new one is there. */
  private fit() {
    const [number, { replay, wardrobe }] = [++this.dressing, this];
    const put = (models: Models | null) => {
      if (this.models) {
        this.stage.remove(this.models.group);
        this.models.dispose();
      }
      this.models = models;
      if (models) this.stage.add(models.group);
      this.wake();
    };
    if (this.map && replay) {
      put(null);
      if (!wardrobe || this.flat || this.tooMuch || !Land.possible(replay.scene, wardrobe)) return this.settle(null);
      void Land.make(replay.scene, Math.max(1, this.room), wardrobe, this.onTrouble).then((land) => (number === this.dressing ? this.settle(land) : land.dispose()));
      return;
    }
    if (!replay || !wardrobe || this.flat) return put(null);
    const colors = replay.scene.kinds.map((kind, index) => this.color(kind.color, index));
    void Models.dress(replay.scene, colors, Math.max(1, this.room), wardrobe, replay.frames, this.onTrouble).then((models) =>
      number === this.dressing ? put(models) : models.dispose(),
    );
  }

  /** Show a map as a landscape, or in pixels. */
  private settle(land: Land | null) {
    const before = this.land;
    if (before) {
      this.stage.remove(before.group);
      before.dispose();
    }
    this.land = land;
    if (this.map) this.map.group.visible = !land;
    if (land) this.stage.add(land.group);
    if (!before === !land) return this.wake();
    this.standOn(land ? "grass" : "tiles");
    this.controls.enableRotate = !!land || !this.map;
    this.controls.maxPolarAngle = land ? 1.42 : Math.PI;
    this.controls.screenSpacePanning = !land;
    this.hold(this.brush);
    if (this.replay) this.frameAll();
  }

  /** The map, if it is shown in pixels. */
  private get pixels(): PixelMap | null {
    return this.land ? null : this.map;
  }

  private color(name: string | null | undefined, index: number): string {
    const shades = Object.values(COLORS);
    return COLORS[name ?? ""] ?? shades[index % shades.length]!;
  }

  /** More frames have been added to the replay, which goes on live. */
  arrived() {
    const { frames } = this.replay ?? {};
    if (!frames?.length) return;
    const now = performance.now() / 1000;
    const [last, before] = [frames.at(-1)!, frames.at(-2)];
    if (before && this.came) {
      const seconds = Math.max(0.004, now - this.came);
      this.gap += 0.2 * (last.tick - before.tick - this.gap);
      this.pace += 0.2 * ((last.tick - before.tick) / Math.min(1, seconds) - this.pace);
    } else this.time = Infinity;
    this.came = now;
    if (last.entity.length > this.room) {
      const { replay, time } = this;
      this.room = -1;
      this.replay = replay;
      this.show(replay);
      this.time = time;
    }
    this.wake();
  }

  private listen() {
    const at = (e: PointerEvent) => {
      const box = this.canvas.getBoundingClientRect();
      const ray = new T.Raycaster();
      ray.setFromCamera(new T.Vector2(((e.clientX - box.left) / box.width) * 2 - 1, 1 - ((e.clientY - box.top) / box.height) * 2), this.camera);
      const { scene } = this.replay!;
      if (this.land) return this.land.hit(ray.ray);
      const side = scene.dimensions === 2 && scene.seen_from !== "above";
      const plane = side ? new T.Plane(new T.Vector3(0, 1, 0), 0) : new T.Plane(new T.Vector3(0, 0, 1), -scene.low[2]);
      const hit = ray.ray.intersectPlane(plane, new T.Vector3());
      return hit && { x: hit.x, y: side ? hit.z : hit.y };
    };
    let down: { x: number; y: number } | null = null;
    const use = () => {
      const [to, last, now] = [this.pointer, this.used, performance.now()];
      if (!to || this.brush === null) return;
      const far = last ? Math.hypot(to.x - last.x, to.y - last.y) : Infinity;
      if (last && (now - last.time < 70 || far < Math.max(0.8, this.brush * 0.5))) return;
      this.used = { ...to, time: now };
      this.onUse(to.x, to.y);
    };
    this.canvas.addEventListener("pointermove", (e) => {
      if (!this.replay) return;
      this.pointer = at(e);
      if (e.buttons & 1 && down) use();
      if (this.brush !== null) this.wake();
    });
    this.canvas.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || !this.replay) return;
      down = { x: e.clientX, y: e.clientY };
      this.pointer = at(e);
      this.used = null;
      use();
    });
    this.canvas.addEventListener("pointerleave", () => {
      this.pointer = null;
      this.wake();
    });
    // Letting go without having moved is a click.
    this.canvas.addEventListener("pointerup", (e) => {
      const still = down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 4;
      down = null;
      if (!still || this.brush !== null || !this.replay) return;
      const place = at(e);
      if (place) this.onPick(this.nearest(place.x, place.y), place.x, place.y);
    });
  }

  /** The body closest to a place, among those that have something to say. */
  private nearest(x: number, y: number): number | null {
    const { replay, now } = this;
    if (!replay || !now) return null;
    const flat = replay.scene.dimensions === 2 && replay.scene.seen_from !== "above";
    let [found, best] = [null as number | null, this.map ? 1.3 : this.size * 0.07];
    now.entity.forEach((entity, i) => {
      const kind = replay.scene.kinds[now.kind[i]!]!;
      if (!kind.values.length) return;
      const up = this.pixels ? 0.4 : 0;
      const far = Math.hypot(now.position[i * 3]! - x, now.position[i * 3 + (flat ? 2 : 1)]! + up - y);
      if (far < best) [found, best] = [entity, far];
    });
    return found;
  }

  get duration(): number {
    const frames = this.replay?.frames;
    if (!frames?.length) return 0;
    return (frames.at(-1)!.tick - frames[0]!.tick) * this.replay!.scene.seconds_per_tick;
  }

  /** Show another replay. The camera stays where it is if the scene is the same kind of place. */
  show(replay: Replay | null) {
    const same = JSON.stringify(replay?.scene) === JSON.stringify(this.replay?.scene);
    const most = Math.max(0, ...(replay?.frames.map((frame) => frame.entity.length) ?? []));
    const room = replay?.live ? Math.max(1000, 2 * most) : most;
    this.replay = replay;
    this.now = null;
    this.time = 0;
    [this.pace, this.gap, this.came] = [0, 1, 0];
    if (replay && same && room <= this.room) {
      this.marks = replay.live ? [] : marksOf(replay); // the bodies can stay
      this.wake();
      return;
    }
    this.room = room;
    for (const { mesh } of this.parts) {
      this.stage.remove(mesh);
      mesh.geometry.dispose();
      (mesh.material as T.Material).dispose();
      mesh.dispose();
    }
    this.parts = [];
    if (this.map) {
      this.stage.remove(this.map.group);
      this.map.dispose();
      this.map = null;
    }
    if (this.land && !(same && replay?.scene.layers?.length)) this.settle(null);
    this.marks = replay && !replay.live ? marksOf(replay) : [];
    if (!replay) this.stage.background = new T.Color(INDOORS);
    if (replay) {
      const flying = !replay.scene.layers?.length;
      if (!flying) {
        this.map = new PixelMap(replay.scene, room);
        this.map.group.visible = !this.land;
        this.stage.add(this.map.group);
      }
      this.floor.visible = flying && !this.flat;
      this.standOn(this.land ? "grass" : flying && !this.flat ? (replay.scene.ground ?? "tiles") : "tiles");
      // Beyond the map there is more of what is at its edge: the first tile.
      this.stage.background = new T.Color(replay.scene.layers?.[0]?.tiles[0]?.[1] || INDOORS);
      this.controls.enableRotate = flying || !!this.land;
      this.controls.zoomToCursor = !flying;
      this.hold(this.brush);
      replay.scene.kinds.forEach((kind, index) => {
        if (this.map && kind.pictures?.length) return;
        const color = this.color(kind.color, index);
        const material = () => (this.flat ? new T.MeshBasicMaterial({ color }) : new T.MeshStandardMaterial({ color, roughness: 0.75 }));
        for (const shape of kind.shapes) {
          const mesh = new T.InstancedMesh(geometry(shape), material(), room);
          mesh.castShadow = mesh.receiveShadow = true;
          mesh.frustumCulled = false;
          const [x = 0, y = 0, z = 0] = shape[2];
          this.parts.push({ kind: index, mesh, offset: new T.Matrix4().makeTranslation(x, y, z) });
          this.stage.add(mesh);
        }
      });
      if (!same) this.frameAll();
    }
    if (!same && this.models) {
      this.stage.remove(this.models.group);
      this.models.dispose();
      this.models = null;
    }
    this.fit();
    this.wake();
  }

  /** Change what everything stands on, and the light that belongs to it. */
  private standOn(ground: string) {
    const out = OUTDOORS[ground];
    this.sky.visible = !!out;
    if (ground === this.ground) return;
    this.ground = ground;
    const before = this.floor.material.map!;
    this.floor.material.map = floorOf(ground);
    before.dispose();
    this.light.color.set(out ? "#fff1d6" : "#fff4e6");
    this.light.intensity = out ? 2.9 : 2.4;
    this.around.color.set(out ? "#e4f0fb" : "#f4f1ee");
    this.around.groundColor.set(out ? out.shades[0]! : "#474344");
    this.around.intensity = out ? 1.9 : 1.6;
    if (!out) return;
    this.sky.material.uniforms.high!.value.set(out.sky);
    this.sky.material.uniforms.low!.value.set(out.low);
  }

  /** Draw plain silhouettes, from far away and straight on, instead of lit bodies. */
  drawFlat(flat: boolean) {
    if (flat === this.flat) return;
    this.flat = flat;
    this.floor.visible = !flat;
    const { replay, time } = this;
    this.replay = null;
    this.room = -1;
    this.show(replay);
    this.time = time;
    this.wake();
  }

  /** Point the camera at the whole scene. */
  frameAll() {
    if (!this.replay) return;
    const { low, high, dimensions, seen_from } = this.replay.scene;
    // A long lens from far away has almost no perspective.
    const straight = this.flat || !!this.pixels;
    this.camera.fov = straight ? 3 : 32;
    const above = seen_from === "above";
    const box = new T.Box3(new T.Vector3(...low), new T.Vector3(...high));
    const size = box.getSize(new T.Vector3());
    const middle = box.getCenter(new T.Vector3());
    const half = Math.tan(T.MathUtils.degToRad(this.camera.fov / 2));
    this.focus = null;
    const from = this.land
      ? new T.Vector3(0, -1, 0.95)
      : above
      ? new T.Vector3(0, straight ? -1e-4 : -0.3, 1)
      : dimensions === 2
        ? new T.Vector3(0, -1, this.flat ? 0 : 0.2)
        : new T.Vector3(0.55, -1, 0.6);
    from.normalize();
    // So far away that every corner is in the picture, with a little room around it.
    const right = new T.Vector3().crossVectors(this.camera.up, from).normalize();
    const up = new T.Vector3().crossVectors(from, right);
    let distance = 0.1;
    for (let i = 0; i < 8; i++) {
      const corner = new T.Vector3(i & 1 ? size.x : -size.x, i & 2 ? size.y : -size.y, i & 4 ? size.z : -size.z).multiplyScalar(this.land ? 0.4 : this.map ? 0.5 : 0.56);
      const across = Math.max(Math.abs(corner.dot(right)) / this.camera.aspect, Math.abs(corner.dot(up)));
      distance = Math.max(distance, across / half + corner.dot(from));
    }
    this.camera.position.copy(middle).addScaledVector(from, distance);
    // The less there is in between, the better near and far things can be told apart.
    this.camera.near = straight ? distance / 20 : 0.01;
    this.camera.far = straight ? distance * 5 : 2000;
    this.camera.updateProjectionMatrix();
    this.controls.target.copy(middle);
    this.controls.update();
    const reach = Math.max(size.x, size.y, size.z);
    this.size = reach;
    this.floor.position.set(middle.x, middle.y, low[2] - 0.011);
    this.floor.scale.setScalar(reach * 40);
    // Tiles of 1, 2, 5, 10, ... units, so that a scene is some ten of them wide whatever its size.
    const unit = 10 ** Math.floor(Math.log10(reach / 8));
    const tile = [1, 2, 5, 10].map((n) => n * unit).find((n) => n >= reach / 12)!;
    const out = OUTDOORS[this.ground];
    this.floor.material.map!.repeat.setScalar((reach * 40) / (tile * (out ? 5 : 2)));
    this.stage.fog = straight ? null : new T.Fog(out?.low ?? INDOORS, distance * (out ? 1.6 : 1.1), distance + reach * (out ? 14 : 6));
    this.light.position.copy(middle).add(new T.Vector3(-0.4, -0.7, 1.2).multiplyScalar(reach * 1.5));
    this.light.target.position.copy(middle);
    const shadow = this.light.shadow.camera;
    shadow.left = shadow.bottom = -reach;
    shadow.right = shadow.top = reach;
    shadow.far = reach * 5;
    shadow.updateProjectionMatrix();
    this.wake();
  }

  /** The tick at which `time` is 0. The first frames of a world that goes on are gone after a while. */
  private get origin(): number {
    return this.replay!.live ? 0 : this.replay!.frames[0]!.tick;
  }

  /** Jump to a tick and draw it. */
  seek(tick: number) {
    if (!this.replay) return;
    this.time = (tick - this.replay.frames[0]!.tick) * this.replay.scene.seconds_per_tick;
    this.wake();
  }

  play(playing: boolean) {
    this.playing = playing;
    this.last = 0;
    if (playing && !this.loop && this.time >= this.duration) this.time = 0;
    this.wake();
  }

  /** Draw once more, and go on as long as something moves. */
  wake() {
    this.request ||= requestAnimationFrame(this.draw);
  }

  /** A small picture of what can be seen now. */
  async picture(width = 256, height = 144): Promise<string> {
    const small = Object.assign(document.createElement("canvas"), { width, height });
    // What was drawn is only there until the browser shows it.
    this.renderer.render(this.stage, this.camera);
    const { width: w, height: h } = this.canvas;
    const part = Math.min(w / width, h / height);
    small.getContext("2d")!.drawImage(this.canvas, (w - width * part) / 2, (h - height * part) / 2, width * part, height * part, 0, 0, width, height);
    const file = await new Promise<Blob | null>((done) => small.toBlob(done, "image/jpeg", 0.8));
    if (!file) return "";
    const reader = new FileReader();
    return new Promise((done) => {
      reader.onload = () => done(reader.result as string);
      reader.onerror = () => done("");
      reader.readAsDataURL(file);
    });
  }

  dispose() {
    cancelAnimationFrame(this.request);
    this.request = -1;
    this.watcher.disconnect();
    this.controls.dispose();
    this.show(null);
    cancelAnimationFrame(this.request);
    this.renderer.dispose();
  }

  private resize() {
    const { clientWidth: width, clientHeight: height } = this.canvas.parentElement!;
    if (!width || !height) return;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.wake();
  }

  private draw = (now: number) => {
    this.request = 0;
    const began = performance.now();
    if (this.replay?.live) {
      const { frames, scene } = this.replay;
      const seconds = this.last ? Math.min(0.1, (now - this.last) / 1000) : 0;
      const end = frames.length ? (frames.at(-1)!.tick - this.origin) * scene.seconds_per_tick : 0;
      // Stay about one frame behind the newest one, and glide from each to the next.
      const behind = (end - this.time) / Math.max(1e-6, this.gap * scene.seconds_per_tick);
      this.time = behind > 4 || behind < 0 ? end - this.gap * scene.seconds_per_tick * (behind < 0 ? 0 : 1) : Math.min(end, this.time + seconds * this.pace * scene.seconds_per_tick * Math.min(1.6, Math.max(0.6, behind)));
    } else if (this.playing && this.replay && this.last) {
      // After a pause, such as a hidden tab, go on from here instead of jumping ahead.
      this.time += Math.min(0.1, (now - this.last) / 1000) * this.speed;
      if (this.time > this.duration + (this.loop ? REST * this.speed : 0)) {
        this.time = this.loop ? 0 : this.duration;
        if (!this.loop) {
          this.playing = false;
          this.onEnd();
        }
      }
    }
    const passed = this.playing && this.last ? (now - this.last) / 1000 : Infinity;
    this.last = this.playing || this.replay?.live ? now : 0;
    // A world that was saved goes on at the same time of day.
    const since = this.replay?.live ? this.origin * this.replay.scene.seconds_per_tick : 0;
    const hour = hourAt(since + Math.max(0, this.time), this.days);
    const shown = this.place(hour.dark);
    if (shown) this.moveAlong(shown, passed * this.speed);
    if (this.stay && this.held && !this.trip) {
      // Smoothly, whatever the pace of the world is.
      const by = P2.copy(this.held).sub(this.controls.target).multiplyScalar(isFinite(passed) ? 1 - Math.exp(-4 * passed) : 1);
      if (!this.land) by.z = 0;
      this.camera.position.add(by);
      this.controls.target.add(by);
      this.controls.update();
    }
    if (this.sky.visible) this.sky.position.copy(this.camera.position);
    if (this.trip) {
      const { began: left, from, to, eye, end } = this.trip;
      const part = Math.max(0, Math.min(1, (now - left) / 500));
      const eased = part * part * (3 - 2 * part);
      this.controls.target.lerpVectors(from, to, eased);
      this.camera.position.lerpVectors(eye, end, eased);
      this.controls.update();
      if (part === 1) this.trip = null;
      this.wake();
    }
    if (this.land) this.shine(hour);
    if (!this.covered) this.renderer.render(this.stage, this.camera);
    this.onDraw(shown, performance.now() - began, this.replay);
    const goes = (this.playing || (!!this.replay?.live && !!this.map)) && !!this.replay;
    if (goes && this.request === 0) this.wake();
    this.keepUp(now, goes);
  };

  /** Draw less if this computer cannot keep up, so that everything else stays quick. */
  private keepUp(now: number, goes: boolean) {
    const { lag } = this;
    // A long pause says nothing: the window may have been hidden.
    if (lag.last) {
      lag.mean += 0.1 * (Math.min(300, now - lag.last) - lag.mean);
      lag.count++;
    }
    lag.last = goes ? now : 0;
    if (lag.count < 5 || lag.count * lag.mean < 700 || lag.mean < 55) return;
    [lag.count, lag.mean] = [0, 16];
    if (this.ease === EASE.length - 1) {
      if (!this.land) return;
      this.tooMuch = true;
      this.fit();
      this.onTrouble("This computer draws the landscape too slowly, so here is the map in pixels. Press M twice to try again.");
      return;
    }
    this.ease++;
    this.light.castShadow = EASE[this.ease]!.shadows;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, EASE[this.ease]!.sharp));
    this.resize();
  }

  /** On a large map, the shadows are made for the part that is looked at. */
  private shine(hour: Hour) {
    const { target } = this.controls;
    const far = this.camera.position.distanceTo(target);
    const reach = Math.min(this.size, Math.max(8, far * 0.7));
    this.camera.near = Math.max(0.05, far * 0.04);
    this.camera.updateProjectionMatrix();
    this.light.target.position.copy(target);
    this.light.position.copy(target).add(P2.copy(hour.from).multiplyScalar(this.size));
    this.light.color.copy(hour.sun);
    this.light.intensity = hour.strength;
    this.around.color.copy(hour.above);
    this.around.groundColor.copy(hour.below);
    this.around.intensity = hour.soft;
    this.stage.fog?.color.copy(hour.low);
    const { high, low, stars } = this.sky.material.uniforms;
    high!.value.copy(hour.high);
    low!.value.copy(hour.low);
    stars!.value = hour.dark;
    const shadow = this.light.shadow.camera;
    [shadow.left, shadow.right, shadow.bottom, shadow.top, shadow.far] = [-reach, reach, -reach, reach, this.size * 4];
    shadow.updateProjectionMatrix();
  }

  /** Keep the followed agent in the middle, smoothly while playing and at once after a jump. */
  private moveAlong(frame: Frame, seconds: number) {
    const { scene } = this.replay!;
    const kind = this.follow && scene.follow ? scene.kinds.findIndex(({ name }) => name === scene.follow) : -1;
    if (!this.leader || !frame.kind.includes(kind)) return;
    const to = this.leader.clone().setZ(0);
    // At first the scene is framed around its middle.
    const at = (this.focus ??= new T.Vector3(this.controls.target.x, this.controls.target.y, 0));
    const far = to.distanceTo(at) > this.size;
    const by = to.sub(at).multiplyScalar(far || seconds > 1 ? 1 : 1 - Math.exp(-5 * seconds));
    if (by.length() < this.size * 1e-5) return;
    at.add(by);
    for (const moved of [this.camera.position, this.controls.target, this.light.position, this.light.target.position])
      moved.add(by);
    this.controls.update();
  }

  /** Put every entity where it is now, and return the frame before that moment. */
  private place(dark = 0): Frame | null {
    if (!this.replay) return null;
    const { frames, scene } = this.replay;
    if (!frames.length) return null;
    const tick = this.origin + Math.max(0, this.time) / scene.seconds_per_tick;
    let low = 0;
    let high = frames.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (frames[middle]!.tick <= tick + 1e-6) low = middle;
      else high = middle - 1;
    }
    const a = frames[low]!;
    const b = frames[low + 1] ?? a;
    const part = b === a ? 0 : (tick - a.tick) / (b.tick - a.tick);
    const later = sameOrder(a, b) ? null : new Map(Array.from(b.entity, (id, i) => [id, i]));
    const used = this.parts.map(() => 0);
    this.now = a;
    this.corners.visible = false;
    this.held = null;
    this.links.begin();
    this.pixels?.begin(a.cells, scene.layers && this.replay.live ? performance.now() / 1000 : Math.max(0, this.time));
    this.land?.begin(a.cells, Math.max(0, this.time), dark);
    this.models?.begin(Math.max(0, this.time));
    const first = scene.follow ? a.kind.indexOf(scene.kinds.findIndex(({ name }) => name === scene.follow)) : -1;
    const lasts = Math.max(1, b.tick - a.tick) * scene.seconds_per_tick;
    const { width } = this.replay;
    for (let i = 0; i < a.entity.length; i++) {
      const j = later ? (later.get(a.entity[i]!) ?? -1) : i;
      put(a, i, P, Q);
      if (j >= 0 && part > 0) {
        put(b, j, P2, Q2);
        P.lerp(P2, part);
        Q.slerp(Q2, part);
      }
      if (a.entity[i] === this.selected) {
        this.corners.visible = true;
        this.corners.position.copy(P);
        if (this.pixels) this.corners.position.z = 3;
        if (this.land) this.above(a, i, this.corners.position);
        if (this.land) this.corners.position.z += 0.45;
        if (this.pixels) this.corners.position.y += 0.35;
        this.corners.scale.setScalar(this.map ? 0.75 : this.size * 0.05);
        if (!this.pixels) this.corners.quaternion.copy(this.camera.quaternion);
        else this.corners.quaternion.identity();
        this.held = this.corners.position.clone();
        this.tie(a, b, i, part, later);
      }
      const looks = scene.kinds[a.kind[i]!]!;
      if (this.map && looks.pictures?.length) {
        const [x, y] = [b.position[j * 3]! - a.position[i * 3]!, b.position[j * 3 + 1]! - a.position[i * 3 + 1]!];
        const side = looks.side ? a.values[i * width + looks.values.findIndex(([name]) => name === looks.side)]! : 0;
        const walks = j >= 0 && Math.abs(x) + Math.abs(y) > 1e-3;
        // Everybody starts with another foot.
        const look = looks.look ? a.values[i * width + looks.values.findIndex(([name]) => name === looks.look)]! : 0;
        if (this.land) {
          const act = doing(looks, a.values, i * width);
          this.above(a, i, P);
          this.land.add(a.kind[i]!, a.entity[i]!, P, side, look, walks ? x / lasts : 0, walks ? y / lasts : 0, act, act === "fight" || act === "talk" ? this.beside(a, i, looks, act === "fight" ? side : null) : undefined, sick(looks, a.values, i * width));
          continue;
        }
        this.map.add(a.kind[i]!, P.x, P.y, P.z, side, look, walks ? performance.now() / 130 + a.entity[i]! : -1, walks ? x < 0 : a.entity[i]! % 2 === 0);
        continue;
      }
      if (i === first) (this.leader ??= new T.Vector3()).copy(P);
      if (this.land) P.z += this.land.heightAt(P.x, P.y) - scene.low[2];
      M.compose(P, Q, ONE);
      if (this.models) {
        const goes = j >= 0 && b !== a;
        STANCE.entity = a.entity[i]!;
        STANCE.act = doing(looks, a.values, i * width);
        STANCE.x = goes ? (b.position[j * 3]! - a.position[i * 3]!) / lasts : 0;
        STANCE.y = goes ? (b.position[j * 3 + 1]! - a.position[i * 3 + 1]!) / lasts : 0;
        if (this.models.add(a.kind[i]!, STANCE)) continue;
      }
      this.parts.forEach(({ kind, mesh, offset }, k) => {
        if (kind === a.kind[i]) mesh.setMatrixAt(used[k]!++, M2.multiplyMatrices(M, offset));
      });
    }
    this.parts.forEach(({ mesh }, k) => {
      mesh.count = used[k]!;
      mesh.instanceMatrix.needsUpdate = true;
    });
    this.pixels?.end();
    this.land?.end();
    this.models?.end();
    this.links.end();
    this.circle.visible = this.brush !== null && this.brush >= 0 && !!this.pointer;
    if (this.circle.visible) {
      const side = scene.dimensions === 2 && scene.seen_from !== "above";
      const { x, y } = this.pointer!;
      this.circle.position.set(x, side ? 0 : y, side ? y : this.land ? this.land.heightAt(x, y) + 0.12 : scene.low[2] + (this.map ? 3 : 0.02));
      this.circle.scale.setScalar(Math.max(0.5, this.brush! + 0.5));
    }
    const recent = this.map ? [] : this.marks.filter(({ time }) => this.time >= time && this.time < time + MARK);
    this.rings.forEach((ring, k) => {
      const mark = recent[k];
      ring.visible = !!mark;
      if (!mark) return;
      const age = (this.time - mark.time) / MARK;
      ring.position.copy(mark.at);
      ring.quaternion.copy(this.camera.quaternion);
      ring.scale.setScalar(this.size * (0.02 + 0.045 * Math.sqrt(age)));
      ring.material.opacity = 1 - age;
    });
    return a;
  }

  /** Lines from a body to all others that its values name. */
  private tie(a: Frame, b: Frame, i: number, part: number, later: Map<number, number> | null) {
    const { scene, width } = this.replay!;
    const from = this.held!.clone();
    for (const { name, at } of linksOf(scene.kinds[a.kind[i]!]!)) {
      const other = a.values[i * width + at]!;
      const k = other < 0 ? -1 : a.entity.indexOf(other);
      if (k < 0) continue;
      const to = new T.Vector3().fromArray(a.position, k * 3);
      const j = later ? (later.get(other) ?? -1) : k;
      if (j >= 0) to.lerp(new T.Vector3().fromArray(b.position, j * 3), part);
      if (this.land) {
        this.above(a, k, to);
        to.z += 0.45;
      } else if (this.pixels) to.set(to.x, to.y + 0.35, 3);
      const size = this.map ? (this.land ? 0.075 : 0.13) : this.size * 0.004;
      this.links.add(from, to, tint(name), size, this.land ? 0.22 : this.pixels ? 0 : 0.1, performance.now() / 1000);
    }
  }

  /** Where the closest one beside a body is, seen from it. With `side`, rather one of another side. */
  private beside(frame: Frame, i: number, kind: Kind, side: number | null): number | undefined {
    const at = kind.values.findIndex(([name]) => name === kind.side);
    const { width } = this.replay!;
    let [best, toward] = [4, undefined as number | undefined];
    for (let k = 0; k < frame.entity.length; k++) {
      if (k === i || frame.kind[k] !== frame.kind[i]) continue;
      const [x, y] = [frame.position[k * 3]! - frame.position[i * 3]!, frame.position[k * 3 + 1]! - frame.position[i * 3 + 1]!];
      const own = side !== null && at >= 0 && frame.values[k * width + at] === side;
      const far = x * x + y * y + (own ? 2 : 0);
      if (far < best) [best, toward] = [far, Math.atan2(y, x)];
    }
    return toward;
  }

  /** On a map, `z` says what is drawn in front: 0 for those on the ground, 1 for what belongs to
   * somebody above or below it, and from 2 up what is in the sky, that many squares higher. */
  private above(frame: Frame, i: number, at: T.Vector3) {
    const { low } = this.replay!.scene;
    const z = at.z - low[2];
    if (z >= 2) {
      at.z = this.land!.heightAt(at.x, at.y) + z - 2;
      return;
    }
    let up = 0;
    if (z > 0) {
      up = 1.15;
      const [x, y] = [frame.position[i * 3]!, frame.position[i * 3 + 1]!];
      let best = 0.05;
      for (let k = 0; k < frame.entity.length; k++) {
        const off = Math.abs(frame.position[k * 3]! - x);
        const [dy, dz] = [frame.position[k * 3 + 1]! - y, frame.position[k * 3 + 2]! - low[2]];
        if (off >= best || dz > 0 || Math.abs(dy) > 1) continue;
        [best, STANCE.y] = [off, dy];
      }
      if (best < 0.05) at.y += STANCE.y;
    }
    at.z = this.land!.heightAt(at.x, at.y) + up;
  }
}

/** What a body does, if its kind has a Value called doing: the name of the clip to play. */
function doing(kind: Kind, values: Float32Array, from: number): string | undefined {
  const at = kind.values.findIndex(([name]) => name === "doing");
  return at < 0 ? undefined : kind.values[at]![3]?.[values[from + at]!]?.toLowerCase();
}

/** Whether somebody is sick, if the kind has a Value called that. */
function sick(kind: Kind, values: Float32Array, from: number): boolean {
  const at = kind.values.findIndex(([name]) => name === "sick");
  return at >= 0 && values[from + at]! > 0.5;
}

/** Four corners around something that was picked. */
function brackets(): T.BufferGeometry {
  const points = [-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [x, y, 0, x * 0.5, y, 0, x, y, 0, x, y * 0.5, 0]));
  return new T.BufferGeometry().setAttribute("position", new T.Float32BufferAttribute(points, 3));
}

/** Where and when something happened to an entity, at the middle of its first shape. */
function marksOf({ frames, events, scene }: Replay): { time: number; at: T.Vector3 }[] {
  const byTick = new Map(frames.map((frame) => [frame.tick, frame]));
  return events.flatMap(({ tick, who }) => {
    // Whoever died in this tick is only in the frame before it.
    const frame = [byTick.get(tick), byTick.get(tick - 1)].find((f) => f?.entity.includes(who));
    const i = frame ? frame.entity.indexOf(who) : -1;
    if (!frame || i < 0) return [];
    const middle = scene.kinds[frame.kind[i]!]?.shapes[0]?.[2] ?? [0, 0, 0];
    const at = new T.Vector3().fromArray(frame.position, i * 3).add(new T.Vector3().fromArray(middle));
    return [{ time: (tick - frames[0]!.tick) * scene.seconds_per_tick, at }];
  });
}

const P = new T.Vector3();
const P2 = new T.Vector3();
const Q = new T.Quaternion();
const Q2 = new T.Quaternion();
const M = new T.Matrix4();
const M2 = new T.Matrix4();
const ONE = new T.Vector3(1, 1, 1);
const STANCE: Stance = { entity: 0, matrix: M, rotation: Q, position: P, x: 0, y: 0 };

function put(frame: Frame, i: number, position: T.Vector3, rotation: T.Quaternion) {
  position.fromArray(frame.position, i * 3);
  const r = frame.rotation;
  rotation.set(r[i * 4 + 1]!, r[i * 4 + 2]!, r[i * 4 + 3]!, r[i * 4]!); // w comes first in the file
}

function sameOrder(a: Frame, b: Frame): boolean {
  if (a.entity.length !== b.entity.length) return false;
  for (let i = 0; i < a.entity.length; i++) if (a.entity[i] !== b.entity[i]) return false;
  return true;
}
