/** Draws a replay. Motion is interpolated between ticks, and nothing is drawn while nothing changes. */

import * as T from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { PixelMap } from "./pixels";
import type { Frame, Replay, Shape } from "./replay";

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

/** Two by two floor tiles, quiet enough to stay behind everything. */
function tiles(): T.Texture {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 256;
  const g = canvas.getContext("2d")!;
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
  const texture = new T.CanvasTexture(canvas);
  texture.colorSpace = T.SRGBColorSpace;
  texture.wrapS = texture.wrapT = T.RepeatWrapping;
  texture.anisotropy = 8;
  return texture;
}

export class Viewport {
  playing = true;
  speed = 1;
  loop = true;
  /** Move along with the agent, in the scenes that name one. */
  follow = true;
  /** Called after each drawing, with the frame that is shown and how long drawing took. */
  onDraw: (frame: Frame | null, milliseconds: number) => void = () => {};
  /** Called when the end is reached and `loop` is off. */
  onEnd: () => void = () => {};

  /** Called when somebody clicks on a body, or on a place where none is. */
  onPick: (entity: number | null, x: number, y: number) => void = () => {};
  /** Called where a brush is used, also while it is pulled along. */
  onUse: (x: number, y: number) => void = () => {};

  /** How large the brush is, or null for the hand, which moves the map and picks. */
  private brush: number | null = null;
  private pointer: { x: number; y: number } | null = null;
  private used: { x: number; y: number; time: number } | null = null;
  private selected: number | null = null;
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
  private readonly floor: T.Mesh;
  private readonly watcher: ResizeObserver;
  private parts: Part[] = [];
  private replay: Replay | null = null;
  /** For worlds that are made of squares. */
  private map: PixelMap | null = null;
  /** How many bodies of a kind can be drawn at most. */
  private room = -1;
  private flat = false;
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

  constructor(private readonly canvas: HTMLCanvasElement) {
    this.renderer = new T.WebGLRenderer({ canvas, antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.stage.background = new T.Color("#1c191a");
    this.camera.up.set(0, 0, 1);
    this.light.castShadow = true;
    this.light.shadow.mapSize.set(2048, 2048);
    this.light.shadow.normalBias = 0.02;
    this.stage.add(new T.HemisphereLight(0xf4f1ee, 0x474344, 1.6), this.light, this.light.target);
    this.floor = new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshLambertMaterial({ map: tiles() }));
    this.floor.receiveShadow = true;
    this.circle.visible = this.corners.visible = false;
    this.circle.renderOrder = this.corners.renderOrder = 9;
    this.stage.add(this.floor, ...this.rings, this.circle, this.corners);
    this.listen();
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.addEventListener("change", () => this.wake());
    this.watcher = new ResizeObserver(() => this.resize());
    this.watcher.observe(canvas.parentElement!);
  }

  /** Take a brush of this size, or none. */
  hold(brush: number | null) {
    this.brush = brush;
    this.canvas.style.cursor = brush === null ? "" : "crosshair";
    this.controls.mouseButtons.LEFT = brush !== null ? undefined : this.map ? T.MOUSE.PAN : T.MOUSE.ROTATE;
    this.controls.mouseButtons.RIGHT = T.MOUSE.PAN;
    this.controls.touches.ONE = brush !== null ? undefined : this.map ? T.TOUCH.PAN : T.TOUCH.ROTATE;
    this.wake();
  }

  /** Mark a body and stay with it. */
  select(entity: number | null) {
    this.selected = entity;
    this.wake();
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
      const up = this.map ? 0.4 : 0;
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
    this.marks = replay && !replay.live ? marksOf(replay) : [];
    if (replay) {
      const flying = !replay.scene.layers?.length;
      if (!flying) {
        this.map = new PixelMap(replay.scene, room);
        this.stage.add(this.map.group);
      }
      this.floor.visible = flying && !this.flat;
      // Beyond the map there is more of what is at its edge: the first tile.
      this.stage.background = new T.Color(replay.scene.layers?.[0]?.tiles[0]?.[1] || "#1c191a");
      this.controls.enableRotate = flying;
      this.controls.zoomToCursor = !flying;
      this.hold(this.brush);
      replay.scene.kinds.forEach((kind, index) => {
        if (this.map && kind.pictures?.length) return;
        const shades = Object.values(COLORS);
        const color = COLORS[kind.color ?? ""] ?? shades[index % shades.length];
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
    this.wake();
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
    const straight = this.flat || !!this.map;
    this.camera.fov = straight ? 3 : 32;
    const above = seen_from === "above";
    const box = new T.Box3(new T.Vector3(...low), new T.Vector3(...high));
    const size = box.getSize(new T.Vector3());
    const middle = box.getCenter(new T.Vector3());
    const half = Math.tan(T.MathUtils.degToRad(this.camera.fov / 2));
    this.focus = null;
    const from = above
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
      const corner = new T.Vector3(i & 1 ? size.x : -size.x, i & 2 ? size.y : -size.y, i & 4 ? size.z : -size.z).multiplyScalar(this.map ? 0.5 : 0.56);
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
    ((this.floor.material as T.MeshLambertMaterial).map as T.Texture).repeat.setScalar((reach * 40) / (tile * 2));
    this.stage.fog = straight ? null : new T.Fog("#1c191a", distance * 1.1, distance + reach * 6);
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
    const shown = this.place();
    if (shown) this.moveAlong(shown, passed * this.speed);
    this.renderer.render(this.stage, this.camera);
    this.onDraw(shown, performance.now() - began);
    if ((this.playing || (this.replay?.live && this.map)) && this.replay && this.request === 0) this.wake();
  };

  /** Keep the followed agent in the middle, smoothly while playing and at once after a jump. */
  private moveAlong(frame: Frame, seconds: number) {
    const { scene } = this.replay!;
    const kind = this.follow && scene.follow ? scene.kinds.findIndex(({ name }) => name === scene.follow) : -1;
    const k = this.parts.findIndex((part) => part.kind === kind);
    if (k < 0 || !frame.kind.includes(kind)) return;
    this.parts[k]!.mesh.getMatrixAt(0, M);
    const to = new T.Vector3().setFromMatrixPosition(M).setZ(0);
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
  private place(): Frame | null {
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
    this.map?.begin(a.cells, scene.layers && this.replay.live ? performance.now() / 1000 : Math.max(0, this.time));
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
        this.corners.position.copy(P).setZ(this.map ? 3 : P.z);
        if (this.map) this.corners.position.y += 0.35;
        this.corners.scale.setScalar(this.map ? 0.75 : this.size * 0.05);
        if (!this.map) this.corners.quaternion.copy(this.camera.quaternion);
        else this.corners.quaternion.identity();
      }
      const looks = scene.kinds[a.kind[i]!]!;
      if (this.map && looks.pictures?.length) {
        const [x, y] = [b.position[j * 3]! - a.position[i * 3]!, b.position[j * 3 + 1]! - a.position[i * 3 + 1]!];
        const side = looks.side ? a.values[i * width + looks.values.findIndex(([name]) => name === looks.side)]! : 0;
        const walks = j >= 0 && Math.abs(x) + Math.abs(y) > 1e-3;
        // Everybody starts with another foot.
        const look = looks.look ? a.values[i * width + looks.values.findIndex(([name]) => name === looks.look)]! : 0;
        this.map.add(a.kind[i]!, P.x, P.y, P.z, side, look, walks ? performance.now() / 130 + a.entity[i]! : -1, walks ? x < 0 : a.entity[i]! % 2 === 0);
        continue;
      }
      M.compose(P, Q, ONE);
      this.parts.forEach(({ kind, mesh, offset }, k) => {
        if (kind === a.kind[i]) mesh.setMatrixAt(used[k]!++, M2.multiplyMatrices(M, offset));
      });
    }
    this.parts.forEach(({ mesh }, k) => {
      mesh.count = used[k]!;
      mesh.instanceMatrix.needsUpdate = true;
    });
    this.map?.end();
    this.circle.visible = this.brush !== null && this.brush >= 0 && !!this.pointer;
    if (this.circle.visible) {
      const side = scene.dimensions === 2 && scene.seen_from !== "above";
      const { x, y } = this.pointer!;
      this.circle.position.set(x, side ? 0 : y, side ? y : scene.low[2] + (this.map ? 3 : 0.02));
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
