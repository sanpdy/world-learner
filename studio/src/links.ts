/** Arcs of light from somebody who was picked to everybody who matters to them. */

import * as T from "three";
import type { Kind } from "./replay";

const DOTS = 26;
const MOST = 24;

/** The color of a tie, from what it is called. */
export function tint(name: string): string {
  if (/rival|enem|foe|hate|hunt|chase/i.test(name)) return "#e0405e";
  if (/married|spouse|partner|love|mate/i.test(name)) return "#ff8fa6";
  if (/child|parent|mother|father|^and of/i.test(name)) return "#ffd873";
  if (/friend|ally/i.test(name)) return "#7fc4e8";
  return "#e9dfd6";
}

/** The values of a kind that name another body, and where they are among its values. */
export const linksOf = (kind: Kind) => kind.values.flatMap(([name, , , , of], at) => (of ? [{ name, at }] : []));

export class Links {
  readonly mesh = new T.InstancedMesh(new T.SphereGeometry(1, 10, 8), new T.MeshBasicMaterial({ transparent: true, opacity: 0.92, depthTest: false }), DOTS * MOST);
  private count = 0;

  constructor() {
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 8;
    this.mesh.visible = false;
  }

  begin() {
    this.count = 0;
  }

  /** `size` is how large a dot is, and `up` how high the arc goes for each unit of its length. */
  add(from: T.Vector3, to: T.Vector3, color: string, size: number, up: number, time: number) {
    if (this.count >= MOST) return;
    const way = from.distanceTo(to);
    SHADE.set(color);
    // The same distance between dots, however long the way is.
    const dots = Math.max(3, Math.min(DOTS, Math.round(way / (size * 5))));
    for (let k = 0; k < DOTS; k++) {
      const part = (k + ((time * 0.6 * 5 * size) / Math.max(way, size)) * dots) / dots;
      const at = part % 1;
      AT.lerpVectors(from, to, at);
      AT.z += 4 * at * (1 - at) * Math.min(way * up, size * 60);
      const grown = k < dots ? size * Math.min(1, 6 * at, 6 * (1 - at)) : 0;
      this.mesh.setMatrixAt(this.count * DOTS + k, M.makeScale(grown, grown, grown).setPosition(AT));
      this.mesh.setColorAt(this.count * DOTS + k, SHADE);
    }
    this.count++;
  }

  end() {
    this.mesh.count = this.count * DOTS;
    this.mesh.visible = this.count > 0;
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }
}

const SHADE = new T.Color();
const AT = new T.Vector3();
const M = new T.Matrix4();
