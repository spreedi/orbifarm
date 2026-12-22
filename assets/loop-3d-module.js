// OrbiPlant® module: interactive 3D visualisation (open serpentine)
// ---------------------------------------------------------------------
// Topology (per user clarification April 2026):
//   - A single continuous belt enters at the LEFT (seedlings) and exits at
//     the RIGHT (harvest). It is NOT a closed loop.
//   - It serpentines through 6 loops. Each loop is an up-run, a 180° wrap
//     over a top pulley (R255) and a down-run; a U-turn at the bottom leads
//     to the next loop.
//   - Plants always sit on the same face of the belt, so they face the LED
//     ladders in the gaps BETWEEN loops, also in the bottom U-turns.
//   - The aeroponic spray chamber is INSIDE each loop, where the roots hang.
//
// Performance: everything repeated (plants, roots, nozzles, LED bars) is
// instanced and all static parts are merged per material. The LED light is an
// analytic term in the material shader (see `lit`) instead of area lights.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ---------------------------------------------------------------------------
// Geometry of the module (metres)
// ---------------------------------------------------------------------------
const LOOPS    = 6;
const HEIGHT   = 2.7;
const DEPTH    = 1.25;                    // along Z (belt width direction)
const R_TOP    = 0.255;                   // R255 top pulleys
const LOOP_W   = 0.92;                    // footprint of one loop along X
const R_BOT    = LOOP_W / 2 - R_TOP;      // U-turn radius = half the LED gap
const WIDTH    = LOOPS * LOOP_W;
const Y_BELT   = 0.03;                    // belt height at intake, outlet and U-turns
const Y_BOT    = Y_BELT + R_BOT;          // centre of the U-turns
const Y_TOP    = HEIGHT - R_TOP;          // centre of the top pulleys
const Y_FLOOR  = -0.5;
const X_IN     = -WIDTH / 2 - 0.85;       // belt start
const X_OUT    =  WIDTH / 2 + 0.85;       // belt end
const BELT_W   = 1.2;
const BELT_T   = 0.012;
const LANES    = 7;                       // plants across the belt
const LANE_W   = BELT_W / LANES;
const LED_Y0   = 0.42;
const LED_Y1   = 2.5;
const CYCLE    = 2.6;                     // seconds per harvested row

const loopX = (i) => (i + 0.5) * LOOP_W - WIDTH / 2;
const ledX  = (k) => k * LOOP_W - WIDTH / 2;

const smooth = (a, b, x) => {
  const u = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return u * u * (3 - 2 * u);
};
const mix = (a, b, u) => a + (b - a) * u;
// Deterministic pseudo random number in [0,1)
const hash = (n) => { const s = Math.sin(n * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };

// ---------------------------------------------------------------------------
// Belt path: list of lines and arcs, addressed by distance from the intake.
// ---------------------------------------------------------------------------
const PATH = (() => {
  const segs = [];
  const line = (x0, y0, x1, y1) => segs.push({ x0, y0, x1, y1, len: Math.hypot(x1 - x0, y1 - y0) });
  const arc = (cx, cy, r, a0, a1) => segs.push({ cx, cy, r, a0, a1, len: r * Math.abs(a1 - a0) });
  const first = loopX(0) - R_TOP, last = loopX(LOOPS - 1) + R_TOP;

  line(X_IN, Y_BELT, first - R_BOT, Y_BELT);
  arc(first - R_BOT, Y_BOT, R_BOT, -Math.PI / 2, 0);
  for (let i = 0; i < LOOPS; i++) {
    const cx = loopX(i);
    line(cx - R_TOP, Y_BOT, cx - R_TOP, Y_TOP);
    arc(cx, Y_TOP, R_TOP, Math.PI, 0);
    line(cx + R_TOP, Y_TOP, cx + R_TOP, Y_BOT);
    if (i < LOOPS - 1) arc(cx + LOOP_W / 2, Y_BOT, R_BOT, Math.PI, 2 * Math.PI);
  }
  arc(last + R_BOT, Y_BOT, R_BOT, Math.PI, 1.5 * Math.PI);
  line(last + R_BOT, Y_BELT, X_OUT, Y_BELT);

  let s = 0;
  for (const g of segs) { g.s0 = s; s += g.len; }
  return { segs, length: s };
})();

// Writes position (x, y) and unit tangent (tx, ty) into `out`. The plant side
// is always the left-hand normal of the tangent: (-ty, tx).
function samplePath(s, out) {
  let g = PATH.segs[0];
  for (const c of PATH.segs) { if (s >= c.s0) g = c; else break; }
  const u = Math.min(1, Math.max(0, (s - g.s0) / g.len));
  if (g.r === undefined) {
    out.x = mix(g.x0, g.x1, u); out.y = mix(g.y0, g.y1, u);
    out.tx = (g.x1 - g.x0) / g.len; out.ty = (g.y1 - g.y0) / g.len;
  } else {
    const a = mix(g.a0, g.a1, u), dir = Math.sign(g.a1 - g.a0);
    out.x = g.cx + g.r * Math.cos(a); out.y = g.cy + g.r * Math.sin(a);
    out.tx = -Math.sin(a) * dir; out.ty = Math.cos(a) * dir;
  }
  return out;
}

const ROWS  = Math.round(PATH.length / 0.125);
const PITCH = PATH.length / ROWS;         // distance between plant rows

// ---------------------------------------------------------------------------
// Small geometry helpers
// ---------------------------------------------------------------------------
// Merges geometries (position, normal, optional colour) into one.
class Merger {
  constructor() { this.p = []; this.n = []; this.c = []; }
  add(geo, matrix) {
    const g = geo.index ? geo.toNonIndexed() : geo;
    if (matrix) g.applyMatrix4(matrix);
    for (const v of g.attributes.position.array) this.p.push(v);
    for (const v of g.attributes.normal.array) this.n.push(v);
    if (g.attributes.color) for (const v of g.attributes.color.array) this.c.push(v);
    if (g !== geo) geo.dispose();
    return this;
  }
  box(w, h, d, x, y, z, rz = 0) {
    return this.add(new THREE.BoxGeometry(w, h, d), new THREE.Matrix4().makeRotationZ(rz).setPosition(x, y, z));
  }
  // Cylinder between two points
  rod(r, x0, y0, z0, x1, y1, z1, seg = 12) {
    const a = new THREE.Vector3(x0, y0, z0), d = new THREE.Vector3(x1, y1, z1).sub(a);
    const len = d.length();
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
    return this.add(new THREE.CylinderGeometry(r, r, len, seg),
      new THREE.Matrix4().compose(a.addScaledVector(d, 0.5), q, new THREE.Vector3(1, 1, 1)));
  }
  build() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.p, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(this.n, 3));
    if (this.c.length) g.setAttribute('color', new THREE.Float32BufferAttribute(this.c, 3));
    return g;
  }
}

// One curved, slightly folded leaf along +X with its upper side towards +Y.
function leafGeometry(len, width, curl, shade) {
  const N = 5, pos = [], col = [], idx = [];
  for (let i = 0; i <= N; i++) {
    const u = i / N;
    const w = width * Math.pow(Math.sin(Math.PI * Math.pow(u, 0.72)), 0.8) * 0.5 + 0.0006;
    const y = len * (0.16 * Math.sin(Math.PI * u) - curl * u * u);
    for (let j = -1; j <= 1; j++) {
      pos.push(u * len * (1 - 0.18 * curl * u), y + Math.abs(j) * w * 0.32, j * w);
      const c = shade * (0.72 + 0.28 * u) * (j === 0 ? 1.12 : 1);
      col.push(c, c, c);
    }
    if (i < N) for (let j = 0; j < 2; j++) {
      const a = i * 3 + j;
      idx.push(a, a + 1, a + 3, a + 1, a + 4, a + 3);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

// Leafy plant growing along +X (away from the belt), unit height 1.
function plantGeometry(nodes, leafLen, seed) {
  const m = new Merger();
  let r = seed * 100;
  const rnd = () => hash(r++);
  const X = new THREE.Vector3(1, 0, 0);
  const d = new THREE.Vector3(), n = new THREE.Vector3(), side = new THREE.Vector3();

  const stem = new THREE.CylinderGeometry(0.012, 0.024, 0.9, 5).rotateZ(-Math.PI / 2).translate(0.45, 0, 0);
  stem.setAttribute('color', new THREE.Float32BufferAttribute(
    new Array(stem.attributes.position.count * 3).fill(0.8), 3));
  m.add(stem);

  for (let k = 0; k < nodes; k++) {
    const h = nodes === 1 ? 0.8 : mix(0.16, 0.95, k / (nodes - 1));
    const top = k === nodes - 1;
    const count = nodes === 1 ? 2 : (top ? 4 : 3);
    for (let j = 0; j < count; j++) {
      const az = (j / count) * Math.PI * 2 + k * 1.05 + rnd() * 0.6;
      const el = mix(0.1, 0.55, h) + (rnd() - 0.5) * 0.4 + (top ? 0.3 : 0);
      const len = leafLen * mix(1.08, top ? 0.55 : 0.85, h) * (0.85 + rnd() * 0.3);
      d.set(Math.sin(el), Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az));
      n.copy(X).addScaledVector(d, -d.x).normalize();
      side.crossVectors(d, n);
      const f = new THREE.Matrix4().makeBasis(d, n, side)
        .setPosition(h + d.x * 0.03, d.y * 0.03, d.z * 0.03);
      m.add(leafGeometry(len, len * (0.56 + rnd() * 0.14), 0.18 + rnd() * 0.3, mix(0.5, 1.08, h)), f);
    }
  }
  return m.build();
}

// Tuft of tapered root ribbons along -X, unit length 1.
function rootGeometry(seed) {
  const pos = [], nor = [];
  for (let k = 0; k < 9; k++) {
    const az = hash(seed * 50 + k) * Math.PI * 2, spread = 0.1 + 0.3 * hash(seed * 70 + k);
    const len = 0.55 + 0.45 * hash(seed * 90 + k), wob = hash(seed * 30 + k) * 6;
    const at = (u) => [-u * len,
      Math.cos(az) * spread * u + 0.05 * Math.sin(u * 5 + wob) * u,
      Math.sin(az) * spread * u + 0.05 * Math.cos(u * 6 + wob) * u];
    const S = 4;
    for (let i = 0; i < S; i++) {
      const a = at(i / S), b = at((i + 1) / S);
      const wa = 0.022 * (1 - 0.75 * i / S), wb = 0.022 * (1 - 0.75 * (i + 1) / S);
      const wy = Math.cos(k * 1.3), wz = Math.sin(k * 1.3);
      const q = (p, w) => [p[0], p[1] + wy * w, p[2] + wz * w];
      const [a0, a1, b0, b1] = [q(a, -wa), q(a, wa), q(b, -wb), q(b, wb)];
      pos.push(...a0, ...a1, ...b1, ...a0, ...b1, ...b0);
      for (let v = 0; v < 6; v++) nor.push(0, -wz, wy);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  return g;
}

// ---------------------------------------------------------------------------
// Public API: mount the 3D module into a container element.
//   const handle = initLoop3D(element, {
//     autoRotate: true,       // slow orbit until the user interacts
//     pauseWhenHidden: true,  // stop rendering outside the viewport
//     labels: { seed: { key: 'loop.seedArea', text: 'Seedlings' }, ... },
//     ariaLabel: '3D model ...',
//   });
//   handle.dispose();
// With `driven: true` nothing runs by itself: the page renders single frames
// with handle.drive({ time, belt, pos, target, ... }) (see technology-film.html).
// Labels are HTML; `key` becomes data-i18n so the page's language switch
// translates them. Known label ids: seed, led, aero, belt, tank, harvest.
// ---------------------------------------------------------------------------
export function initLoop3D(container, opts = {}) {
  if (!container) throw new Error('initLoop3D: container element required');
  const driven          = opts.driven === true;
  const autoRotate      = opts.autoRotate      !== false && !driven;
  const pauseWhenHidden = opts.pauseWhenHidden !== false && !driven;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  // Phones and tablets: no post-processing
  const lite = window.matchMedia('(pointer: coarse)').matches;

  if (getComputedStyle(container).position === 'static') container.style.position = 'relative';
  container.style.overflow = 'hidden';
  const getW = () => Math.max(1, container.clientWidth);
  const getH = () => Math.max(1, container.clientHeight);

  // -------------------------------------------------------------------------
  // Renderer, camera, controls
  // -------------------------------------------------------------------------
  const renderer = new THREE.WebGLRenderer({ antialias: lite, powerPreference: 'high-performance' });
  let pixelRatio = Math.min(window.devicePixelRatio || 1, lite ? 1.5 : 1.75);
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(getW(), getH());
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.12;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;    // only static parts cast shadows
  renderer.shadowMap.needsUpdate = true;
  const canvas = renderer.domElement;
  canvas.style.cssText = 'display:block;width:100%;height:100%';
  if (opts.ariaLabel) {
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', opts.ariaLabel);
  }
  container.appendChild(canvas);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(32, getW() / getH(), 0.1, 80);

  // Plain wheel / two-finger scrolling must keep scrolling the page. Zoom only
  // on pinch (arrives as wheel + ctrlKey) or Ctrl/Cmd + wheel. Registered
  // before OrbitControls so it runs first.
  canvas.addEventListener('wheel', (e) => {
    if (!(e.ctrlKey || e.metaKey)) e.stopImmediatePropagation();
  }, { capture: true, passive: true });

  const controls = new OrbitControls(camera, canvas);
  // Touch: vertical swipes scroll the page, horizontal drags rotate, pinch zooms.
  canvas.style.touchAction = driven ? 'auto' : 'pan-y';
  controls.enabled = !driven;
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 1.6;
  controls.maxDistance = 16;
  controls.maxPolarAngle = Math.PI * 0.54;  // stay above the floor

  // Slow 360° orbit. Pauses on interaction and blends back 12 s later.
  const ORBIT_TARGET = new THREE.Vector3(0.6, 1.1, 0);
  const ORBIT_DURATION = 90, ORBIT_RESUME_DELAY = 12, ORBIT_BLEND = 2.5;
  let orbitOn = autoRotate && !reduceMotion;
  let orbitAngle = 0.5, orbitBlend = 1, idleSince = -1, time = 0;
  const fromPos = new THREE.Vector3(), fromTarget = new THREE.Vector3(), orbitPos = new THREE.Vector3();

  function orbitPosition(out) {
    // Distance that keeps the whole module in frame for this aspect ratio
    const tan = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
    const r = Math.min(14, Math.max(1.95 / tan, 4.05 / (tan * camera.aspect)) + 1.0);
    return out.set(ORBIT_TARGET.x + Math.sin(orbitAngle) * r, ORBIT_TARGET.y + r * 0.12,
      ORBIT_TARGET.z + Math.cos(orbitAngle) * r);
  }
  function resetCamera() {
    orbitPosition(camera.position);
    controls.target.copy(ORBIT_TARGET);
    controls.update();
  }
  resetCamera();
  let touched = false;
  controls.addEventListener('start', () => { touched = true; orbitOn = false; idleSince = -1; });
  controls.addEventListener('end', () => { idleSince = time; });

  function updateOrbit(dt) {
    if (!autoRotate || reduceMotion) return;
    if (!orbitOn && idleSince >= 0 && time - idleSince >= ORBIT_RESUME_DELAY) {
      orbitOn = true; idleSince = -1; orbitBlend = 0;
      fromPos.copy(camera.position); fromTarget.copy(controls.target);
      orbitAngle = Math.atan2(camera.position.x - ORBIT_TARGET.x, camera.position.z - ORBIT_TARGET.z);
    }
    if (!orbitOn) return;
    orbitAngle = (orbitAngle + (Math.PI * 2 / ORBIT_DURATION) * dt) % (Math.PI * 2);
    orbitBlend = Math.min(1, orbitBlend + dt / ORBIT_BLEND);
    const b = smooth(0, 1, orbitBlend);
    camera.position.lerpVectors(fromPos, orbitPosition(orbitPos), b);
    controls.target.lerpVectors(fromTarget, ORBIT_TARGET, b);
  }

  // -------------------------------------------------------------------------
  // Studio: backdrop, reflections, key light, floor
  // -------------------------------------------------------------------------
  function canvasTexture(w, h, draw, srgb = true) {
    const c = document.createElement('canvas');
    c.width = w; c.height = h;
    draw(c.getContext('2d'), w, h);
    const t = new THREE.CanvasTexture(c);
    if (srgb) t.colorSpace = THREE.SRGBColorSpace;
    return t;
  }

  scene.background = canvasTexture(64, 512, (g, w, h) => {
    const grad = g.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, '#0b0f0d');
    grad.addColorStop(0.55, '#2b3230');
    grad.addColorStop(0.75, '#1b211f');
    grad.addColorStop(1, '#0b0f0d');
    g.fillStyle = grad; g.fillRect(0, 0, w, h);
  });

  // Reflections for the metal parts: a dark room with a few softboxes
  {
    const room = new THREE.Scene();
    room.add(new THREE.Mesh(new THREE.BoxGeometry(20, 12, 20),
      new THREE.MeshBasicMaterial({ color: 0x23282a, side: THREE.BackSide })));
    const soft = (w, h, x, y, z, v) => {
      const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h),
        new THREE.MeshBasicMaterial({ color: new THREE.Color(v, v, v * 1.03), side: THREE.DoubleSide }));
      m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m);
    };
    soft(9, 4, 0, 5.8, 0, 5);
    soft(3, 7, 8, 1.5, 6, 6);
    soft(3, 7, -9, 1.5, 3, 4);
    soft(7, 3, -2, 2.5, -9, 4);
    const pmrem = new THREE.PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(room, 0.03).texture;
    pmrem.dispose();
    room.traverse(o => { if (o.isMesh) { o.geometry.dispose(); o.material.dispose(); } });
  }

  const key = new THREE.DirectionalLight(0xffffff, 1.7);
  key.position.set(4.5, 7, 6);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -5.5, right: 5.5, top: 4, bottom: -4, near: 1, far: 20 });
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.015;
  key.shadow.radius = 5;
  scene.add(key);

  const fadeDisc = (r, y, stops, blending) => {
    const tex = canvasTexture(256, 256, (g, w) => {
      const grad = g.createRadialGradient(w / 2, w / 2, 0, w / 2, w / 2, w / 2);
      for (const [o, c] of stops) grad.addColorStop(o, c);
      g.fillStyle = grad; g.fillRect(0, 0, w, w);
    });
    const m = new THREE.Mesh(new THREE.PlaneGeometry(r * 2, r * 2), blending
      ? new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false, blending })
      : new THREE.MeshStandardMaterial({ map: tex, transparent: true, depthWrite: false, roughness: 0.7, envMapIntensity: 0.5 }));
    m.rotation.x = -Math.PI / 2;
    m.position.y = y;
    scene.add(m);
    return m;
  };
  const floor = fadeDisc(9, Y_FLOOR, [[0, 'rgba(74,82,80,1)'], [0.45, 'rgba(58,66,64,.9)'], [1, 'rgba(40,46,44,0)']]);
  floor.receiveShadow = true;
  floor.renderOrder = -2;
  // Light of the LED ladders spilling onto the floor
  const glow = fadeDisc(1, Y_FLOOR + 0.004, [[0, 'rgba(255,170,235,.34)'], [0.5, 'rgba(230,120,215,.12)'], [1, 'rgba(200,90,200,0)']], THREE.AdditiveBlending);
  glow.scale.set(4.6, 2.1, 1);
  glow.renderOrder = -1;

  // -------------------------------------------------------------------------
  // Materials. `lit` adds the LED light: every fragment in a gap between two
  // loops is lit from the nearest LED ladder; the belt blocks the light, so
  // the inside of a loop only gets a faint cool fill.
  // inner: how much of the studio light reaches the material inside a loop.
  // bend: local curvature along world Y (+ leaves reach up, - roots droop).
  // -------------------------------------------------------------------------
  const uTime = { value: 0 };
  function lit(mat, { gain = 1, wrap = 0.15, bend = 0, sway = 0, inner = 0.3 } = {}) {
    const f = (x) => x.toFixed(4);
    mat.onBeforeCompile = (sh) => {
      sh.uniforms.uTime = uTime;
      sh.vertexShader = sh.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vW;\nuniform float uTime;')
        .replace('#include <begin_vertex>', `#include <begin_vertex>
          #if defined(USE_INSTANCING) && ${bend || sway ? 1 : 0}
            vec3 sx = instanceMatrix[0].xyz;
            float len2 = dot(sx, sx);
            float ext = position.x * position.x;
            // world up in instance space (instances are uniformly scaled)
            vec3 up = vec3(instanceMatrix[0].y, instanceMatrix[1].y, instanceMatrix[2].y) / sqrt(len2);
            transformed += up * ext * ${f(bend)};
            vec3 ip = instanceMatrix[3].xyz;
            transformed.yz += ext * ${f(sway)} * vec2(
              sin(uTime * 1.3 + ip.y * 5.0 + ip.z * 9.0), cos(uTime * 1.1 + ip.x * 4.0 + ip.z * 7.0));
          #endif`)
        .replace('#include <project_vertex>', `#include <project_vertex>
          vec4 wp = vec4(transformed, 1.0);
          #ifdef USE_INSTANCING
            wp = instanceMatrix * wp;
          #endif
          vW = (modelMatrix * wp).xyz;`);
      sh.fragmentShader = sh.fragmentShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vW;')
        .replace('#include <emissivemap_fragment>', `#include <emissivemap_fragment>
          {
            vec3 wn = inverseTransformDirection(normal, viewMatrix);
            float k = clamp(floor((vW.x + ${f(WIDTH / 2)}) / ${f(LOOP_W)} + 0.5), 0.0, ${f(LOOPS)});
            float dx = vW.x + ${f(WIDTH / 2)} - k * ${f(LOOP_W)};
            float open = 1.0 - smoothstep(${f(R_BOT - 0.002)}, ${f(R_BOT + 0.004)}, abs(dx));
            // beyond the two outer ladders nothing blocks the light
            if ((k < 0.5 && dx < 0.0) || (k > ${f(LOOPS - 0.5)} && dx > 0.0)) open = 1.0;
            // above the pulleys and below the belt the LEDs are not visible
            open *= 1.0 - smoothstep(${f(LED_Y1)}, ${f(HEIGHT + 0.1)}, vW.y);
            open *= smoothstep(${f(Y_BELT - 0.03)}, ${f(Y_BELT + 0.005)}, vW.y);
            vec3 toLed = vec3(-dx,
              clamp(vW.y, ${f(LED_Y0)}, ${f(LED_Y1)}) - vW.y,
              clamp(vW.z, ${f(-BELT_W / 2)}, ${f(BELT_W / 2)}) - vW.z);
            float dist = length(toLed) + 1e-3;
            float nl = dot(wn, toLed / dist);
            nl = max(0.0, (nl + ${f(wrap)}) / ${f(1 + wrap)});
            float att = 1.0 / (1.0 + dist * dist * 9.0);
            totalEmissiveRadiance += diffuseColor.rgb * vec3(1.0, 0.55, 0.91) * open * nl * att * ${f(1.25 * gain)};
            // spray chamber: faint cool light inside the loops
            float inside = (1.0 - open) * step(abs(vW.x), ${f(WIDTH / 2)}) * step(abs(vW.z), ${f(DEPTH / 2 + 0.005)})
              * step(${f(Y_BELT)}, vW.y) * step(vW.y, ${f(HEIGHT - 0.02)});
            diffuseColor.rgb *= mix(1.0, ${f(inner)}, inside);   // little studio light gets in
            totalEmissiveRadiance += diffuseColor.rgb * vec3(0.5, 0.76, 1.0) * inside * 0.3;
          }`);
    };
    mat.customProgramCacheKey = () => `lit|${gain}|${wrap}|${bend}|${sway}|${inner}`;
    return mat;
  }
  const std = (color, metalness, roughness, extra) => new THREE.MeshStandardMaterial({ color, metalness, roughness, ...extra });

  const steelMat  = lit(std(0xaeb4b8, 0.85, 0.36), { gain: 0.5 });
  const darkMat   = lit(std(0x2a2f31, 0.6, 0.45), { gain: 0.6 });
  const whiteMat  = lit(std(0xd6d9da, 0.1, 0.5), { gain: 0.6 });
  const yellowMat = std(0xe8b800, 0, 0.45);
  const accentMat = std(0x00a848, 0.1, 0.45);
  const glassMat  = std(0xcfe6f2, 0.1, 0.08, { transparent: true, opacity: 0.09, depthWrite: false });

  const root = new THREE.Group();
  scene.add(root);
  const addMesh = (geo, mat, cast = true) => {
    const m = new THREE.Mesh(geo, mat);
    m.castShadow = cast; m.receiveShadow = true;
    root.add(m);
    return m;
  };

  // -------------------------------------------------------------------------
  // Static construction, merged per material
  // -------------------------------------------------------------------------
  const steel = new Merger(), dark = new Merger(), white = new Merger(), yellow = new Merger(), accent = new Merger();
  const glass = new Merger();
  const zF = DEPTH / 2 + 0.1, zB = -zF;         // front and rear frame planes

  // Frame: columns in line with the LED gaps, beams, bracing on the rear
  const FRAME_H = HEIGHT + 0.16;
  const cols = [0, 2, 4, 6].map(ledX);
  for (const x of cols) for (const z of [zF, zB]) {
    steel.box(0.055, FRAME_H - Y_FLOOR, 0.055, x, (FRAME_H + Y_FLOOR) / 2, z);
    steel.box(0.13, 0.014, 0.13, x, Y_FLOOR + 0.007, z);
  }
  for (const z of [zF, zB]) steel.box(WIDTH + 0.055, 0.07, 0.05, 0, FRAME_H, z);
  steel.box(WIDTH, 0.05, 0.04, 0, HEIGHT / 2, zB - 0.02);
  for (const x of cols) steel.box(0.05, 0.07, 2 * zF, x, FRAME_H, 0);
  for (let b = 0; b < 3; b++) for (const [y0, y1] of [[0.02, HEIGHT / 2], [HEIGHT / 2, FRAME_H - 0.05]]) {
    const up = (b + (y0 > 1 ? 1 : 0)) % 2 === 0;
    steel.rod(0.018, cols[b], up ? y0 : y1, zB - 0.036, cols[b + 1], up ? y1 : y0, zB - 0.036, 8);
  }

  // Nutrient tank under the module, with doors
  const TANK_D = DEPTH + 0.02, tankTop = Y_BELT - 0.05;
  white.box(WIDTH - 0.06, tankTop - Y_FLOOR - 0.08, TANK_D, 0, (tankTop + Y_FLOOR + 0.08) / 2, 0);
  dark.box(WIDTH - 0.16, 0.08, TANK_D - 0.1, 0, Y_FLOOR + 0.04, 0);
  steel.box(WIDTH, 0.03, TANK_D + 0.04, 0, tankTop, 0);
  for (let i = 1; i < LOOPS; i++) dark.box(0.006, 0.36, TANK_D + 0.004, ledX(i), (tankTop + Y_FLOOR + 0.06) / 2, 0);
  for (let i = 0; i < LOOPS; i++) {
    dark.box(0.012, 0.1, TANK_D + 0.03, loopX(i) - 0.33, -0.2, 0);
  }

  // Intake and outlet tables with end rollers
  for (const s of [-1, 1]) {
    const xe = s < 0 ? X_IN : X_OUT, xi = s * WIDTH / 2, L = Math.abs(xe - xi);
    for (const z of [-1, 1]) {
      steel.box(L, 0.1, 0.03, (xe + xi) / 2, Y_BELT - 0.065, z * (BELT_W / 2 + 0.03));
      steel.box(0.05, Y_BELT - 0.1 - Y_FLOOR, 0.05, xe - s * 0.12, (Y_BELT - 0.1 + Y_FLOOR) / 2, z * (BELT_W / 2 + 0.03));
    }
    steel.rod(0.045, xe, Y_BELT - 0.055, -BELT_W / 2, xe, Y_BELT - 0.055, BELT_W / 2, 20);
    dark.rod(0.018, xe, Y_BELT - 0.055, -BELT_W / 2 - 0.06, xe, Y_BELT - 0.055, BELT_W / 2 + 0.06);
  }

  // Loops: pulley, drive, spray manifold, side panels, nutrient hose
  const nozzles = [];
  const NOZZLE_Y = [0.42, 0.8, 1.18, 1.56, 1.94, 2.3], NOZZLE_Z = [-0.4, 0, 0.4];
  for (let i = 0; i < LOOPS; i++) {
    const cx = loopX(i);
    steel.rod(R_TOP - 0.02, cx, Y_TOP, -BELT_W / 2 + 0.03, cx, Y_TOP, BELT_W / 2 - 0.03, 48);
    dark.rod(R_TOP * 0.62, cx, Y_TOP, BELT_W / 2 - 0.04, cx, Y_TOP, BELT_W / 2 - 0.02, 40);
    steel.rod(0.045, cx, Y_TOP, -BELT_W / 2, cx, Y_TOP, BELT_W / 2 + 0.03, 20);
    // drive on the rear
    dark.rod(0.022, cx, Y_TOP, zB + 0.05, cx, Y_TOP, -BELT_W / 2);
    steel.box(0.15, 0.17, 0.07, cx, Y_TOP, zB + 0.05);
    steel.rod(0.036, cx, Y_TOP - 0.08, zB + 0.05, cx, Y_TOP - 0.29, zB + 0.05, 20);
    dark.rod(0.038, cx, Y_TOP - 0.29, zB + 0.05, cx, Y_TOP - 0.32, zB + 0.05, 20);

    // manifold: one riser per nozzle column
    for (const z of NOZZLE_Z) {
      white.rod(0.012, cx, Y_BELT, z, cx, 2.36, z, 10);
      for (const y of NOZZLE_Y) for (const d of [-1, 1]) nozzles.push([cx, y, z, d]);
    }
    white.rod(0.016, cx, 0.12, -0.45, cx, 0.12, 0.45, 10);

    // side panels follow the belt: slim between the runs, flared at the U-turns
    const e = 0.012, sh = new THREE.Shape();
    const xo = LOOP_W / 2 - 0.004, r = R_BOT + e;
    sh.moveTo(-xo, Y_BELT - e);
    sh.absarc(-LOOP_W / 2, Y_BOT, r, -Math.PI / 2 + 0.02, 0, false);
    sh.lineTo(-R_TOP + e, Y_TOP);
    sh.absarc(0, Y_TOP, R_TOP - e, Math.PI, 0, true);
    sh.lineTo(R_TOP - e, Y_BOT);
    sh.absarc(LOOP_W / 2, Y_BOT, r, Math.PI, 1.5 * Math.PI - 0.02, false);
    sh.closePath();
    white.add(new THREE.ExtrudeGeometry(sh, { depth: 0.012, bevelEnabled: false, curveSegments: 20 }),
      new THREE.Matrix4().makeTranslation(cx, 0, -DEPTH / 2 - 0.012));
    glass.add(new THREE.ShapeGeometry(sh, 20), new THREE.Matrix4().makeTranslation(cx, 0, DEPTH / 2));

    // hose from the supply line on the floor to the manifold
    const hose = new THREE.CatmullRomCurve3([
      [cx + 0.16, Y_FLOOR + 0.05, zB - 0.55], [cx + 0.14, Y_FLOOR + 0.04, zB - 0.3],
      [cx + 0.02, Y_FLOOR + 0.1, zB - 0.1], [cx, -0.18, -TANK_D / 2 - 0.02], [cx, -0.16, -TANK_D / 2 + 0.05],
    ].map(p => new THREE.Vector3(...p)));
    yellow.add(new THREE.TubeGeometry(hose, 20, 0.018, 8));
  }
  yellow.rod(0.03, -WIDTH / 2, Y_FLOOR + 0.05, zB - 0.55, WIDTH / 2 + 0.1, Y_FLOOR + 0.05, zB - 0.55, 14);

  // Nozzles
  {
    const g = new THREE.ConeGeometry(0.013, 0.035, 10).rotateZ(-Math.PI / 2);
    for (const [x, y, z, d] of nozzles) {
      dark.add(g.clone(), new THREE.Matrix4().makeRotationY(d > 0 ? 0 : Math.PI).setPosition(x + d * 0.026, y, z));
    }
    g.dispose();
  }

  // LED ladders between the loops and at both ends
  const bars = [];
  const BAR_STEP = 0.16;
  for (let k = 0; k <= LOOPS; k++) {
    const x = ledX(k);
    for (const z of [-1, 1]) steel.box(0.022, LED_Y1 - LED_Y0 + 0.36, 0.022, x, (LED_Y1 + LED_Y0) / 2 + 0.16, z * (BELT_W / 2 - 0.01));
    for (let y = LED_Y0; y <= LED_Y1 + 1e-6; y += BAR_STEP) bars.push([x, y]);
  }
  for (const [x, y] of bars) steel.box(0.014, 0.022, BELT_W - 0.04, x, y, 0);
  const barMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.4, 2.75, 3.3) });
  const barMesh = new THREE.InstancedMesh(new THREE.BoxGeometry(0.03, 0.013, BELT_W - 0.1), barMat, bars.length);
  bars.forEach(([x, y], i) => barMesh.setMatrixAt(i, new THREE.Matrix4().makeTranslation(x, y, 0)));
  barMesh.frustumCulled = false;
  root.add(barMesh);

  // Harvest station: crate next to the belt end, robot behind it
  const CRATE_X = X_OUT + 0.42, ROBOT_X = X_OUT + 1.08, SHOULDER_Y = 0.42;
  const CRATE_Y = -0.12;                        // inner bottom of the crate
  dark.box(0.4, CRATE_Y - Y_FLOOR - 0.02, BELT_W - 0.1, CRATE_X, (CRATE_Y + Y_FLOOR - 0.02) / 2, 0);
  accent.box(0.46, 0.02, BELT_W + 0.06, CRATE_X, CRATE_Y - 0.01, 0);
  for (const s of [-1, 1]) {
    accent.box(0.02, 0.13, BELT_W + 0.06, CRATE_X + s * 0.22, CRATE_Y + 0.065, 0);
    accent.box(0.46, 0.13, 0.02, CRATE_X, CRATE_Y + 0.065, s * (BELT_W / 2 + 0.03));
  }
  dark.box(0.34, 0.04, 0.34, ROBOT_X, Y_FLOOR + 0.02, 0);
  white.rod(0.095, ROBOT_X, Y_FLOOR + 0.04, 0, ROBOT_X, SHOULDER_Y - 0.1, 0, 28);
  dark.rod(0.1, ROBOT_X, SHOULDER_Y - 0.14, 0, ROBOT_X, SHOULDER_Y - 0.11, 0, 28);

  addMesh(steel.build(), steelMat);
  addMesh(dark.build(), darkMat);
  addMesh(white.build(), whiteMat);
  addMesh(yellow.build(), yellowMat);
  addMesh(accent.build(), accentMat);
  const glassMesh = addMesh(glass.build(), glassMat, false);
  glassMesh.renderOrder = 5;

  // -------------------------------------------------------------------------
  // Belt: perforated plates; the texture scrolls with the plants
  // -------------------------------------------------------------------------
  const beltTex = canvasTexture(256, 256, (g, w) => {
    g.fillStyle = '#dfe1e2'; g.fillRect(0, 0, w, w);
    g.fillStyle = '#5d6366';
    for (let a = 0; a < 5; a++) for (let b = 0; b < 5; b++) {
      if (a === 2 && b === 2) continue;
      g.beginPath();
      g.ellipse((a + 0.5) * w / 5, (b + 0.5) * w / 5, 5.5, 8, 0, 0, Math.PI * 2);
      g.fill();
    }
    g.fillStyle = '#8b9194'; g.beginPath(); g.arc(w / 2, w / 2, 27, 0, 7); g.fill();
    g.fillStyle = '#23282a'; g.beginPath(); g.arc(w / 2, w / 2, 20, 0, 7); g.fill();
    g.fillStyle = '#8f9598'; g.fillRect(0, 0, 4, w);     // joint between plates
    g.fillStyle = '#f6f7f7'; g.fillRect(4, 0, 3, w);
  });
  beltTex.wrapS = beltTex.wrapT = THREE.RepeatWrapping;
  beltTex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy());
  {
    const pos = [], nor = [], uv = [], idx = [], p = {};
    const stations = [];
    for (const g of PATH.segs) {
      const n = g.r === undefined ? 1 : Math.ceil(Math.abs(g.a1 - g.a0) / (Math.PI / 28));
      for (let i = 0; i < n; i++) stations.push(g.s0 + g.len * i / n);
    }
    stations.push(PATH.length);
    const h = BELT_T / 2, w = BELT_W / 2;
    // four faces: plant side, root side, front edge, rear edge
    const faces = [[h, -w, h, w, 1, 0], [-h, w, -h, -w, -1, 0], [h, w, -h, w, 0, 1], [-h, -w, h, -w, 0, -1]];
    for (const [o0, z0, o1, z1, no, nz] of faces) {
      const base = pos.length / 3;
      stations.forEach((s, i) => {
        samplePath(s, p);
        const nx = -p.ty, ny = p.tx;
        pos.push(p.x + nx * o0, p.y + ny * o0, z0, p.x + nx * o1, p.y + ny * o1, z1);
        nor.push(nx * no, ny * no, nz, nx * no, ny * no, nz);
        uv.push(s / PITCH, z0 / LANE_W + 0.5, s / PITCH, z1 / LANE_W + 0.5);
        if (i) { const b = base + i * 2; idx.push(b - 2, b - 1, b, b - 1, b + 1, b); }
      });
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
    g.setIndex(idx);
    addMesh(g, lit(std(0xffffff, 0.05, 0.5, { map: beltTex }), { gain: 1.0 }));
  }

  // -------------------------------------------------------------------------
  // Plants and roots. Every frame each plant is written into the instanced
  // mesh of its growth stage, so it grows while it travels along the belt.
  // -------------------------------------------------------------------------
  const PLANTS = ROWS * LANES;
  const leafMat = lit(std(0xffffff, 0, 0.55, { vertexColors: true, side: THREE.DoubleSide, envMapIntensity: 0.55 }),
    { gain: 1.3, wrap: 0.6, bend: 0.22, sway: reduceMotion ? 0 : 0.035 });
  const rootMat = lit(std(0xf3ead6, 0, 0.9, { side: THREE.DoubleSide }), { bend: -0.55, wrap: 0.6, inner: 0.85 });
  const VARIANTS = 3;
  const STAGES = [
    { nodes: 1, leaf: 0.62 },                   // seedling: two seed leaves
    { nodes: 3, leaf: 0.62 },
    { nodes: 5, leaf: 0.56 },                   // ready for harvest
  ];
  const plantMeshes = STAGES.map((st, a) => Array.from({ length: VARIANTS }, (_, v) => {
    const m = new THREE.InstancedMesh(plantGeometry(st.nodes, st.leaf, a * 10 + v + 1), leafMat, PLANTS);
    m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    m.setColorAt(0, new THREE.Color());
    m.instanceColor.setUsage(THREE.DynamicDrawUsage);
    m.frustumCulled = false;
    m.receiveShadow = true;
    root.add(m);
    return m;
  }));
  const rootMeshes = Array.from({ length: VARIANTS }, (_, v) => {
    const m = new THREE.InstancedMesh(rootGeometry(v + 1), rootMat, PLANTS);
    m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    m.frustumCulled = false;
    root.add(m);
    return m;
  });

  // Flowers and fruit for the crop change in the film (off on the homepage)
  const extras = {};
  for (const [id, n, h0, h1, out] of [['flower', 5, 0.98, 1.12, 0.2], ['fruit', 5, 0.42, 0.86, 0.3]]) {
    const g = new Merger();
    const part = (geo, hex, x, y, z) => {
      const c = new THREE.Color(hex), count = geo.attributes.position.count;
      geo.setAttribute('color', new THREE.Float32BufferAttribute(Array.from({ length: count }, () => [c.r, c.g, c.b]).flat(), 3));
      g.add(geo, new THREE.Matrix4().makeTranslation(x, y, z));
    };
    for (let k = 0; k < n; k++) {
      const a = k / n * 6.283 + 0.4, x = mix(h0, h1, hash(k + 3)), y = Math.cos(a) * out, z = Math.sin(a) * out;
      if (id === 'flower') {
        part(new THREE.CylinderGeometry(0.135, 0.1, 0.02, 9).rotateZ(-Math.PI / 2), 0xffffff, x, y, z);
        part(new THREE.SphereGeometry(0.06, 8, 5), 0xf2b705, x + 0.02, y, z);
      } else part(new THREE.SphereGeometry(0.095, 10, 8), 0xe0301e, x, y, z);
    }
    const m = new THREE.InstancedMesh(g.build(), leafMat, driven ? PLANTS : 1);
    m.setColorAt(0, new THREE.Color());
    m.instanceColor.array.fill(1);
    m.count = 0; m.visible = driven; m.frustumCulled = false;
    root.add(m);
    extras[id] = m;
  }
  let extra = null, cropScale = 1;

  const YOUNG = new THREE.Color(0x9cc63a), MATURE = new THREE.Color(0x3f8a2c);
  const tint = new THREE.Color();
  // Column-major uniform-scale matrix: X = plant axis (nx, ny), Z = belt width,
  // twisted by `a` around the plant axis.
  function writeMatrix(arr, i, x, y, z, nx, ny, a, s) {
    const c = Math.cos(a) * s, d = Math.sin(a) * s, o = i * 16;
    arr[o] = nx * s;      arr[o + 1] = ny * s;     arr[o + 2] = 0;      arr[o + 3] = 0;
    arr[o + 4] = -ny * c; arr[o + 5] = nx * c;     arr[o + 6] = d;      arr[o + 7] = 0;
    arr[o + 8] = ny * d;  arr[o + 9] = -nx * d;    arr[o + 10] = c;     arr[o + 11] = 0;
    arr[o + 12] = x;      arr[o + 13] = y;         arr[o + 14] = z;     arr[o + 15] = 1;
  }
  const plantHeight = (g) => 0.028 + 0.115 * Math.pow(g, 0.85);
  const pathPoint = {};

  function putPlant(id, x, y, z, nx, ny, growth, grow = 1) {
    const h1 = hash(id), h2 = hash(id + 0.37), h3 = hash(id + 0.71);
    const g = growth + (h3 - 0.5) * 0.07;       // neighbours switch stage at different times
    const stage = g < 0.14 ? 0 : g < 0.46 ? 1 : 2;
    const m = plantMeshes[stage][(h1 * VARIANTS) | 0];
    const i = m.count++;
    const o = BELT_T / 2;
    writeMatrix(m.instanceMatrix.array, i, x + nx * o, y + ny * o, z, nx, ny, h2 * 6.283,
      Math.max(1e-4, plantHeight(growth) * (0.86 + h1 * 0.28) * grow * cropScale));
    if (extra && stage === 2) {
      const e = extras[extra];
      if (e.count < e.instanceMatrix.count) e.instanceMatrix.array.set(m.instanceMatrix.array.subarray(i * 16, i * 16 + 16), e.count++ * 16);
    }
    tint.lerpColors(YOUNG, MATURE, Math.min(1, growth * 1.2)).multiplyScalar(0.85 + h2 * 0.3);
    tint.toArray(m.instanceColor.array, i * 3);
  }

  function updatePlants(belt) {
    const shift = Math.floor(belt), phase = belt - shift;
    for (const st of plantMeshes) for (const m of st) m.count = 0;
    for (const m of rootMeshes) m.count = 0;
    for (const id in extras) extras[id].count = 0;
    for (let r = 0; r < ROWS; r++) {
      const s = (r + phase) * PITCH, growth = (r + phase) / ROWS;
      const p = samplePath(s, pathPoint), nx = -p.ty, ny = p.tx;
      const enter = smooth(0, 1, r + phase);
      for (let l = 0; l < LANES; l++) {
        const id = (r - shift) * LANES + l, z = (l + 0.5) * LANE_W - BELT_W / 2;
        putPlant(id, p.x, p.y, z, nx, ny, growth, enter);
        const h = hash(id + 0.13), m = rootMeshes[(h * VARIANTS) | 0];
        // Roots stay short where the belt runs horizontally, outside the spray chamber
        const room = p.y > Y_TOP ? 1 : smooth(0.75, 0.1, ny);
        const len = (0.03 + 0.11 * Math.pow(growth, 0.6) * mix(0.75, 1.1, h)) * mix(0.25, 1, room);
        writeMatrix(m.instanceMatrix.array, m.count++, p.x - nx * BELT_T / 2, p.y - ny * BELT_T / 2, z,
          nx, ny, h * 6.283, Math.max(1e-4, len * enter));
      }
    }
    // Harvested plants: the row in the gripper and the rows in the crate
    if (rowInGripper.on) for (let l = 0; l < LANES; l++) {
      putPlant((ROWS - shift) * LANES + l, rowInGripper.x, rowInGripper.y, (l + 0.5) * LANE_W - BELT_W / 2, 0, 1, 1);
    }
    for (let c = 0; c < 3; c++) for (let l = 0; l < LANES; l++) {
      putPlant(9000 + c * 10 + l, CRATE_X + (c - 1) * 0.13, CRATE_Y + 0.01, (l + 0.5) * LANE_W * 0.97 - BELT_W * 0.485, 0, 1, 1);
    }
    for (const st of plantMeshes) for (const m of st) {
      m.instanceMatrix.needsUpdate = true; m.instanceColor.needsUpdate = true;
    }
    for (const m of rootMeshes) m.instanceMatrix.needsUpdate = true;
    if (extra) extras[extra].instanceMatrix.needsUpdate = true;
    beltTex.offset.x = 0.5 - phase;           // planting holes sit under the plants
  }

  // -------------------------------------------------------------------------
  // Harvest robot: planar two-link arm. One cycle = one plant row, in sync
  // with the belt: the gripper closes exactly when a row reaches the end.
  // -------------------------------------------------------------------------
  const L1 = 0.68, L2 = 0.68;
  const rowInGripper = { on: false, x: 0, y: 0 };
  const upperArm = new THREE.Group(), foreArm = new THREE.Group(), gripper = new THREE.Group();
  {
    const link = (len, r0, r1) => new Merger()
      .add(new THREE.CylinderGeometry(r1, r0, len, 20).rotateZ(-Math.PI / 2).translate(len / 2, 0, 0))
      .rod(r0 * 1.25, 0, 0, -0.085, 0, 0, 0.085, 24).build();
    const joint = (r) => new Merger().rod(r, 0, 0, -0.1, 0, 0, 0.1, 24).build();
    upperArm.position.set(ROBOT_X, SHOULDER_Y, 0);
    upperArm.add(new THREE.Mesh(link(L1, 0.062, 0.05), whiteMat), new THREE.Mesh(joint(0.05), accentMat));
    foreArm.position.x = L1;
    foreArm.add(new THREE.Mesh(link(L2, 0.05, 0.034), whiteMat), new THREE.Mesh(joint(0.04), accentMat));
    upperArm.add(foreArm);
    const g = new Merger().rod(0.03, 0, 0, -0.07, 0, 0, 0.07, 16)
      .box(0.03, 0.05, BELT_W, -0.045, 0, 0);
    for (let l = 0; l <= LANES; l++) g.box(0.1, 0.012, 0.014, -0.1, -0.012, l * LANE_W * 0.98 - BELT_W * 0.49);
    gripper.add(new THREE.Mesh(g.build(), darkMat));
    root.add(upperArm, gripper);
  }
  const GRIP_DX = 0.12;                          // row position relative to the wrist
  function updateRobot(phase) {
    const pick = [X_OUT, Y_BELT + 0.02], drop = [CRATE_X, CRATE_Y + 0.03], lift = 0.42;
    // lift → carry → lower → (release) → lift → return → lower onto next row
    const carry = smooth(0.08, 0.42, phase) - smooth(0.6, 0.92, phase);
    const high = smooth(0, 0.16, phase) * (1 - smooth(0.34, 0.5, phase))
      + smooth(0.54, 0.68, phase) * (1 - smooth(0.84, 1, phase));
    const x = mix(pick[0], drop[0], carry), y = mix(pick[1], drop[1], carry) + lift * high;
    rowInGripper.on = phase < 0.52; rowInGripper.x = x; rowInGripper.y = y;

    const wx = x + GRIP_DX, wy = y + 0.02;
    gripper.position.set(wx, wy, 0);
    const dx = wx - ROBOT_X, dy = wy - SHOULDER_Y, D = Math.min(L1 + L2 - 1e-3, Math.hypot(dx, dy));
    const a = Math.atan2(dy, dx), b = Math.acos((L1 * L1 + D * D - L2 * L2) / (2 * L1 * D));
    const c = Math.acos((L1 * L1 + L2 * L2 - D * D) / (2 * L1 * L2));
    upperArm.rotation.z = a - b;                 // elbow up
    foreArm.rotation.z = Math.PI - c;
  }

  // -------------------------------------------------------------------------
  // Spray mist: one point cloud, animated on the GPU
  // -------------------------------------------------------------------------
  const PER_NOZZLE = lite ? 12 : 22;
  const mistMat = new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    uniforms: { uTime, uLevel: { value: 1 }, uPx: { value: 1 } },
    vertexShader: `
      attribute vec4 seed;   // direction, start offset, angle, spread
      uniform float uTime, uPx;
      varying float vA;
      void main() {
        float u = fract(seed.y + uTime * (0.5 + 0.3 * seed.w));
        float spread = 0.13 * u * sqrt(seed.w);
        vec3 p = position + vec3(seed.x * (0.04 + 0.19 * (1.0 - (1.0 - u) * (1.0 - u))),
          spread * cos(seed.z) - 0.03 * u * u, spread * sin(seed.z));
        vA = smoothstep(0.0, 0.08, u) * (1.0 - u);
        vec4 mv = modelViewMatrix * vec4(p, 1.0);
        gl_PointSize = uPx * mix(0.016, 0.1, u) / -mv.z;
        gl_Position = projectionMatrix * mv;
      }`,
    fragmentShader: `
      uniform float uLevel;
      varying float vA;
      void main() {
        float d = length(gl_PointCoord - 0.5) * 2.0;
        float a = max(0.0, 1.0 - d);
        gl_FragColor = vec4(vec3(0.62, 0.84, 1.0) * a * a * vA * uLevel * 0.95, 1.0);
      }`,
  });
  {
    const pos = [], seed = [];
    for (const [x, y, z, d] of nozzles) for (let i = 0; i < PER_NOZZLE; i++) {
      pos.push(x, y, z);
      seed.push(d, Math.random(), Math.random() * 6.283, Math.random());
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('seed', new THREE.Float32BufferAttribute(seed, 4));
    const mist = new THREE.Points(g, mistMat);
    mist.frustumCulled = false;
    mist.renderOrder = 4;
    root.add(mist);
  }

  // -------------------------------------------------------------------------
  // Labels: HTML callouts with a leader line. When two would overlap, the
  // later one in this list is hidden.
  // -------------------------------------------------------------------------
  const ANCHORS = {
    seed:    { at: [X_IN + 0.3, Y_BELT + 0.05, 0], rise: 74 },
    harvest: { at: [X_OUT + 0.5, 0.3, 0], rise: 128 },
    led:     { at: [ledX(4), LED_Y1, BELT_W / 2 - 0.05], rise: 78 },
    aero:    { at: [loopX(1), 1.56, 0.45], rise: 0, frontOnly: true },
    belt:    { at: [loopX(1), HEIGHT, BELT_W / 2 - 0.1], rise: 58 },
    tank:    { at: [loopX(3), -0.24, TANK_D / 2], rise: 0, frontOnly: true },
  };
  Object.assign(ANCHORS, opts.anchors);        // more or other anchor points
  const labels = [];
  const riseScale = getW() < 600 ? 0.55 : 1;
  const labelLayer = document.createElement('div');
  labelLayer.className = 'loop3d-labels';
  for (const id of Object.keys(ANCHORS)) {
    const def = opts.labels && opts.labels[id];
    if (!def) continue;
    const el = document.createElement('div');
    el.className = 'loop3d-label';
    const text = document.createElement('span');
    text.textContent = def.text;
    if (def.key) text.dataset.i18n = def.key;
    const line = document.createElement('i');
    el.style.setProperty('--rise', ANCHORS[id].rise * riseScale + 'px');
    el.append(text, line);
    labelLayer.appendChild(el);
    labels.push({ id, el, text, ...ANCHORS[id], rise: ANCHORS[id].rise * riseScale, at: new THREE.Vector3(...ANCHORS[id].at) });
  }
  container.appendChild(labelLayer);
  const ndc = new THREE.Vector3();
  function updateLabels(only) {
    const W = getW(), H = getH(), placed = [];
    for (const l of labels) l.w = l.text.offsetWidth;      // read all sizes before writing styles
    for (const l of labels) {
      ndc.copy(l.at).project(camera);
      const x = (ndc.x + 1) / 2 * W, y = (1 - ndc.y) / 2 * H, h = 30;
      const top = y - l.rise - h - 4;
      let show = ndc.z < 1 && x > 6 && x < W - 6 && top > 4 && y < H - (driven ? 6 : 56) && (!only || only.includes(l.id)) && !(l.frontOnly && camera.position.z < 1);
      // keep the text inside the frame, the leader stays on its anchor
      const half = l.w / 2 + 8;
      const shift = Math.min(0, W - half - x) + Math.max(0, half - x);
      const box = [x + shift - half, top - 6, x + shift + half, top + h + 6];
      if (show && placed.some(p => box[0] < p[2] && box[2] > p[0] && box[1] < p[3] && box[3] > p[1])) show = false;
      if (show) placed.push(box);
      l.el.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`;
      l.text.style.setProperty('--shift', shift.toFixed(1) + 'px');
      l.el.classList.toggle('on', show);
    }
  }

  // Optional UI hook for pages that provide a #btn-reset button
  const btnReset = document.getElementById('btn-reset');
  if (btnReset) btnReset.addEventListener('click', resetCamera);

  // -------------------------------------------------------------------------
  // Post-processing: antialiasing and a soft glow around the LED bars
  // -------------------------------------------------------------------------
  let composer = null, bloom = null;
  if (!lite) {
    composer = new EffectComposer(renderer, new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }));
    composer.addPass(new RenderPass(scene, camera));
    bloom = new UnrealBloomPass(new THREE.Vector2(getW(), getH()), 0.22, 0.45, 1.0);
    composer.addPass(bloom);
    composer.addPass(new OutputPass());
  }
  function resize() {
    const w = getW(), h = getH();
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(pixelRatio);
    renderer.setSize(w, h);
    if (composer) { composer.setPixelRatio(pixelRatio); composer.setSize(w, h); }
    mistMat.uniforms.uPx.value = h * pixelRatio / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    if (driven) { if (opts.onResize) opts.onResize(); } else if (!touched) resetCamera();
  }

  // Slow device: lower the resolution step by step, then drop the glow
  let slowFrames = 0, frames = 0;
  function adaptQuality(rawDt) {
    if (rawDt > 0.25) return;                    // tab switch or similar
    frames++;
    if (rawDt > 1 / 34) slowFrames++;
    if (frames < 90) return;
    if (slowFrames > 55) {
      if (pixelRatio > 1) { pixelRatio = Math.max(1, pixelRatio - 0.25); resize(); }
      else if (bloom && bloom.enabled) bloom.enabled = false;
    }
    frames = slowFrames = 0;
  }

  // -------------------------------------------------------------------------
  // Animation loop
  // -------------------------------------------------------------------------
  let rafId = 0, last = 0, running = false;
  function frame(now) {
    rafId = requestAnimationFrame(frame);
    const rawDt = last ? (now - last) / 1000 : 0;
    last = now;
    adaptQuality(rawDt);
    const dt = Math.min(rawDt, 0.1);             // no jump after a pause
    time += dt;
    uTime.value = time;
    updateOrbit(dt);

    // Interval spraying: 2.5 s on, 2 s off
    const c = time % 4.5;
    controls.update();
    draw(time / CYCLE, 0.12 + 0.88 * smooth(0, 0.5, c) * (1 - smooth(2.3, 3.1, c)));
  }
  function draw(belt, spray, only) {             // belt position in rows
    updateRobot(belt % 1);
    updatePlants(belt);
    mistMat.uniforms.uLevel.value = spray;
    if (composer) composer.render(); else renderer.render(scene, camera);
    updateLabels(only);
  }

  // Driven mode: render exactly one frame.
  //   time, belt (rows), spray 0..1, pos/target [x,y,z], hfov (degrees),
  //   shift [x,y] (fraction of the frame), labels [ids], dt (for adaptQuality)
  //   crop { young, mature, extra: 'flower' | 'fruit' | null, scale }
  function drive(f) {
    if (f.dt) adaptQuality(f.dt);
    uTime.value = f.time;
    camera.position.set(...f.pos);
    camera.lookAt(...f.target);
    // constant horizontal angle, so nothing is cut off in narrow frames
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(f.hfov / 2)) / camera.aspect));
    const [sx, sy] = f.shift || [0, 0], w = getW(), h = getH();
    camera.setViewOffset(w, h, sx * w, sy * h, w, h);
    camera.updateMatrixWorld();
    mistMat.uniforms.uPx.value = h * pixelRatio / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    if (f.crop) {
      YOUNG.set(f.crop.young); MATURE.set(f.crop.mature);
      extra = f.crop.extra || null; cropScale = f.crop.scale;
    }
    draw(f.belt, f.spray, f.labels || []);
  }
  function start() { if (!running) { running = true; last = 0; rafId = requestAnimationFrame(frame); } }
  function stop()  { running = false; cancelAnimationFrame(rafId); }

  resize();
  const resizeObserver = new ResizeObserver(resize);
  resizeObserver.observe(container);
  if (!driven) start();

  // Pause when the container is out of the viewport
  const visObserver = pauseWhenHidden
    ? new IntersectionObserver((e) => { if (e[e.length - 1].isIntersecting) start(); else stop(); }, { threshold: 0.01 })
    : null;
  if (visObserver) visObserver.observe(container);

  return {
    renderer, scene, camera, controls, drive,
    dispose() {
      stop();
      resizeObserver.disconnect();
      if (visObserver) visObserver.disconnect();
      if (btnReset) btnReset.removeEventListener('click', resetCamera);
      controls.dispose();
      scene.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) { if (o.material.map) o.material.map.dispose(); o.material.dispose(); }
        if (o.isInstancedMesh) o.dispose();
      });
      scene.background.dispose();
      scene.environment.dispose();
      if (composer) composer.dispose();
      renderer.dispose();
      canvas.remove();
      labelLayer.remove();
    },
  };
}
