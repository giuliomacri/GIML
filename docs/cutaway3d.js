// 3D cutaway of Ganymede in the style of Fig. 1 of the paper: one octant is removed to show
// the five layers, drawn to scale. Drag to rotate.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";

// Colours of the paper's Fig. 1
const LAYER_COLORS = {
  shell: 0xd3c7b2, ocean: 0x2f86b0, hpice: 0xdfe4e8, mantle: 0x9a5240, core: 0xf0952a,
};
const KEYS = ["shell", "ocean", "hpice", "mantle", "core"];

// Small seeded value noise on the sphere, for a Ganymede-like surface
function makeNoise(seed) {
  const perm = new Uint8Array(512);
  let s = seed >>> 0;
  const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const p = Array.from({ length: 256 }, (_, i) => i);
  for (let i = 255; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
  for (let i = 0; i < 512; i++) perm[i] = p[i & 255];
  const val = new Float32Array(256).map(() => rnd());
  const h = (x, y, z) => val[perm[(perm[(perm[x & 255] + y) & 511] + z) & 511]];
  const fade = (t) => t * t * (3 - 2 * t);
  return function (x, y, z) {
    const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
    const xf = fade(x - xi), yf = fade(y - yi), zf = fade(z - zi);
    const l = (a, b, t) => a + (b - a) * t;
    return l(
      l(l(h(xi, yi, zi), h(xi + 1, yi, zi), xf), l(h(xi, yi + 1, zi), h(xi + 1, yi + 1, zi), xf), yf),
      l(l(h(xi, yi, zi + 1), h(xi + 1, yi, zi + 1), xf), l(h(xi, yi + 1, zi + 1), h(xi + 1, yi + 1, zi + 1), xf), yf), zf);
  };
}

function surfaceTexture() {
  const w = 1024, h = 512;
  const cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d");
  const img = ctx.createImageData(w, h);
  const n1 = makeNoise(11), n2 = makeNoise(23), n3 = makeNoise(37);
  const fbm = (n, x, y, z, oct) => { let a = 0.5, f = 1, s = 0; for (let o = 0; o < oct; o++) { s += a * n(x * f, y * f, z * f); a *= 0.5; f *= 2.03; } return s; };
  const dark = [92, 83, 72], bright = [182, 172, 156];
  for (let j = 0; j < h; j++) {
    const theta = (j + 0.5) / h * Math.PI;
    for (let i = 0; i < w; i++) {
      const phi = (i + 0.5) / w * 2 * Math.PI;
      // same parametrisation as THREE.SphereGeometry, so the texture has no seam
      const x = -Math.cos(phi) * Math.sin(theta), y = Math.cos(theta), z = Math.sin(phi) * Math.sin(theta);
      const regions = fbm(n1, x * 2.2 + 5, y * 2.2, z * 2.2, 5);           // dark and bright terrain
      let t = Math.min(1, Math.max(0, (regions - 0.38) / 0.22));
      t = t * t * (3 - 2 * t);
      const warp = fbm(n2, x * 3, y * 3, z * 3, 3);
      const grooves = 0.5 + 0.5 * Math.sin((x * 9 + y * 5 + warp * 6) * 6.0);  // grooved bright terrain
      const fine = fbm(n3, x * 16, y * 16, z * 16, 3);
      let v = t * (0.82 + 0.18 * grooves) + (fine - 0.5) * 0.35;
      v = Math.min(1, Math.max(0, v));
      const k = (j * w + i) * 4;
      for (let c = 0; c < 3; c++) img.data[k + c] = dark[c] + (bright[c] - dark[c]) * v;
      img.data[k + 3] = 255;
    }
  }
  // a few bright ray craters
  ctx.putImageData(img, 0, 0);
  const rnd = makeNoise(5);
  for (let c = 0; c < 70; c++) {
    const u = rnd(c * 1.7, 0.3, 0.1) * w, v = (0.15 + 0.7 * rnd(0.2, c * 1.3, 0.7)) * h, r = 1.5 + 4 * rnd(0.5, 0.5, c * 2.1);
    const g = ctx.createRadialGradient(u, v, 0, u, v, r * 3);
    g.addColorStop(0, "rgba(240,236,228,.75)"); g.addColorStop(0.35, "rgba(230,225,215,.25)"); g.addColorStop(1, "rgba(230,225,215,0)");
    ctx.fillStyle = g; ctx.beginPath(); ctx.arc(u, v, r * 3, 0, 2 * Math.PI); ctx.fill();
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export function createCutaway(container) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.localClippingEnabled = true;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  container.appendChild(renderer.domElement);
  renderer.domElement.setAttribute("aria-label", "3D cutaway of Ganymede with the mean predicted layers, to scale. Drag to rotate.");
  renderer.domElement.setAttribute("role", "img");

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(26, 1, 0.1, 50);
  camera.position.set(1.55, 1.25, 2.6).normalize().multiplyScalar(4.6);
  camera.lookAt(0, 0, 0);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8170, 1.15));
  const key = new THREE.DirectionalLight(0xffffff, 2.1);
  key.position.set(-2.5, 3.5, 4.5);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xffffff, 0.5);
  rim.position.set(3, 1, -2);
  scene.add(rim);

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enablePan = false;
  controls.enableZoom = false;
  controls.rotateSpeed = 0.6;

  // remove the octant x > 0, y > 0, z > 0
  const planes = [new THREE.Plane(new THREE.Vector3(-1, 0, 0), 0), new THREE.Plane(new THREE.Vector3(0, -1, 0), 0),
                  new THREE.Plane(new THREE.Vector3(0, 0, -1), 0)];
  const surface = new THREE.MeshStandardMaterial({ map: surfaceTexture(), roughness: 0.95, metalness: 0,
    clippingPlanes: planes, clipIntersection: true, side: THREE.FrontSide });
  const faceMats = Object.fromEntries(KEYS.map((k) => [k, new THREE.MeshStandardMaterial({
    color: LAYER_COLORS[k], roughness: 0.85, metalness: 0, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 })]));
  const coreMat = new THREE.MeshStandardMaterial({ color: LAYER_COLORS.core, roughness: 0.7, metalness: 0 });

  const group = new THREE.Group();
  scene.add(group);
  const outer = new THREE.Mesh(new THREE.SphereGeometry(1, 128, 96), surface);
  scene.add(outer);

  function render() { renderer.render(scene, camera); }
  controls.addEventListener("change", render);

  function resize() {
    const s = container.clientWidth;
    renderer.setSize(s, s, false);
    renderer.domElement.style.width = s + "px";
    renderer.domElement.style.height = s + "px";
    camera.aspect = 1;
    camera.updateProjectionMatrix();
    render();
  }
  new ResizeObserver(resize).observe(container);

  // radii: outer radius of each layer as a fraction of Ganymede's radius, shell first
  function update(radii) {
    group.children.forEach((m) => m.geometry.dispose());
    group.clear();
    // the cut faces: a quarter annulus per layer on each of the three planes
    const rot = [null, (g) => g.rotateY(-Math.PI / 2), (g) => g.rotateX(Math.PI / 2)];
    for (let k = 0; k < 4; k++) {
      const ro = radii[k], ri = Math.min(Math.max(radii[k + 1], 0), ro);
      if (ro - ri < 1e-4) continue;
      for (const r of rot) {
        const g = new THREE.RingGeometry(ri, ro, 96, 1, 0, Math.PI / 2);
        if (r) r(g);
        const m = new THREE.Mesh(g, faceMats[KEYS[k]]);
        m.userData.layer = KEYS[k];
        group.add(m);
      }
    }
    // the core is a whole sphere, as in Fig. 1
    const rc = Math.max(radii[4], 0.01);
    const core = new THREE.Mesh(new THREE.SphereGeometry(rc, 64, 48), coreMat);
    core.userData.layer = "core";
    group.add(core);
    render();
  }

  function highlight(layer) {
    for (const k of KEYS) {
      const m = k === "core" ? coreMat : faceMats[k];
      m.emissive.set(layer === k ? 0x333333 : 0x000000);
      m.opacity = !layer || layer === k ? 1 : 0.35;
      m.transparent = !!layer && layer !== k;
    }
    render();
  }

  resize();
  return { update, highlight };
}
