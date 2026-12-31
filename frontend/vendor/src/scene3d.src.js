/* DeepLens hero scene (Three.js, bundled locally; no CDN). Illustrative only: the cards show class NAMES, never predictions. */
import { WebGLRenderer, Scene, PerspectiveCamera, Group, Mesh, BoxGeometry, PlaneGeometry, MeshStandardMaterial, MeshBasicMaterial,
  CanvasTexture, SRGBColorSpace, HemisphereLight, DirectionalLight, TorusGeometry, OctahedronGeometry, InstancedMesh, Object3D, Color, MathUtils } from 'three';

function tex(w, h, draw) {
  const c = document.createElement('canvas'); c.width = w; c.height = h; draw(c.getContext('2d'), w, h);
  const t = new CanvasTexture(c); t.colorSpace = SRGBColorSpace; t.anisotropy = 4; return t;
}
function rr(g, x, y, w, h, r) { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); }

function photoCard(real) {            // procedural "photograph" vs smoother, patterned "generated" look (decorative)
  return tex(512, 640, (g, w, h) => {
    g.fillStyle = '#fff'; g.fillRect(0, 0, w, h);
    g.save(); rr(g, 18, 18, w - 36, h - 36 - 70, 26); g.clip();
    const sky = g.createLinearGradient(0, 0, 0, h); 
    if (real) { sky.addColorStop(0, '#9ec9f5'); sky.addColorStop(.55, '#e9f1f9'); sky.addColorStop(1, '#f7e6c9'); }
    else { sky.addColorStop(0, '#b9a5f7'); sky.addColorStop(.5, '#f0c4e8'); sky.addColorStop(1, '#bfe0ff'); }
    g.fillStyle = sky; g.fillRect(0, 0, w, h);
    g.fillStyle = real ? 'rgba(255,244,214,.95)' : 'rgba(255,255,255,.9)'; g.beginPath(); g.arc(real ? 360 : 256, 170, real ? 52 : 70, 0, 7); g.fill();
    const hills = real ? [['#6f8fa8', 300, 0.9], ['#4f7a5a', 360, 1.4], ['#3b5f45', 430, 2.1]] : [['#9d8cf2', 300, 1], ['#7fb4f5', 370, 1], ['#c18cf0', 440, 1]];
    hills.forEach(([col, base, f], i) => { g.fillStyle = col; g.beginPath(); g.moveTo(0, h);
      for (let x = 0; x <= w; x += 8) g.lineTo(x, base + Math.sin(x / 70 * f + i * 2) * (real ? 26 + i * 8 : 22) + (real ? Math.sin(x / 13 + i) * 3 : 0)); g.lineTo(w, h); g.fill(); });
    if (real) { for (let i = 0; i < 2600; i++) { g.fillStyle = `rgba(${Math.random() > .5 ? 255 : 0},${Math.random() > .5 ? 255 : 0},${Math.random() > .5 ? 255 : 0},.05)`; g.fillRect(Math.random() * w, Math.random() * h, 2, 2); } }
    else { g.strokeStyle = 'rgba(255,255,255,.45)'; g.lineWidth = 1; for (let x = 0; x < w; x += 32) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); } for (let y = 0; y < h; y += 32) { g.beginPath(); g.moveTo(0, y); g.lineTo(w, y); g.stroke(); }
      g.fillStyle = 'rgba(124,58,237,.18)'; g.fillRect(40, 250, 180, 14); g.fillRect(280, 330, 190, 10); }
    g.restore();
    g.fillStyle = real ? '#16a34a' : '#dc2626'; rr(g, 34, h - 92, 150, 52, 26); g.fill();
    g.fillStyle = '#fff'; g.font = '700 28px "Segoe UI",Arial,sans-serif'; g.textBaseline = 'middle'; g.textAlign = 'center'; g.fillText(real ? 'REAL' : 'FAKE', 109, h - 65);
    g.fillStyle = '#94a3b8'; g.font = '500 20px "Segoe UI",Arial,sans-serif'; g.textAlign = 'left'; g.fillText('illustration', 204, h - 65);
  });
}
function scanTex() { return tex(8, 128, (g, w, h) => { const l = g.createLinearGradient(0, 0, 0, h);
  l.addColorStop(0, 'rgba(37,99,235,0)'); l.addColorStop(.9, 'rgba(37,99,235,.28)'); l.addColorStop(.97, 'rgba(124,58,237,.9)'); l.addColorStop(1, 'rgba(124,58,237,0)'); g.fillStyle = l; g.fillRect(0, 0, w, h); }); }
function shadowTex() { return tex(256, 256, (g, w, h) => { const r = g.createRadialGradient(w / 2, h / 2, 4, w / 2, h / 2, w / 2); r.addColorStop(0, 'rgba(30,41,90,.30)'); r.addColorStop(1, 'rgba(30,41,90,0)'); g.fillStyle = r; g.fillRect(0, 0, w, h); }); }

export function mount(box) {
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches, small = innerWidth < 700;
  let renderer;
  try { renderer = new WebGLRenderer({ antialias: !small, alpha: true, powerPreference: 'low-power' }); } catch (e) { return false; }
  const gl = renderer.getContext(); if (!gl) return false;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, small ? 1.25 : 1.75)); renderer.setClearColor(0xffffff, 0);
  const cv = renderer.domElement; cv.setAttribute('aria-hidden', 'true'); cv.style.cssText = 'width:100%;height:100%;display:block;touch-action:pan-y'; box.appendChild(cv);
  const scene = new Scene(), cam = new PerspectiveCamera(34, 1, .1, 60); cam.position.set(0, .15, small ? 9.6 : 8.2);
  scene.add(new HemisphereLight(0xffffff, 0xdbe4f5, 1.35)); const key = new DirectionalLight(0xffffff, 1.6); key.position.set(3, 5, 6); scene.add(key);
  const rig = new Group(); scene.add(rig);

  const cardGeo = new BoxGeometry(2.1, 2.62, .09), edge = new MeshStandardMaterial({ color: 0xf1f5f9, roughness: .5 });
  const mkCard = (real, x, z, ry) => { const m = new Mesh(cardGeo, [edge, edge, edge, edge, new MeshStandardMaterial({ map: photoCard(real), roughness: .6 }), edge]); m.position.set(x, 0, z); m.rotation.set(0, ry, real ? .05 : -.05); rig.add(m); return m; };
  const realC = mkCard(true, small ? -1.35 : -2.15, -.5, .45), fakeC = mkCard(false, small ? 1.35 : 2.15, -.8, -.45);

  const frame = new Group(); frame.position.set(0, 0, 1);
  const fm = new MeshStandardMaterial({ color: 0x2563eb, roughness: .3, metalness: .15 }), t = .07, S = 2.5, L = .62;
  [[0, S / 2, S, t], [0, -S / 2, S, t], [S / 2, 0, t, S], [-S / 2, 0, t, S]].forEach(([x, y, w, h]) => { const b = new Mesh(new BoxGeometry(w, h, .05), new MeshStandardMaterial({ color: 0xffffff, roughness: .2, transparent: true, opacity: .55 })); b.position.set(x, y, 0); frame.add(b); });
  [[-1, 1], [1, 1], [-1, -1], [1, -1]].forEach(([sx, sy]) => { const a = new Mesh(new BoxGeometry(L, .08, .08), fm), b = new Mesh(new BoxGeometry(.08, L, .08), fm);
    a.position.set(sx * (S / 2 - L / 2 + .06), sy * (S / 2 + .0), 0); b.position.set(sx * (S / 2), sy * (S / 2 - L / 2 + .06), 0); frame.add(a, b); });
  const scan = new Mesh(new PlaneGeometry(S - .1, .9), new MeshBasicMaterial({ map: scanTex(), transparent: true, depthWrite: false })); scan.position.z = .02; frame.add(scan);
  const core = new Mesh(new PlaneGeometry(S - .1, S - .1), new MeshBasicMaterial({ color: 0xdbeafe, transparent: true, opacity: .16, depthWrite: false })); core.position.z = -.02; frame.add(core);
  rig.add(frame);

  const rings = [0, 1].map(i => { const r = new Mesh(new TorusGeometry(3.5 + i * .55, .012, 8, 120), new MeshBasicMaterial({ color: i ? 0xc4b5fd : 0x93c5fd, transparent: true, opacity: .55 })); r.position.z = -1.8; r.rotation.x = 1.15 + i * .25; rig.add(r); return r; });
  const sh = new Mesh(new PlaneGeometry(7, 7), new MeshBasicMaterial({ map: shadowTex(), transparent: true, depthWrite: false })); sh.rotation.x = -Math.PI / 2; sh.position.set(0, -2.15, 0); rig.add(sh);

  const N = small ? 26 : 56, parts = new InstancedMesh(new OctahedronGeometry(.11), new MeshStandardMaterial({ roughness: .35, metalness: .1, transparent: true, opacity: .7 }), N), dummy = new Object3D(), seeds = [];
  for (let i = 0; i < N; i++) { seeds.push({ x: MathUtils.randFloatSpread(9), y: MathUtils.randFloatSpread(5), z: MathUtils.randFloat(-3, 2.2), s: MathUtils.randFloat(.5, 1.6), p: Math.random() * 6.28 });
    parts.setColorAt(i, new Color(i % 3 ? 0x93c5fd : (i % 2 ? 0xc4b5fd : 0xe0e7ff))); }
  rig.add(parts);

  let w = 0, h = 0, tx = 0, ty = 0, cx = 0, cy = 0, running = false, visible = true, raf = 0;
  function size() { w = box.clientWidth || 300; h = box.clientHeight || 300; renderer.setSize(w, h, false); cam.aspect = w / h; cam.position.z = Math.max(small ? 9.6 : 8.2, (small ? 2.9 : 4.0) / (Math.tan(17 * Math.PI / 180) * cam.aspect)); cam.updateProjectionMatrix(); render(0); }
  function render(time) {
    const T = reduce ? 0 : time * .001; cx += (tx - cx) * .06; cy += (ty - cy) * .06;
    rig.rotation.y = cx * .32; rig.rotation.x = -cy * .16; rig.position.y = Math.sin(T * .8) * .06;
    realC.position.y = Math.sin(T * 1.1) * .12; fakeC.position.y = Math.sin(T * 1.1 + 2) * .12; frame.position.y = Math.sin(T * 1.3 + 1) * .08; frame.rotation.y = Math.sin(T * .5) * .12;
    scan.position.y = reduce ? 0 : Math.sin(T * 1.25) * (S / 2 - .45); scan.material.opacity = 1;
    rings[0].rotation.z = T * .12; rings[1].rotation.z = -T * .09; sh.scale.setScalar(1 + Math.sin(T * 1.1) * .03);
    for (let i = 0; i < N; i++) { const p = seeds[i]; dummy.position.set(p.x + Math.sin(T * .3 * p.s + p.p) * .35, p.y + Math.cos(T * .35 * p.s + p.p) * .3, p.z); dummy.rotation.set(T * .4 * p.s, T * .3 * p.s, 0); dummy.scale.setScalar(.7 + .4 * Math.sin(p.p + T * .6)); dummy.updateMatrix(); parts.setMatrixAt(i, dummy.matrix); }
    parts.instanceMatrix.needsUpdate = true; renderer.render(scene, cam);
  }
  function loop(t) { if (!running) return; render(t); raf = requestAnimationFrame(loop); }
  function start() { if (reduce || running || !visible || document.hidden) return; running = true; raf = requestAnimationFrame(loop); }
  function stop() { running = false; cancelAnimationFrame(raf); }
  box.addEventListener('pointermove', e => { const r = box.getBoundingClientRect(); tx = ((e.clientX - r.left) / r.width - .5) * 2; ty = ((e.clientY - r.top) / r.height - .5) * 2; }, { passive: true });
  box.addEventListener('pointerleave', () => { tx = ty = 0; });
  new IntersectionObserver(es => { visible = es[0].isIntersecting; visible ? start() : stop(); }, { threshold: .02 }).observe(box);
  document.addEventListener('visibilitychange', () => document.hidden ? stop() : start());
  new ResizeObserver(size).observe(box); size(); start();
  cv.addEventListener('webglcontextlost', e => { e.preventDefault(); stop(); box.classList.add('no-webgl'); });
  addEventListener('pagehide', () => { stop(); renderer.dispose(); });
  box.classList.add('webgl-ok'); return true;
}
window.DLScene = { mount };
document.addEventListener('DOMContentLoaded', () => document.querySelectorAll('[data-scene3d]').forEach(el => { if (!mount(el)) el.classList.add('no-webgl'); }));
