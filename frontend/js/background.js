/* Animated WHITE background: soft gradient orbs, drifting outlines and a few translucent particles. Pauses when hidden; static with reduced motion. */
(function () {
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var host = document.createElement('div'); host.className = 'bg-fx'; host.setAttribute('aria-hidden', 'true');
  host.innerHTML = '<span class="bg-orb o1"></span><span class="bg-orb o2"></span><span class="bg-orb o3"></span><span class="bg-shape s1"></span><span class="bg-shape s2"></span><span class="bg-shape s3"></span><canvas></canvas>';
  document.body.insertBefore(host, document.body.firstChild);
  var cv = host.querySelector('canvas'), g = cv.getContext('2d'); if (!g) return;
  var small = window.innerWidth < 700, N = small ? 14 : 34, dpr = Math.min(window.devicePixelRatio || 1, 1.5), W = 0, H = 0, P = [], raf = 0, on = false;
  function size() { W = window.innerWidth; H = window.innerHeight; cv.width = W * dpr; cv.height = H * dpr; g.setTransform(dpr, 0, 0, dpr, 0, 0); if (!on) draw(); }
  for (var i = 0; i < N; i++) P.push({ x: Math.random(), y: Math.random(), r: 1.5 + Math.random() * 3.2, vx: (Math.random() - .5) * .00005, vy: -.00004 - Math.random() * .00008, h: Math.random() > .5 ? '99,102,241' : '37,99,235', a: .1 + Math.random() * .16 });
  function draw() {
    g.clearRect(0, 0, W, H);
    for (var i = 0; i < P.length; i++) {
      var p = P[i]; g.beginPath(); g.fillStyle = 'rgba(' + p.h + ',' + p.a + ')'; g.arc(p.x * W, p.y * H, p.r, 0, 6.2832); g.fill();
      for (var j = i + 1; j < P.length; j++) { var q = P[j], dx = (p.x - q.x) * W, dy = (p.y - q.y) * H, d = dx * dx + dy * dy; if (d < 16000) { g.strokeStyle = 'rgba(99,102,241,' + (0.07 * (1 - d / 16000)) + ')'; g.lineWidth = 1; g.beginPath(); g.moveTo(p.x * W, p.y * H); g.lineTo(q.x * W, q.y * H); g.stroke(); } }
    }
  }
  var last = 0;
  function tick(t) { if (!on) return; var dt = Math.min(50, t - last || 16); last = t;
    for (var i = 0; i < P.length; i++) { var p = P[i]; p.x += p.vx * dt * 16; p.y += p.vy * dt * 16; if (p.y < -.02) { p.y = 1.02; p.x = Math.random(); } if (p.x < -.02) p.x = 1.02; if (p.x > 1.02) p.x = -.02; }
    draw(); raf = requestAnimationFrame(tick); }
  function start() { if (reduce || on || document.hidden) return; on = true; last = 0; raf = requestAnimationFrame(tick); }
  function stop() { on = false; cancelAnimationFrame(raf); }
  document.addEventListener('visibilitychange', function () { document.hidden ? stop() : start(); });
  window.addEventListener('resize', size, { passive: true }); size(); start();
})();
