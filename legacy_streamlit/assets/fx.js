/* DeepLens FX — runs in the parent page so it survives page navigation. Idempotent. */
(function () {
  if (window.__dlFx) return; window.__dlFx = true;
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---- particle network background ---- */
  var cv = document.createElement('canvas'); cv.id = 'dl-bg'; document.body.appendChild(cv);
  var ctx = cv.getContext('2d'), W = 0, H = 0, dpr = Math.min(window.devicePixelRatio || 1, 1.5), pts = [], raf = null;
  function size() { W = window.innerWidth; H = window.innerHeight; cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px'; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var n = Math.max(24, Math.min(80, Math.round(W * H / 24000))); pts = [];
    for (var i = 0; i < n; i++) pts.push({ x: Math.random() * W, y: Math.random() * H, vx: (Math.random() - .5) * .32, vy: (Math.random() - .5) * .32, r: Math.random() * 1.4 + .6 }); }
  function draw() {
    ctx.clearRect(0, 0, W, H);
    for (var i = 0; i < pts.length; i++) {
      var p = pts[i]; p.x += p.vx; p.y += p.vy;
      if (p.x < 0 || p.x > W) p.vx *= -1; if (p.y < 0 || p.y > H) p.vy *= -1;
      ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, 6.283); ctx.fillStyle = 'rgba(34,211,238,.65)'; ctx.fill();
      for (var j = i + 1; j < pts.length; j++) {
        var q = pts[j], dx = p.x - q.x, dy = p.y - q.y, d = dx * dx + dy * dy;
        if (d < 17000) { ctx.strokeStyle = 'rgba(59,130,246,' + (0.22 * (1 - d / 17000)).toFixed(3) + ')'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke(); }
      }
    }
    if (!reduce) raf = requestAnimationFrame(draw);
  }
  size(); draw();
  window.addEventListener('resize', function () { size(); if (reduce) draw(); });
  document.addEventListener('visibilitychange', function () { if (document.hidden) { cancelAnimationFrame(raf); } else if (!reduce) { draw(); } });

  /* ---- 3D card tilt ---- */
  if (!reduce) {
    document.addEventListener('mousemove', function (e) {
      var el = e.target && e.target.closest ? e.target.closest('.dl-card') : null;
      if (!el) return; var r = el.getBoundingClientRect(), x = (e.clientX - r.left) / r.width - .5, y = (e.clientY - r.top) / r.height - .5;
      el.style.setProperty('--ry', (x * 9).toFixed(2) + 'deg'); el.style.setProperty('--rx', (-y * 9).toFixed(2) + 'deg');
    }, { passive: true });
    document.addEventListener('mouseout', function (e) { var el = e.target && e.target.closest ? e.target.closest('.dl-card') : null; if (el && !el.contains(e.relatedTarget)) { el.style.setProperty('--rx', '0deg'); el.style.setProperty('--ry', '0deg'); } }, { passive: true });
  }

  /* ---- scroll-triggered reveal ---- */
  var io = ('IntersectionObserver' in window) ? new IntersectionObserver(function (es) { es.forEach(function (en) { if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); } }); }, { threshold: .08 }) : null;
  function scan() { document.querySelectorAll('.dl-reveal:not(.in)').forEach(function (el) { if (io) io.observe(el); else el.classList.add('in'); }); }
  new MutationObserver(function () { scan(); }).observe(document.body, { childList: true, subtree: true }); scan();
})();
