/* DeepLens shared UI: header/footer, reveal-on-scroll, hero parallax, counters, toasts. No external libraries besides Bootstrap/Chart.js. */
window.DL = window.DL || {};
(function () {
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  document.documentElement.classList.add('js');
  DL.reduce = reduce;
  DL.esc = function (s) { return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); };
  DL.fmt = function (v, d) { return v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d == null ? 3 : d); };
  DL.pct = function (v, d) { return v == null ? '—' : (v * 100).toFixed(d == null ? 1 : d) + '%'; };
  DL.notice = function (kind, html) { return '<div class="notice ' + kind + '">' + html + '</div>'; };
  DL.toast = function (msg, kind) { var w = document.getElementById('toasts'); if (!w) return; var t = document.createElement('div'); t.className = 'dl-toast ' + (kind || ''); t.textContent = msg; w.appendChild(t); setTimeout(function () { t.remove(); }, 5000); };
  DL.countUp = function (el, value, decimals) {
    decimals = decimals || 0;
    if (value == null) { el.textContent = '—'; return; }
    if (reduce) { el.textContent = Number(value).toLocaleString(undefined, { maximumFractionDigits: decimals }); return; }
    var t0 = null, dur = 900;
    function step(ts) { if (t0 === null) t0 = ts; var p = Math.min(1, (ts - t0) / dur), e = 1 - Math.pow(1 - p, 3); el.textContent = (value * e).toLocaleString(undefined, { maximumFractionDigits: decimals, minimumFractionDigits: decimals }); if (p < 1) requestAnimationFrame(step); }
    requestAnimationFrame(step);
  };
  DL.revealNew = function (root) { (root || document).querySelectorAll('.reveal:not(.in)').forEach(function (el) { el.classList.add('in'); }); };

  var page = document.body.getAttribute('data-page') || '';
  var ANALYTICS = [['/dashboard', 'Dashboard', 'dashboard'], ['/model-performance', 'Model Performance', 'model-performance'], ['/dataset', 'Dataset Overview', 'dataset'], ['/experiments', 'Experiment Tracking', 'experiments']];
  function link(href, label, key, extra) { return '<li class="nav-item"><a class="nav-link' + (key === page ? ' active' : '') + '"' + (key === page ? ' aria-current="page"' : '') + ' href="' + href + '">' + label + (extra || '') + '</a></li>'; }

  function shell() {
    var b = document.body, wrap = document.createElement('div'); wrap.id = 'toasts'; wrap.className = 'toast-wrap'; wrap.setAttribute('aria-live', 'polite'); b.appendChild(wrap);
    var inAnalytics = ANALYTICS.some(function (a) { return a[2] === page; });
    var h = document.getElementById('site-header');
    if (h) h.innerHTML = '<a class="skip" href="#main">Skip to content</a><nav class="navbar navbar-expand-xl dl-nav" aria-label="Main"><div class="container-xl"><a class="navbar-brand dl-brand" href="/" aria-label="DeepLens home">' + DLBrand.mark() + '<span class="wm">Deep<b>Lens</b></span></a>' +
      '<button class="navbar-toggler" type="button" data-bs-toggle="collapse" data-bs-target="#navMain" aria-controls="navMain" aria-expanded="false" aria-label="Toggle navigation"><span class="navbar-toggler-icon"></span></button>' +
      '<div class="collapse navbar-collapse" id="navMain"><ul class="navbar-nav mx-auto mb-2 mb-xl-0 align-items-xl-center">' +
      link('/', 'Home', 'home') + link('/about', 'About Us', 'about') + link('/detector', 'Image Detector', 'detector') + link('/technology', 'Technology', 'technology') +
      '<li class="nav-item dropdown"><a class="nav-link dropdown-toggle' + (inAnalytics ? ' active' : '') + '" href="#" role="button" data-bs-toggle="dropdown" aria-expanded="false">Analytics</a><ul class="dropdown-menu">' +
      ANALYTICS.map(function (a) { return '<li><a class="dropdown-item' + (a[2] === page ? ' active' : '') + '" href="' + a[0] + '">' + a[1] + '</a></li>'; }).join('') + '</ul></li>' +
      link('/audio-detector', 'AI Audio', 'audio-detector', '<span class="lock-pill">Soon</span>') + link('/faq', 'FAQ', 'faq') + link('/contact', 'Contact', 'contact') +
      '</ul><a class="btn-dl btn-sm2" href="/detector">Detect an Image</a></div></div></nav>';
    var f = document.getElementById('site-footer');
    if (f) f.innerHTML = '<div class="container-xl"><div class="row g-4"><div class="col-lg-4"><a class="navbar-brand dl-brand mb-2" href="/" aria-label="DeepLens home">' + DLBrand.mark('static') + '<span class="wm">Deep<b>Lens</b></span></a>' +
      '<p>DeepLens — AI Image Detection Platform. A PyTorch research project that estimates whether an image is authentic or AI-generated. Results are estimates, not proof.</p></div>' +
      '<div class="col-6 col-lg-2"><h5>Explore</h5><ul><li><a href="/about">About</a></li><li><a href="/about#features">Features</a></li><li><a href="/technology">Technology</a></li><li><a href="/documentation">Documentation</a></li><li><a href="/contact">Contact</a></li></ul></div>' +
      '<div class="col-6 col-lg-2"><h5>Product</h5><ul><li><a href="/detector">Image Detector</a></li><li><a href="/dashboard">Dashboard</a></li><li><a href="/model-performance">Model Performance</a></li><li><a href="/dataset">Dataset</a></li><li><a href="/experiments">Experiments</a></li><li><a href="/audio-detector">AI Audio (soon)</a></li></ul></div>' +
      '<div class="col-6 col-lg-2"><h5>Legal</h5><ul><li><a href="/privacy-policy">Privacy Policy</a></li><li><a href="/terms">Terms and Conditions</a></li><li><a href="/faq">FAQ</a></li></ul></div>' +
      '<div class="col-6 col-lg-2"><h5>Academic</h5><p>Programming for AI Project — 2026</p></div></div>' +
      '<div class="copy">© 2027 DeepLens. All Rights Reserved.<br>Developed as part of the Programming for AI Project.</div></div>';
  }

  function reveals() {
    var els = document.querySelectorAll('.reveal'); if (!els.length) return;
    if (reduce || !('IntersectionObserver' in window)) { els.forEach(function (e) { e.classList.add('in'); }); return; }
    var io = new IntersectionObserver(function (es) { es.forEach(function (en) { if (en.isIntersecting) { en.target.classList.add('in'); io.unobserve(en.target); } }); }, { threshold: .08 });
    els.forEach(function (e) { io.observe(e); });
  }

  function parallax() {
    var s = document.querySelector('.scene'); if (!s || reduce) return;
    var st = s.querySelector('.stack'); if (!st) return;
    s.addEventListener('mousemove', function (e) { var r = s.getBoundingClientRect(); st.style.setProperty('--px', (((e.clientX - r.left) / r.width - .5) * 16).toFixed(1) + 'deg'); st.style.setProperty('--py', ((-(e.clientY - r.top) / r.height + .5) * 10).toFixed(1) + 'deg'); }, { passive: true });
    s.addEventListener('mouseleave', function () { st.style.setProperty('--px', '0deg'); st.style.setProperty('--py', '0deg'); });
  }

  function live() {  /* homepage strip: real values only */
    var box = document.querySelector('[data-live]'); if (!box || !DL.api) return;
    Promise.all([DL.api.dashboard(), DL.api.modelStatus()]).then(function (r) {
      var d = r[0], m = r[1]; box.querySelector('[data-k=images]').textContent = d.dataset.total ? Number(d.dataset.total).toLocaleString() : 'not prepared';
      box.querySelector('[data-k=model]').textContent = m.ready ? (m.architecture || 'ready') : 'not trained';
      var best = d.experiments.best_val_f1; box.querySelector('[data-k=f1]').textContent = best == null ? 'pending' : best.toFixed(3);
      var w = document.getElementById('live-note'); if (w) w.innerHTML = !m.ready ? DL.notice('warn', DL.esc(m.message)) : (m.warning ? DL.notice('warn', DL.esc(m.warning)) : '');
    }).catch(function () { var w = document.getElementById('live-note'); if (w) w.innerHTML = DL.notice('err', 'Backend not reachable. Start it with <code>python run.py</code>.'); });
  }

  function init() { shell(); reveals(); parallax(); live(); document.dispatchEvent(new Event('dl:ready')); }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
