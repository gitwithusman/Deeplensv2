/* Depth interactions: pointer tilt + spotlight on cards, scroll progress bar. No effect on touch devices or with reduced motion. */
(function () {
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var fine = window.matchMedia && window.matchMedia('(hover:hover) and (pointer:fine)').matches;
  function tilt(el, max) {
    var raf = 0, ev = null;
    function frame() { raf = 0; var r = el.getBoundingClientRect(), x = (ev.clientX - r.left) / r.width, y = (ev.clientY - r.top) / r.height;
      el.style.setProperty('--mx', (x * 100) + '%'); el.style.setProperty('--my', (y * 100) + '%');
      el.style.transform = 'perspective(900px) rotateX(' + ((.5 - y) * max).toFixed(2) + 'deg) rotateY(' + ((x - .5) * max * 1.2).toFixed(2) + 'deg) translateY(-4px)'; }
    el.addEventListener('pointermove', function (e) { if (e.pointerType === 'touch') return; ev = e; el.classList.add('is-tilting'); if (!raf) raf = requestAnimationFrame(frame); }, { passive: true });
    el.addEventListener('pointerleave', function () { el.classList.remove('is-tilting'); el.style.transform = ''; });
  }
  DL = window.DL = window.DL || {};
  DL.initTilt = function (root) {
    if (reduce || !fine) return;
    (root || document).querySelectorAll('.card-dl:not(.static):not([data-no-tilt]), .tilt, .steps3d .st, .cmp .side').forEach(function (el) { if (el.__tilt) return; el.__tilt = 1; el.classList.add('tilt'); tilt(el, el.classList.contains('feat') || el.classList.contains('card-dl') ? 7 : 5); });
  };
  function progress() {
    var b = document.createElement('div'); b.className = 'nav-progress'; b.setAttribute('aria-hidden', 'true'); b.style.background = 'linear-gradient(90deg,#2563eb,#7c3aed)'; document.body.appendChild(b);
    var t = 0; function upd() { t = 0; var h = document.documentElement.scrollHeight - innerHeight; b.style.width = (h > 0 ? Math.min(100, scrollY / h * 100) : 0) + '%'; }
    addEventListener('scroll', function () { if (!t) t = requestAnimationFrame(upd); }, { passive: true }); upd();
  }
  document.addEventListener('dl:ready', function () { DL.initTilt(); progress(); });
})();
