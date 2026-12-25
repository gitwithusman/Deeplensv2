/* Brand mark + logo page transition. Loaded in <head> so the overlay can cover the first paint of the next page.
   Shown ONLY for real navigation between pages (not anchors, downloads, new tabs or UI clicks). Skipped with prefers-reduced-motion. */
(function () {
  var uid = 0;
  function mark(cls) {
    return '<img class="dl-mark ' + (cls || '') + '" src="/assets/logos/logo.svg" alt="" width="38" height="38" decoding="async">';
  }
  function logo(size) { return '<span class="dl-brand-in" style="display:inline-flex;align-items:center;gap:.6rem">' + mark() + '<span class="wm">Deep<b>Lens</b></span></span>'; }
  window.DLBrand = { mark: mark, logo: logo };

  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches, KEY = 'dl_nav', ov = null, t0 = 0, doc = document.documentElement;
  function build() {
    if (ov) return ov; ov = document.createElement('div'); ov.className = 'dl-trans'; ov.setAttribute('aria-hidden', 'true'); ov.setAttribute('role', 'presentation');
    ov.innerHTML = '<div class="tr-inner">' + mark('transition-mark') + '<div class="tr-word">Deep<span>Lens</span></div><div class="tr-bar"><i></i></div></div>';
    doc.appendChild(ov); return ov;
  }
  function hide() { if (!ov) return; var o = ov; o.classList.remove('instant', 'on'); setTimeout(function () { if (o.parentNode) o.parentNode.removeChild(o); if (ov === o) ov = null; }, 320); }
  function flag(v) { try { v ? sessionStorage.setItem(KEY, '1') : sessionStorage.removeItem(KEY); } catch (e) { } }
  function flagged() { try { return sessionStorage.getItem(KEY) === '1'; } catch (e) { return false; } }

  if (reduce) { flag(false); return; }
  if (flagged()) {                                   // we arrived through a transition: start covered, reveal when ready
    flag(false); build().classList.add('on', 'instant'); t0 = Date.now();
    var done = function () { setTimeout(hide, Math.max(0, 380 - (Date.now() - t0))); };
    if (document.readyState === 'complete') done(); else window.addEventListener('load', done); setTimeout(hide, 2500);
  }
  window.addEventListener('pageshow', function (e) { if (e.persisted) { flag(false); hide(); } });
  document.addEventListener('click', function (e) {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    var a = e.target.closest && e.target.closest('a[href]'); if (!a || a.hasAttribute('download') || a.hasAttribute('data-no-transition') || (a.target && a.target !== '_self')) return;
    var u; try { u = new URL(a.href, location.href); } catch (x) { return; }
    if (u.origin !== location.origin || !/^https?:$/.test(u.protocol)) return;
    if (u.pathname === location.pathname && u.search === location.search) return;           // same page / anchor only
    if (/^\/(api|assets|vendor)\//.test(u.pathname) || /\.(?!html$)[a-z0-9]{2,5}$/i.test(u.pathname)) return;   // files and API are not page navigation
    e.preventDefault(); build(); void ov.offsetWidth; ov.classList.add('on'); flag(true);
    setTimeout(function () { location.href = u.href; }, 230);
    setTimeout(function () { if (document.visibilityState === 'visible') { flag(false); hide(); } }, 4000);   // safety: never trap the user
  });
})();
