/* Chart.js helpers: graphite palette and native system typography. Charts use backend data only. */
window.DL = window.DL || {};
(function () {
  var C = { real: '#16a34a', fake: '#dc2626', cyan: '#7c3aed', blue: '#2563eb', blue2: '#4f46e5', warn: '#d97706', grid: 'rgba(15,23,42,.08)', text: '#64748b' };
  var palette = [C.blue, C.cyan, C.real, C.warn, C.fake, '#0ea5e9'], reg = {};
  if (window.Chart) { Chart.defaults.color = C.text; Chart.defaults.font.family = '"Inter", system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif'; Chart.defaults.font.size = 13; Chart.defaults.borderColor = C.grid;
    Chart.defaults.animation = DL.reduce ? false : { duration: 700 }; Chart.defaults.plugins.legend.labels.boxWidth = 12; }
  function make(id, cfg) { var el = document.getElementById(id); if (!el || !window.Chart) return null; if (reg[id]) reg[id].destroy(); cfg.options = Object.assign({ responsive: true, maintainAspectRatio: false }, cfg.options || {}); return (reg[id] = new Chart(el, cfg)); }
  function empty(id, msg) { var el = document.getElementById(id); if (!el) return; if (reg[id]) { reg[id].destroy(); delete reg[id]; } el.style.display = 'none'; var p = el.parentElement, n = p.querySelector('.chart-empty') || document.createElement('div'); n.className = 'chart-empty'; n.textContent = msg; p.appendChild(n); }
  function show(id) { var el = document.getElementById(id); if (!el) return; el.style.display = ''; var n = el.parentElement.querySelector('.chart-empty'); if (n) n.remove(); }
  DL.charts = { colors: C, palette: palette, empty: empty, show: show, raw: function (id, cfg) { show(id); return make(id, cfg); },
    doughnut: function (id, labels, data, colors) { show(id); return make(id, { type: 'doughnut', data: { labels: labels, datasets: [{ data: data, backgroundColor: colors, borderColor: '#ffffff', borderWidth: 3 }] }, options: { cutout: '62%', plugins: { legend: { position: 'bottom' } } } }); },
    bar: function (id, labels, datasets, opts) { show(id); return make(id, { type: 'bar', data: { labels: labels, datasets: datasets }, options: Object.assign({ scales: { y: { beginAtZero: true } }, plugins: { legend: { display: datasets.length > 1 } } }, opts || {}) }); },
    line: function (id, labels, datasets, opts) { show(id); return make(id, { type: 'line', data: { labels: labels, datasets: datasets.map(function (d, i) { return Object.assign({ borderColor: palette[i % 6], backgroundColor: palette[i % 6] + '33', tension: .25, pointRadius: 3, borderWidth: 2 }, d); }) }, options: Object.assign({ plugins: { legend: { display: datasets.length > 1 } } }, opts || {}) }); } };
})();
