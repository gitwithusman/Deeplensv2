/* Dashboard workspace. Every number comes from the backend (/api/dashboard, /api/model/metrics, /api/mlflow/*) or from an analysis
   you run here; empty states are shown instead of placeholders. */
(function () {
  var $ = function (id) { return document.getElementById(id); }, E = DL.esc, reduce = DL.reduce || (window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches);
  var S = { dash: null, met: null, runs: null, hist: {}, view: null, drawn: {}, filter: 'all', file: null, busy: false };
  var VIEWS = { overview: ['Overview', 'Analytics workspace'], analyze: ['Analyze media', 'Upload and analyze'], performance: ['Model performance', 'How well the model does'], experiments: ['Experiments', 'Training runs compared'], history: ['History', 'Recent predictions'] };
  var C = function () { return DL.charts.colors; };
  function getj(u) { return fetch(u, { headers: { Accept: 'application/json' } }).then(function (r) { return r.json(); }).then(function (j) { if (!j.ok) throw new Error(j.error && j.error.message || 'request failed'); return j.data; }); }
  function pct(v, d) { return v == null || isNaN(v) ? '—' : (v * 100).toFixed(d == null ? 1 : d) + '%'; }
  function when(t) { try { return new Date(t).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' }); } catch (e) { return t; } }
  function count(el, to, fmt) {
    if (to == null || isNaN(to)) { el.textContent = '—'; return; } if (reduce) { el.textContent = fmt(to); return; }
    var t0 = performance.now(), D = 800; (function f(t) { var k = Math.min(1, (t - t0) / D), e = 1 - Math.pow(1 - k, 3); el.textContent = fmt(to * e); if (k < 1) requestAnimationFrame(f); })(t0);
  }
  function stat(i, cls, label, val, fmt, sub, grad) { return '<div class="dx-stat ' + cls + '" style="--i:' + i + '"><div class="l">' + label + '</div><div class="v' + (grad ? ' g' : '') + '" data-to="' + (val == null ? '' : val) + '" data-fmt="' + fmt + '">—</div><div class="s">' + sub + '</div></div>'; }
  function animateStats(root) { root.querySelectorAll('.v[data-to]').forEach(function (el) { var v = el.dataset.to === '' ? null : parseFloat(el.dataset.to), f = el.dataset.fmt; count(el, v, f === 'pct' ? function (x) { return pct(x); } : function (x) { return Math.round(x).toLocaleString(); }); }); }
  function sel() { return S.met && S.met.selected; }

  /* ---------- overview ---------- */
  function overview() {
    var d = S.dash, sm = d.summary || {}, tm = d.model && d.model.test_metrics || {}, m = d.model || {};
    $('dx-cards').innerHTML = stat(0, '', 'Total analyzed media', sm.total, 'int', (sm.images || 0) + ' images · ' + (sm.videos || 0) + ' videos') + stat(1, 'real', 'Genuine predictions', sm.real, 'int', 'classified REAL') + stat(2, 'fake', 'Manipulated predictions', sm.fake, 'int', 'classified FAKE') +
      stat(3, 'unc', 'Uncertain (not decided)', sm.uncertain, 'int', 'evidence insufficient') + stat(3, '', 'Avg. score of winning class', sm.avg_confidence, 'pct', sm.total ? 'mean of the winning probability' : 'no analyses yet') + stat(4, '', 'Test accuracy', tm.accuracy, 'pct', tm.accuracy == null ? 'no test evaluation stored' : 'held-out test split', 1) + stat(5, '', 'Test F1 score', tm.f1, 'pct', tm.f1 == null ? '' : 'harmonic mean of precision/recall', 1);
    animateStats($('dx-cards'));
    var p = $('dx-model'); p.className = 'dx-pill ' + (m.ready ? 'ok' : 'warn'); p.innerHTML = '<i></i>' + (m.ready ? E(m.architecture) + ' · ready' : 'Model not ready');
    if (!m.ready) $('dx-alert').innerHTML = DL.notice('warn', '<b>Model not ready.</b> ' + E(m.message || 'Train a model to enable analysis.')); else if (m.data_kind === 'smoke_test') $('dx-alert').innerHTML = DL.notice('warn', '<b>Synthetic smoke-test model.</b> Predictions are not meaningful.'); else $('dx-alert').innerHTML = '';
    if (sm.total) DL.charts.raw('c-pred', { type: 'doughnut', data: { labels: ['Genuine (REAL)', 'Manipulated (FAKE)', 'Uncertain'], datasets: [{ data: [sm.real, sm.fake, sm.uncertain || 0], backgroundColor: [C().real, C().fake, '#f59e0b'], borderColor: '#fff', borderWidth: 3 }] }, options: { cutout: '64%', plugins: { legend: { position: 'bottom' } } } }); else DL.charts.empty('c-pred', 'No analyses yet. Use “Analyze media”.');
    if (sm.total && sm.confidence_bins) DL.charts.raw('c-conf', { type: 'bar', data: { labels: ['50–60%', '60–70%', '70–80%', '80–90%', '90–100%'], datasets: [{ label: 'Analyses', data: sm.confidence_bins, backgroundColor: C().blue, borderRadius: 8 }] }, options: { plugins: { legend: { display: false } }, scales: { y: { beginAtZero: true, ticks: { precision: 0 }, grid: { color: C().grid } }, x: { grid: { display: false } } } } }); else DL.charts.empty('c-conf', 'No analyses yet.');
    var ps = d.dataset && d.dataset.per_split;
    if (ps && ps.train) { var L = ['train', 'val', 'test']; DL.charts.raw('c-split', { type: 'bar', data: { labels: ['Train', 'Validation', 'Test'], datasets: [{ label: 'REAL', data: L.map(function (k) { return ps[k].REAL; }), backgroundColor: C().real, borderRadius: 6 }, { label: 'FAKE', data: L.map(function (k) { return ps[k].FAKE; }), backgroundColor: C().fake, borderRadius: 6 }] }, options: { plugins: { legend: { position: 'bottom' } }, scales: { x: { stacked: true, grid: { display: false } }, y: { stacked: true, grid: { color: C().grid } } } } }); } else DL.charts.empty('c-split', 'Dataset not prepared yet.');
    var s = sel(), h = s && s.history;
    if (h && h.length) { var ep = h.map(function (_, i) { return 'Epoch ' + (i + 1); }); $('loss-sub').textContent = 'Run ' + s.name + ' · best epoch ' + s.best_epoch + (h.length > 3 && h[h.length - 1].train_loss < h[h.length - 1].val_loss * .8 ? ' · validation loss is noticeably above training loss (possible mild overfitting)' : '');
      DL.charts.raw('c-loss', { type: 'line', data: { labels: ep, datasets: [{ label: 'Train loss', data: h.map(function (e) { return e.train_loss; }), borderColor: C().blue, backgroundColor: 'rgba(37,99,235,.1)', tension: .3, fill: true, pointRadius: 3 }, { label: 'Validation loss', data: h.map(function (e) { return e.val_loss; }), borderColor: C().cyan, tension: .3, pointRadius: 3 }] }, options: { interaction: { mode: 'index', intersect: false }, plugins: { legend: { position: 'bottom' } }, scales: { y: { grid: { color: C().grid } }, x: { grid: { display: false } } } } }); } else DL.charts.empty('c-loss', 'Training curves appear after a model is trained.');
    var P = s && s.params || {};
    $('dx-modelcard').innerHTML = '<h3>Model information</h3>' + (m.ready ? '<dl class="dx-kv"><dt>Architecture</dt><dd>' + E(m.architecture) + '</dd><dt>Input size</dt><dd>' + E(P.img_size || '—') + ' × ' + E(P.img_size || '—') + '</dd><dt>Run</dt><dd>' + E(m.run_name || '—') + '</dd><dt>Trained on</dt><dd>' + (m.data_kind === 'real' ? 'real dataset' : E(m.data_kind)) + '</dd><dt>Version</dt><dd>' + E(m.model_version || '—') + '</dd><dt>Decision policy</dt><dd>' + (m.decision ? 'REAL ≤ ' + m.decision.t_real + ' · FAKE ≥ ' + m.decision.t_fake : '—') + '</dd><dt>Calibration</dt><dd>' + (m.calibration ? 'T = ' + m.calibration.temperature : '—') + '</dd><dt>Scope</dt><dd>AI-generated images</dd><dt>Optimizer</dt><dd>' + E(P.optimizer || '—') + ', lr ' + E(P.lr || '—') + '</dd><dt>Epochs run</dt><dd>' + (h ? h.length : '—') + '</dd><dt>Device</dt><dd>' + E(m.device) + '</dd><dt>Test images</dt><dd>' + (s && s.test ? s.test.n.toLocaleString() : '—') + '</dd></dl>' : '<p class="muted">No model loaded.</p>');
    $('dx-recent').innerHTML = histTable((d.recent || []).slice(0, 8));
  }
  function histTable(rows) {
    if (!rows.length) return '<div class="dx-empty">No analyses recorded yet. Analyses you run are stored here as metadata (not the image).</div>';
    return '<div class="dx-tbl-wrap"><table class="dx-table"><thead><tr><th>File</th><th>Type</th><th>Result</th><th>Confidence</th><th>When</th></tr></thead><tbody>' + rows.map(function (r) { var c = Math.max(r.fake_prob, 1 - r.fake_prob); return '<tr><td>' + E(r.file) + '</td><td>' + E(r.type) + '</td><td><span class="tag ' + E(r.prediction) + '">' + (r.prediction === 'REAL' ? 'Genuine' : r.prediction === 'FAKE' ? 'Manipulated' : 'Uncertain') + '</span></td><td><span class="dx-cbar"><i style="width:' + (c * 100) + '%"></i></span>' + pct(c) + '</td><td>' + E(when(r.time)) + '</td></tr>'; }).join('') + '</tbody></table></div>';
  }

  /* ---------- performance ---------- */
  function perfView() {
    var s = sel(); if (!s) { $('perf-cards').innerHTML = '<div class="dx-card"><div class="dx-empty">No evaluation yet. Train and evaluate a model first.</div></div>'; return; }
    var t = s.test, v = s.validation, tm = t && t.metrics || {}, vm = v && v.metrics || {}, pr = t ? 'Test' : 'Validation', mm = t ? tm : vm;
    $('perf-cards').innerHTML = [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1 score'], ['roc_auc', 'ROC-AUC']].map(function (k, i) { return stat(i, '', pr + ' ' + k[1].toLowerCase(), mm[k[0]], 'pct', pr + ' split · n = ' + (t || v).n.toLocaleString(), 1); }).join('') + stat(5, '', pr + ' log-loss', mm.log_loss, 'raw', 'lower is better');
    animateStats($('perf-cards')); $('perf-cards').querySelectorAll('.v[data-fmt=raw]').forEach(function (e) { e.textContent = mm.log_loss == null ? '—' : mm.log_loss.toFixed(3); });
    var cm = (t || v).confusion_matrix; $('cm-title').textContent = 'Confusion matrix (' + pr.toLowerCase() + ' split)';
    if (cm) { var M = cm.matrix, mx = Math.max.apply(null, [].concat(M[0], M[1])); function cell(n, good) { var a = .12 + .5 * n / mx; return '<div class="c" style="background:' + (good ? 'rgba(22,163,74,' : 'rgba(220,38,38,') + a.toFixed(2) + ')">' + n.toLocaleString() + '<small>' + (good ? 'correct' : 'wrong') + '</small></div>'; }
      $('dx-cm').innerHTML = '<div></div><div class="h">Predicted REAL</div><div class="h">Predicted FAKE</div><div class="h">Actual REAL</div>' + cell(M[0][0], 1) + cell(M[0][1], 0) + '<div class="h">Actual FAKE</div>' + cell(M[1][0], 0) + cell(M[1][1], 1); }
    var roc = (t || v).roc; if (roc && roc.fpr) DL.charts.raw('c-roc', { type: 'line', data: { labels: roc.fpr.map(function (x) { return x.toFixed(3); }), datasets: [{ label: 'ROC (AUC ' + pct(mm.roc_auc) + ')', data: roc.tpr, borderColor: C().blue, backgroundColor: 'rgba(37,99,235,.1)', fill: true, pointRadius: 0, tension: .2 }] }, options: { plugins: { legend: { position: 'bottom' } }, scales: { x: { title: { display: true, text: 'False positive rate' }, ticks: { maxTicksLimit: 6 }, grid: { display: false } }, y: { title: { display: true, text: 'True positive rate' }, min: 0, max: 1, grid: { color: C().grid } } } } }); else DL.charts.empty('c-roc', 'ROC data not stored.');
    var h = s.history; if (h && h.length) DL.charts.raw('c-acc', { type: 'line', data: { labels: h.map(function (_, i) { return 'Epoch ' + (i + 1); }), datasets: [{ label: 'Train accuracy', data: h.map(function (e) { return e.train_acc; }), borderColor: C().blue, tension: .3 }, { label: 'Validation accuracy', data: h.map(function (e) { return e.val_acc; }), borderColor: C().cyan, tension: .3 }] }, options: { plugins: { legend: { position: 'bottom' } }, scales: { y: { grid: { color: C().grid } }, x: { grid: { display: false } } } } }); else DL.charts.empty('c-acc', 'No history stored.');
    if (t && v) DL.charts.raw('c-vt', { type: 'bar', data: { labels: ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'], datasets: [{ label: 'Validation', data: ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'].map(function (k) { return vm[k]; }), backgroundColor: C().cyan, borderRadius: 6 }, { label: 'Test', data: ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'].map(function (k) { return tm[k]; }), backgroundColor: C().blue, borderRadius: 6 }] }, options: { plugins: { legend: { position: 'bottom' } }, scales: { y: { min: .8, max: 1, grid: { color: C().grid } }, x: { grid: { display: false } } } } }); else DL.charts.empty('c-vt', 'Needs both validation and test metrics.');
    $('perf-note').innerHTML = DL.notice('warn', '<b>Read with care.</b> These metrics describe images like the training data (' + E(s.data_kind === 'real' ? 'CIFAKE-style' : s.data_kind) + '). They are measured once on a held-out split and do not guarantee performance on other generators or edited images.');
  }

  /* ---------- experiments ---------- */
  function experiments() {
    var runs = S.runs || [], mr = (S.met && S.met.runs) || [];
    if (!runs.length) { $('dx-runs').innerHTML = '<div class="dx-empty">No MLflow runs recorded yet.</div>'; DL.charts.empty('c-runs', 'No runs.'); DL.charts.empty('c-runloss', 'No runs.'); return; }
    function f1(r) { var m = r.metrics || {}; return m.best_val_f1 != null ? m.best_val_f1 : m.val_f1; }
    DL.charts.raw('c-runs', { type: 'bar', data: { labels: runs.map(function (r) { return r.name; }), datasets: [{ label: 'Validation F1', data: runs.map(f1), backgroundColor: runs.map(function (r) { return r.selected_best ? C().real : C().blue; }), borderRadius: 8 }] }, options: { plugins: { legend: { display: false } }, scales: { y: { min: Math.max(0, Math.min.apply(null, runs.map(f1)) - .05), max: 1, grid: { color: C().grid } }, x: { grid: { display: false } } } } });
    $('dx-runs').innerHTML = '<div class="dx-tbl-wrap"><table class="dx-table"><thead><tr><th>Run</th><th>Architecture</th><th>lr</th><th>Batch</th><th>Optimizer</th><th>Best epoch</th><th>Val F1</th><th></th></tr></thead><tbody>' + runs.map(function (r) { var p = r.params || {}, x = mr.filter(function (q) { return q.name === r.name; })[0] || {}; return '<tr><td><b>' + E(r.name) + '</b></td><td>' + E(r.architecture || p.arch) + '</td><td>' + E(p.lr) + '</td><td>' + E(p.batch_size) + '</td><td>' + E(p.optimizer) + '</td><td>' + E(x.best_epoch == null ? '—' : x.best_epoch) + '</td><td>' + pct(f1(r)) + '</td><td>' + (r.selected_best ? '<span class="tag best">selected</span>' : '') + '</td></tr>'; }).join('') + '</tbody></table></div>';
    Promise.all(runs.map(function (r) { return S.hist[r.run_id] ? Promise.resolve(S.hist[r.run_id]) : getj('/api/mlflow/runs/' + r.run_id + '/history?metric=val_loss').then(function (d) { return (S.hist[r.run_id] = d.points || []); }).catch(function () { return []; }); })).then(function (all) {
      var n = Math.max.apply(null, all.map(function (a) { return a.length; })); if (!n) { DL.charts.empty('c-runloss', 'No per-epoch history.'); return; }
      DL.charts.raw('c-runloss', { type: 'line', data: { labels: Array.apply(null, Array(n)).map(function (_, i) { return 'Epoch ' + (i + 1); }), datasets: runs.map(function (r, i) { return { label: r.name, data: all[i].map(function (p) { return typeof p === 'object' ? p.value : p; }), borderColor: DL.charts.palette[i % 6], tension: .3, pointRadius: 2 }; }) }, options: { plugins: { legend: { position: 'bottom' } }, scales: { y: { grid: { color: C().grid } }, x: { grid: { display: false } } } } });
    });
  }

  /* ---------- history ---------- */
  function history() { var rows = (S.dash.recent || []).filter(function (r) { return S.filter === 'all' || r.prediction === S.filter; }); $('dx-hist').innerHTML = histTable(rows); }

  /* ---------- analyze ---------- */
  var IMG = ['jpg', 'jpeg', 'png'], VID = ['mp4', 'avi', 'mov'];
  function ext(n) { return (n.split('.').pop() || '').toLowerCase(); }
  function setFile(f) {
    if (!f) return; $('dx-err').innerHTML = ''; var e = ext(f.name), isImg = IMG.indexOf(e) >= 0, isVid = VID.indexOf(e) >= 0;
    if (!isImg && !isVid) return $('dx-err').innerHTML = DL.notice('err', 'Unsupported file type “.' + E(e) + '”. Use JPG, JPEG, PNG, MP4, AVI or MOV.');
    if (!f.size) return $('dx-err').innerHTML = DL.notice('err', 'This file is empty.');
    var max = (isImg ? 10 : 100) * 1048576; if (f.size > max) return $('dx-err').innerHTML = DL.notice('err', 'File too large (' + (f.size / 1048576).toFixed(1) + ' MB). Limit: ' + (isImg ? '10' : '100') + ' MB.');
    var url = URL.createObjectURL(f), fr = $('dx-frame'); fr.querySelectorAll('img,video').forEach(function (n) { n.remove(); }); $('dx-ph').style.display = 'none';
    var el = isImg ? new Image() : document.createElement('video'); el.alt = 'Selected media preview'; if (!isImg) { el.muted = true; el.controls = true; el.preload = 'metadata'; }
    el.onerror = function () {
      if (!isImg) { el.remove(); $('dx-ph').style.display = ''; $('dx-meta').textContent = f.name + ' · ' + (f.size / 1024 / 1024).toFixed(2) + ' MB · preview unavailable in this browser (the server can still analyze it)'; return; }
      el.remove(); $('dx-ph').style.display = ''; S.file = null; $('dx-run').disabled = true; $('dx-clear').disabled = true; $('dx-err').innerHTML = DL.notice('err', 'This file could not be read as an image. It may be corrupted.'); };
    el.onload = el.onloadedmetadata = function () { $('dx-meta').textContent = f.name + ' · ' + (f.size / 1024 / 1024).toFixed(2) + ' MB' + (isImg ? ' · ' + el.naturalWidth + '×' + el.naturalHeight : ' · video'); };
    el.src = url; fr.appendChild(el); S.file = f; S.kind = isImg ? 'image' : 'video'; $('dx-run').disabled = false; $('dx-clear').disabled = false;
  }
  function clearFile() { S.file = null; var fr = $('dx-frame'); fr.querySelectorAll('img,video').forEach(function (n) { n.remove(); }); $('dx-ph').style.display = ''; $('dx-run').disabled = true; $('dx-clear').disabled = true; $('dx-meta').textContent = ''; $('dx-file').value = ''; $('dx-up').hidden = true; }
  function prRow(cls, label, v, col) { return '<div class="dx-pr"><span>' + label + '</span><div class="t"><i style="background:' + col + '" data-w="' + v * 100 + '"></i></div><b>' + pct(v) + '</b></div>'; }
  function showResult(r) {
    var isV = S.kind === 'video', lab = isV ? (r.video_label || r.video_prediction) : r.prediction, g = r.images || {}, mdl = r.model || {};
    var conf = Math.max(r.fake_probability, r.real_probability);
    $('dx-result').innerHTML = '<h3>Result</h3><div class="dx-verdict ' + lab + '"><div class="b">' + (lab === 'REAL' ? 'GENUINE' : lab === 'FAKE' ? 'MANIPULATED' : 'UNCERTAIN') + '</div><div><div class="muted small">' + (isV ? 'Video-level estimate (' + (r.frames_analysed || '—') + ' frames)' : 'Model estimate') + ' · ' + lab + '</div><div style="font-weight:700">' + (lab === 'UNCERTAIN' ? 'Not decided — evidence insufficient' : 'Score ' + pct(conf)) + '</div></div></div>' + (r.uncertainty ? '<p class="small mb-2">' + E(r.uncertainty) + '</p>' : '') +
      prRow('r', 'REAL', r.real_probability, C().real) + prRow('f', 'FAKE', r.fake_probability, C().fake) +
      (isV && r.fake_frame_ratio != null ? '<p class="small muted mt-2 mb-1">' + pct(r.fake_frame_ratio, 0) + ' of analysed frames were classified FAKE.</p>' : '') +
      (g.overlay ? '<div class="mt-3"><div class="small muted mb-1">Grad-CAM (red = most influential regions)</div><img alt="Grad-CAM overlay" src="' + g.overlay + '" style="max-width:100%;max-height:220px;border-radius:14px;border:1px solid var(--line)"></div>' : '') +
      '<p class="small muted mt-3 mb-1">' + E(mdl.architecture || '') + ' · ' + r.processing_seconds + ' s' + (r.report_id ? ' · <a href="' + DL.api.reportUrl(r.report_id, 'json') + '" download>Report (JSON)</a>' : '') + '</p>' +
      DL.notice('warn', '<b>This is an estimate.</b> AI predictions can be wrong, and a high confidence is not a guarantee that media is genuine or manipulated.') + (mdl.data_kind === 'smoke_test' ? DL.notice('err', 'Synthetic smoke-test model: predictions are not meaningful.') : '');
    requestAnimationFrame(function () { requestAnimationFrame(function () { $('dx-result').querySelectorAll('.t i[data-w]').forEach(function (i) { i.style.width = i.dataset.w + '%'; }); }); });
  }
  async function pollJob(id) {
    var start = Date.now();
    for (;;) {
      var j = await DL.api.job(id), p = j.progress || { done: 0, total: 1 };
      if (j.status === 'done') return j.result;
      if (j.status === 'failed' || j.status === 'error' || j.error) { var e = new Error((j.error && j.error.message) || j.error || 'Video analysis failed.'); throw e; }
      $('dx-up-lbl').textContent = 'Analyzing frames ' + p.done + ' / ' + p.total + '…'; if (Date.now() - start > 600000) throw new Error('Video analysis timed out.');
      await new Promise(function (ok) { setTimeout(ok, 900); });
    }
  }
  async function run() {
    if (!S.file || S.busy) return; S.busy = true; $('dx-run').disabled = true; $('dx-err').innerHTML = ''; var up = $('dx-up'), bar = $('dx-up-i'), box = $('v-analyze'); up.hidden = false; bar.style.width = '0'; $('dx-up-pct').textContent = '0%'; $('dx-up-lbl').textContent = 'Uploading…'; up.querySelector('.dx-up-bar').classList.remove('indet'); box.classList.add('is-scanning');
    function prog(x) { bar.style.width = (x * 100) + '%'; $('dx-up-pct').textContent = Math.round(x * 100) + '%'; if (x >= 1) { $('dx-up-lbl').textContent = 'Analyzing on the server…'; $('dx-up-pct').textContent = ''; up.querySelector('.dx-up-bar').classList.add('indet'); } }
    try {
      var r;
      if (S.kind === 'image') r = await DL.api.analyzeImage(S.file, prog);
      else { var job = await DL.api.analyzeVideo(S.file, 2, 20, prog); r = await pollJob(job.job_id); }
      showResult(r); refresh();
    }
    catch (e) { $('dx-err').innerHTML = DL.notice(e.code === 'model_not_ready' ? 'warn' : 'err', '<b>' + (e.code === 'model_not_ready' ? 'Model not ready.' : 'Analysis stopped.') + '</b> ' + E(e.message) + ' No result was produced.'); }
    finally { S.busy = false; box.classList.remove('is-scanning'); up.hidden = true; $('dx-run').disabled = !S.file; }
  }

  /* ---------- shell ---------- */
  function show(name, push) {
    if (!VIEWS[name]) name = 'overview'; $('dx').classList.remove('menu-open'); $('dx-burger').setAttribute('aria-expanded', 'false'); if (S.view === name) return; S.view = name;
    document.querySelectorAll('.dx-view').forEach(function (v) { var on = v.id === 'v-' + name; v.hidden = !on; v.classList.toggle('is-active', on); });
    document.querySelectorAll('.dx-link').forEach(function (a) { a.classList.toggle('active', a.dataset.view === name); a.toggleAttribute('aria-current', a.dataset.view === name); });
    $('dx-eyebrow').textContent = VIEWS[name][0]; $('dx-title').textContent = VIEWS[name][1]; document.title = VIEWS[name][0] + ' · DeepLens Dashboard'; $('dx').classList.remove('menu-open'); $('dx-burger').setAttribute('aria-expanded', 'false');
    if (S.dash && !S.drawn[name]) { S.drawn[name] = 1; ({ overview: overview, performance: perfView, experiments: experiments, history: history }[name] || function () { })(); }
    else if (S.dash && name === 'overview') animateStats($('dx-cards'));
    if (push !== false && location.hash !== '#' + name) history_push(name); window.scrollTo({ top: 0, behavior: reduce ? 'auto' : 'smooth' });
  }
  function history_push(n) { try { window.history.pushState(null, '', '#' + n); } catch (e) { } }
  function refresh() { return getj('/api/dashboard').then(function (d) { S.dash = d; S.drawn = {}; var v = S.view; S.view = null; show(v, false); }); }
  function init() {
    document.addEventListener('click', function (e) { var a = e.target.closest && e.target.closest('[data-view]'); if (a) { e.preventDefault(); show(a.dataset.view); } });
    window.addEventListener('hashchange', function () { show((location.hash || '#overview').slice(1), false); }); window.addEventListener('popstate', function () { show((location.hash || '#overview').slice(1), false); });
    $('dx-burger').addEventListener('click', function () { var o = $('dx').classList.toggle('menu-open'); this.setAttribute('aria-expanded', o ? 'true' : 'false'); });
    function closeMenu() { $('dx').classList.remove('menu-open'); $('dx-burger').setAttribute('aria-expanded', 'false'); }
    $('dx-scrim').addEventListener('click', closeMenu);
    document.addEventListener('keydown', function (e) { if (e.key === 'Escape') closeMenu(); });
    var dz = $('dx-drop'), fi = $('dx-file'); dz.addEventListener('click', function () { if (!S.busy) fi.click(); }); dz.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); fi.click(); } });
    fi.addEventListener('change', function () { setFile(fi.files[0]); }); ['dragenter', 'dragover'].forEach(function (n) { dz.addEventListener(n, function (e) { e.preventDefault(); dz.classList.add('drag'); }); }); ['dragleave', 'drop'].forEach(function (n) { dz.addEventListener(n, function (e) { e.preventDefault(); dz.classList.remove('drag'); }); });
    dz.addEventListener('drop', function (e) { setFile(e.dataTransfer.files[0]); }); $('dx-run').addEventListener('click', run); $('dx-clear').addEventListener('click', clearFile);
    $('dx-filter').addEventListener('click', function (e) { var b = e.target.closest('button'); if (!b) return; S.filter = b.dataset.f; this.querySelectorAll('button').forEach(function (x) { x.classList.toggle('on', x === b); }); if (S.dash) history(); });
    Promise.all([getj('/api/dashboard'), getj('/api/model/metrics').catch(function () { return null; }), getj('/api/mlflow/runs').catch(function () { return null; })]).then(function (r) { S.dash = r[0]; S.met = r[1]; S.runs = r[2] && r[2].runs; show((location.hash || '#overview').slice(1), false); })
      .catch(function (e) { $('dx-alert').innerHTML = DL.notice('err', '<b>Could not load dashboard data.</b> ' + E(e.message)); $('dx-cards').innerHTML = ''; });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
