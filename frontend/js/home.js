/* Home page: live model metrics + the interactive detection demo (real backend; the scanner runs only while the request is in flight). */
(function () {
  var $ = function (id) { return document.getElementById(id); }, file = null, busy = false;
  function perf() {
    DL.api.modelMetrics().then(function (m) {
      var s = m.selected, src = s.test ? s.test : s.validation, mt = src.metrics || {};
      $('perf-sub').textContent = (s.test ? 'Held-out TEST split' : 'Validation split (no test evaluation stored yet)') + ' · ' + src.n.toLocaleString() + ' images · run ' + s.name + '.';
      var keys = [['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'], ['f1', 'F1 score'], ['roc_auc', 'ROC-AUC']].filter(function (k) { return mt[k[0]] != null && !isNaN(mt[k[0]]); });
      $('perf').innerHTML = keys.map(function (k) { return '<div class="m reveal in"><div class="v">' + (mt[k[0]] * 100).toFixed(1) + '%</div><div class="l">' + k[1] + '</div><div class="bar"><i data-w="' + (mt[k[0]] * 100) + '"></i></div></div>'; }).join('');
      requestAnimationFrame(function () { requestAnimationFrame(function () { document.querySelectorAll('#perf .bar i').forEach(function (b) { b.style.width = b.getAttribute('data-w') + '%'; }); }); });
      var n = '<b>Read with care.</b> These numbers describe images like the training data and are measured on saved evaluation reports; new generators, sizes or edits can behave differently.';
      if (s.data_kind === 'smoke_test') n = '<b>Synthetic smoke-test model.</b> Trained on procedurally generated shapes only to prove the pipeline runs; these numbers say nothing about real performance.';
      $('perf-note').innerHTML = DL.notice('warn', n);
    }).catch(function (e) {
      $('perf-sub').textContent = 'No evaluation results yet.';
      $('perf').innerHTML = '<div class="m" style="grid-column:1/-1"><div class="l">Pending — nothing is shown until a model has been trained and evaluated.</div></div>';
      $('perf-note').innerHTML = DL.notice('info', DL.esc(e.message));
    });
  }
  function demo() {
    var dz = $('demo-dz'), input = $('demo-input'), frame = $('demo-frame'), box = $('demo-box');
    DL.api.modelStatus().then(function (m) { if (!m.ready) $('demo-warn').innerHTML = DL.notice('err', '<b>Model not ready.</b> ' + DL.esc(m.message)); else if (m.warning) $('demo-warn').innerHTML = DL.notice('warn', DL.esc(m.warning)); }).catch(function () { });
    function choose(f) {
      if (!f) return; $('demo-err').innerHTML = ''; $('demo-result').innerHTML = '';
      var ext = (f.name.split('.').pop() || '').toLowerCase();
      if (['jpg', 'jpeg', 'png'].indexOf(ext) < 0) return $('demo-err').innerHTML = DL.notice('err', 'Please choose a JPG, JPEG or PNG image.');
      if (!f.size || f.size > 10 * 1048576) return $('demo-err').innerHTML = DL.notice('err', f.size ? 'This image is larger than 10 MB.' : 'This file is empty.');
      var img = new Image(), url = URL.createObjectURL(f);
      img.onload = function () { dz.style.display = 'none'; var old = frame.querySelector('img'); if (old) old.remove(); img.alt = 'Selected image preview'; frame.appendChild(img); file = f;
        $('demo-meta').innerHTML = [['File', f.name], ['Dimensions', img.naturalWidth + ' × ' + img.naturalHeight], ['Size', (f.size / 1024).toFixed(1) + ' KB']].map(function (r) { return '<div><b>' + r[0] + '</b><span>' + DL.esc(r[1]) + '</span></div>'; }).join('');
        $('demo-btn').disabled = false; };
      img.onerror = function () { $('demo-err').innerHTML = DL.notice('err', 'This file could not be read as an image.'); };
      img.src = url;
    }
    ['dragenter', 'dragover'].forEach(function (e) { dz.addEventListener(e, function (ev) { ev.preventDefault(); dz.classList.add('drag'); }); });
    ['dragleave', 'drop'].forEach(function (e) { dz.addEventListener(e, function (ev) { ev.preventDefault(); dz.classList.remove('drag'); }); });
    dz.addEventListener('drop', function (e) { choose(e.dataTransfer.files[0]); }); input.addEventListener('change', function () { choose(input.files[0]); });
    dz.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
    frame.addEventListener('dblclick', function () { dz.style.display = ''; input.value = ''; input.click(); });
    $('demo-btn').addEventListener('click', async function () {
      if (!file || busy) return; busy = true; $('demo-btn').disabled = true; $('demo-btn').textContent = 'Analysing…'; $('demo-err').innerHTML = ''; $('demo-result').innerHTML = ''; box.classList.add('is-scanning');
      try { render(await DL.api.analyzeImage(file)); }
      catch (e) { $('demo-err').innerHTML = DL.notice(e.code === 'model_not_ready' ? 'warn' : 'err', '<b>' + (e.code === 'model_not_ready' ? 'Model not ready.' : 'Analysis stopped.') + '</b> ' + DL.esc(e.message) + ' No result was produced.'); }
      finally { busy = false; box.classList.remove('is-scanning'); $('demo-btn').disabled = false; $('demo-btn').textContent = 'Analyse again'; }
    });
    function render(r) {
      var cls = r.prediction.toLowerCase(), g = r.images || {};
      $('demo-result').innerHTML = '<div class="verdict ' + cls + '"><div class="badge3d">' + r.prediction + '</div><div><div class="muted small">Model estimate — not proof</div>' + (r.uncertainty ? '<div class="small mb-2">' + DL.esc(r.uncertainty) + '</div>' : '') + '' +
        '<div class="prob-row r"><span>REAL</span><div class="t"><i></i></div><b>' + DL.pct(r.real_probability) + '</b></div><div class="prob-row f"><span>FAKE</span><div class="t"><i></i></div><b>' + DL.pct(r.fake_probability) + '</b></div></div></div>' +
        '<div class="small muted mt-2">' + DL.esc(r.model.architecture) + ' · ' + r.processing_seconds + ' s · ' + DL.esc(r.model.device) + '</div>' +
        (g.overlay ? '<details class="mt-2"><summary>Grad-CAM overlay</summary><img alt="Grad-CAM overlay" src="' + g.overlay + '" style="max-width:220px;border-radius:12px;margin-top:.5rem"></details>' : '') +
        (r.model.data_kind === 'smoke_test' ? DL.notice('warn', 'Synthetic smoke-test model — predictions are not meaningful.') : '');
      var b = document.querySelectorAll('#demo-result .t i'); requestAnimationFrame(function () { requestAnimationFrame(function () { b[0].style.width = r.real_probability * 100 + '%'; b[1].style.width = r.fake_probability * 100 + '%'; }); });
    }
  }
  document.addEventListener('dl:ready', function () { perf(); demo(); });
})();
