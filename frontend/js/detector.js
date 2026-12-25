(function () {
  var $ = function (id) { return document.getElementById(id); }, MAX = 10, file = null, busy = false, dz = $('dz'), input = $('file-input');
  function stage(i, s) { var li = document.querySelectorAll('#stages li')[i]; if (li) li.className = s; }
  function setBusy(b) { busy = b; $('analyze').disabled = b || !file; $('analyze').textContent = b ? 'Analysing…' : 'Analyse image'; }
  function choose(f) {
    if (!f) return; $('result').innerHTML = ''; $('err').innerHTML = '';
    var ext = (f.name.split('.').pop() || '').toLowerCase();
    if (['jpg', 'jpeg', 'png'].indexOf(ext) < 0) return $('err').innerHTML = DL.notice('err', 'Unsupported file type. Please choose a JPG, JPEG or PNG image.');
    if (f.size === 0) return $('err').innerHTML = DL.notice('err', 'This file is empty.');
    if (f.size > MAX * 1024 * 1024) return $('err').innerHTML = DL.notice('err', 'This image is larger than ' + MAX + ' MB.');
    file = f; var url = URL.createObjectURL(f), img = new Image();
    img.onload = function () {
      $('preview').innerHTML = '<div class="scan-beam"></div>'; img.alt = 'Selected image preview'; $('preview').appendChild(img);
      $('info').innerHTML = [['File', f.name], ['Dimensions', img.naturalWidth + ' × ' + img.naturalHeight + ' px'], ['Size', (f.size / 1024).toFixed(1) + ' KB'], ['Format', ext.toUpperCase()]].map(function (r) { return '<div><b>' + r[0] + '</b><span>' + DL.esc(r[1]) + '</span></div>'; }).join('');
      $('work').classList.remove('d-none'); $('analyze').disabled = false;
    };
    img.onerror = function () { file = null; $('err').innerHTML = DL.notice('err', 'This file could not be read as an image (it may be corrupt).'); };
    img.src = url;
  }
  ['dragenter', 'dragover'].forEach(function (e) { dz.addEventListener(e, function (ev) { ev.preventDefault(); dz.classList.add('drag'); }); });
  ['dragleave', 'drop'].forEach(function (e) { dz.addEventListener(e, function (ev) { ev.preventDefault(); dz.classList.remove('drag'); }); });
  dz.addEventListener('drop', function (e) { if (e.dataTransfer.files[0]) choose(e.dataTransfer.files[0]); });
  input.addEventListener('change', function () { choose(input.files[0]); });
  dz.addEventListener('keydown', function (e) { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });

  function render(r) {
    var cls = r.prediction.toLowerCase(), g = r.images || {}, m = r.model, pre = r.preprocessing;
    var dec = r.decision || {}, sc = r.scope || {};
    var meta = [['Decision', r.prediction], ['Detection category', 'AI-generated image detection (whole image)'], ['Architecture', m.architecture], ['Model version', (m.model_version || '—') + ' · run ' + String(m.run_id || '—').slice(0, 8)], ['Model run', m.run_name || '—'], ['Model source', m.source], ['Input to network', m.input + ' RGB'], ['Device', m.device], ['Analysed at', r.analysis_date.replace('T', ' ')], ['Processing time', r.processing_seconds + ' s']];
    var h = '<div class="result ' + cls + '"><div class="tag">Model estimate — not proof</div><div class="big">' + r.prediction + '</div>' +
      (r.prediction === 'UNCERTAIN' ? '<p class="mb-1"><b>The platform cannot make a reliable call on this image.</b> ' + DL.esc(r.uncertainty || '') + '</p>' : '') +
      '<p class="muted mb-1">Calibrated model scores (temperature-scaled softmax). They describe how the model scores this image, not a verified probability that it is authentic or fake.</p>' +
      '<div class="pbar" style="--p:0%"><div class="r"></div><div class="f"></div></div><div class="plegend"><span class="r">REAL ' + DL.pct(r.real_probability) + '</span><span class="f">FAKE ' + DL.pct(r.fake_probability) + '</span></div>' +
      (dec.t_fake != null ? '<p class="scope-note mb-0">Policy chosen on validation data: REAL if P(FAKE) ≤ ' + dec.t_real + ', FAKE if ≥ ' + dec.t_fake + ', otherwise UNCERTAIN.</p>' : '') +
      '<div class="meta-grid mt-3">' + meta.map(function (x) { return '<div><b>' + x[0] + '</b><span>' + DL.esc(x[1]) + '</span></div>'; }).join('') + '</div></div>';
    if (m.data_kind === 'smoke_test') h += DL.notice('warn', '<b>Synthetic smoke-test model.</b> It was trained on procedurally generated shapes to prove the pipeline runs. Its predictions are meaningless.');
    if (sc.note) h += DL.notice('info', '<b>Scope:</b> ' + DL.esc(sc.note) + ' Face-manipulation and image-editing detection are not supported.');
    if (dec.limitations && dec.limitations.length) h += DL.notice('warn', '<b>Outside the validated range.</b> ' + DL.esc(dec.limitations.join(' ')));
    h += DL.notice('info', '<b>Preprocessing used:</b> ' + DL.esc(pre.steps.join(' → ')) + '.');
    if (g.heatmap) h += '<div class="sec-head mt-4"><h2 style="font-size:1.5rem">Grad-CAM explanation</h2><p>Regions of the input that most influenced this prediction.</p></div><div class="gc-grid">' +
      [['original', 'Uploaded image'], ['model_input', 'Network input (' + m.input + ')'], ['heatmap', 'Grad-CAM heatmap'], ['overlay', 'Heatmap overlay']].map(function (x) { return '<figure><img src="' + g[x[0]] + '" alt="' + x[1] + '"><figcaption>' + x[1] + '</figcaption></figure>'; }).join('') + '</div>' +
      DL.notice('info', 'Grad-CAM highlights regions that influenced the model’s prediction. It is an interpretation of model behaviour and does not independently establish whether an image is authentic or AI-generated.');
    h += DL.notice('warn', '<b>Disclaimer:</b> ' + DL.esc(r.disclaimer) + '');
    h += '<div class="d-flex gap-2 flex-wrap mt-3"><a class="btn-dl btn-sm2" download href="' + DL.api.reportUrl(r.report_id, 'json') + '">Download report (JSON)</a><a class="btn-ghost btn-sm2" download href="' + DL.api.reportUrl(r.report_id, 'txt') + '">Download report (TXT)</a><a class="btn-ghost btn-sm2" download href="' + DL.api.reportUrl(r.report_id, 'pdf') + '">Download report (PDF)</a></div>';
    $('result').innerHTML = h; var bar = document.querySelector('#result .pbar'); requestAnimationFrame(function () { requestAnimationFrame(function () { if (bar) bar.style.setProperty('--p', (r.real_probability * 100) + '%'); }); });
    $('result').scrollIntoView({ behavior: DL.reduce ? 'auto' : 'smooth', block: 'start' });
  }

  $('analyze').addEventListener('click', async function () {
    if (!file || busy) return; setBusy(true); $('preview').classList.add('is-scanning'); $('err').innerHTML = ''; $('result').innerHTML = ''; $('stages-box').classList.remove('d-none');
    var lis = document.querySelectorAll('#stages li'); lis.forEach(function (l) { l.className = ''; }); $('bar').style.width = '0%'; stage(0, 'run');
    try {
      var data = await DL.api.analyzeImage(file, function (p) { $('bar').style.width = Math.round(p * 40) + '%'; if (p >= 1) { stage(0, 'done'); stage(1, 'run'); } });
      $('bar').style.width = '100%'; for (var i = 0; i < lis.length; i++) stage(i, 'done'); render(data);
    } catch (e) {
      var k = 0; lis.forEach(function (l, i) { if (l.className === 'run') k = i; }); stage(k, 'fail'); $('bar').style.width = '0%';
      $('err').innerHTML = DL.notice(e.code === 'model_not_ready' ? 'warn' : 'err', '<b>' + (e.code === 'model_not_ready' ? 'Model not ready.' : 'Analysis stopped.') + '</b> ' + DL.esc(e.message));
    } finally { setBusy(false); $('preview').classList.remove('is-scanning'); }
  });
  DL.api.modelStatus().then(function (m) {
    $('model-card').innerHTML = [['Architecture', m.architecture || '—'], ['Status', m.ready ? 'ready' : 'not trained'], ['Input size', m.input_size ? m.input_size + '×' + m.input_size : '—'], ['Device', m.device || '—']].map(function (x) { return '<div><b>' + x[0] + '</b><span>' + DL.esc(x[1]) + '</span></div>'; }).join('');
    if (!m.ready) $('model-warn').innerHTML = DL.notice('err', '<b>Model not ready.</b> ' + DL.esc(m.message)); else if (m.warning) $('model-warn').innerHTML = DL.notice('warn', DL.esc(m.warning));
  }).catch(function (e) { $('model-warn').innerHTML = DL.notice('err', DL.esc(e.message)); });
})();
