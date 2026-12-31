(function () {
  var $ = function (id) { return document.getElementById(id); }, file = null, busy = false, MAXMB = 100, vurl = null, dz = $('dz'), input = $('file-input');
  function stage(i, s) { var li = document.querySelectorAll('#stages li')[i]; if (li) li.className = s; }
  $('every').addEventListener('input', function () { $('every-v').textContent = this.value + ' s'; }); $('maxf').addEventListener('input', function () { $('maxf-v').textContent = this.value; });
  function setBusy(b) { busy = b; $('analyze').disabled = b || !file; $('analyze').textContent = b ? 'Analysing…' : 'Analyse video'; }
  function choose(f) {
    if (!f) return; $('result').innerHTML = ''; $('err').innerHTML = ''; var ext = (f.name.split('.').pop() || '').toLowerCase();
    if (['mp4', 'avi', 'mov'].indexOf(ext) < 0) return $('err').innerHTML = DL.notice('err', 'Unsupported file type. Please choose an MP4, AVI or MOV video.');
    if (f.size > MAXMB * 1024 * 1024) return $('err').innerHTML = DL.notice('err', 'This video is larger than ' + MAXMB + ' MB.');
    file = f; if (vurl) URL.revokeObjectURL(vurl); vurl = URL.createObjectURL(f);
    var v = document.createElement('video'); v.controls = true; v.src = vurl; v.preload = 'metadata'; $('preview').innerHTML = ''; $('preview').appendChild(v);
    var row = function (k, val) { return '<div><b>' + k + '</b><span>' + DL.esc(val) + '</span></div>'; };
    $('info').innerHTML = row('File', f.name) + row('Size', (f.size / 1048576).toFixed(1) + ' MB') + row('Format', ext.toUpperCase());
    v.onloadedmetadata = function () { $('info').innerHTML += row('Duration', v.duration.toFixed(1) + ' s') + row('Resolution', v.videoWidth + ' × ' + v.videoHeight); };
    $('work').classList.remove('d-none'); $('analyze').disabled = false;
  }
  ['dragenter', 'dragover'].forEach(function (e) { dz.addEventListener(e, function (ev) { ev.preventDefault(); dz.classList.add('drag'); }); });
  ['dragleave', 'drop'].forEach(function (e) { dz.addEventListener(e, function (ev) { ev.preventDefault(); dz.classList.remove('drag'); }); });
  dz.addEventListener('drop', function (e) { if (e.dataTransfer.files[0]) choose(e.dataTransfer.files[0]); });
  input.addEventListener('change', function () { choose(input.files[0]); });
  function render(r) {
    var cls = r.video_prediction.toLowerCase(), rows = r.frames, sc = rows.filter(function (x) { return x.face; }), C = DL.charts.colors;
    var h = '<div class="result ' + cls + '"><div class="tag">Video-level estimate — not proof</div><div class="big">' + r.video_prediction + '</div><p class="muted mb-1">Mean of frame-level FAKE probabilities (threshold 0.5), from ' + r.frames_analysed + ' analysed frame(s). An estimate from sampled frames, not a verdict on the whole video.</p>' +
      '<div class="pbar" style="--p:' + (r.real_probability * 100) + '%"><div class="r"></div><div class="f"></div></div><div class="plegend"><span class="r">REAL ' + DL.pct(r.real_probability) + '</span><span class="f">FAKE ' + DL.pct(r.fake_probability) + '</span></div>' +
      '<div class="meta-grid mt-3">' + [['Architecture', r.model.architecture], ['Frames flagged FAKE', DL.pct(r.fake_frame_ratio, 0)], ['Processing', r.processing_seconds + ' s'], ['Duration', r.video.duration_s + ' s']].map(function (m) { return '<div><b>' + m[0] + '</b><span>' + DL.esc(m[1]) + '</span></div>'; }).join('') + '</div></div>';
    if (r.model.data_kind === 'smoke_test') h += DL.notice('warn', '<b>Synthetic smoke-test model</b> — predictions are meaningless.');
    h += DL.notice('info', DL.esc(r.face_handling) + '. ' + DL.esc(r.aggregation) + '.');
    h += '<div class="card-dl static mt-3"><h3>Prediction timeline</h3><div class="chart-box"><canvas id="tl"></canvas></div><div class="timeline-strip" id="strip"></div></div>';
    h += '<div class="sec-head mt-4"><h2 style="font-size:1.4rem">Representative frames</h2></div><div class="rep-grid">' + r.representative_frames.map(function (f) { return '<figure><img src="' + f.image + '" alt="Frame at ' + f.time_s + ' s"><figcaption>t=' + f.time_s + 's · ' + f.label + ' (' + f.fake_prob.toFixed(2) + ')</figcaption></figure>'; }).join('') + '</div>';
    h += '<div class="d-flex gap-2 flex-wrap mt-3"><a class="btn-dl btn-sm2" download href="' + DL.api.reportUrl(r.report_id, 'json') + '">Report (JSON)</a><a class="btn-ghost btn-sm2" download href="' + DL.api.reportUrl(r.report_id, 'txt') + '">Report (TXT)</a></div>';
    $('result').innerHTML = h;
    DL.charts.raw('tl', { type: 'line', data: { datasets: [{ label: 'P(FAKE)', data: sc.map(function (x) { return { x: x.time_s, y: x.fake_prob }; }), borderColor: C.blue, pointRadius: 6, pointBackgroundColor: sc.map(function (x) { return x.fake_prob >= .5 ? C.fake : C.real; }), tension: .2 },
      { label: 'Threshold 0.5', data: [{ x: rows[0].time_s, y: .5 }, { x: rows[rows.length - 1].time_s, y: .5 }], borderColor: C.warn, borderDash: [6, 4], pointRadius: 0, borderWidth: 1 }] },
      options: { parsing: false, scales: { x: { type: 'linear', title: { display: true, text: 'Time (s)' } }, y: { min: 0, max: 1 } } } });
    $('strip').innerHTML = rows.map(function (x) { return '<i title="t=' + x.time_s + 's" style="background:' + (!x.face ? '#475569' : x.fake_prob >= .5 ? C.fake : C.real) + '"></i>'; }).join('');
  }
  async function poll(id) {
    for (;;) {
      var j = await DL.api.job(id), p = j.progress || { done: 0, total: 1 };
      $('bar').style.width = (40 + Math.round(55 * p.done / Math.max(p.total, 1))) + '%'; $('prog-text').textContent = j.status === 'queued' ? 'Queued…' : 'Analysing frame ' + p.done + ' of about ' + p.total + '…';
      if (j.status === 'done') return j.result; if (j.status === 'error') { var e = new Error(j.error.message); e.code = j.error.code; throw e; }
      await new Promise(function (r) { setTimeout(r, 700); });
    }
  }
  $('analyze').addEventListener('click', async function () {
    if (!file || busy) return; setBusy(true); $('err').innerHTML = ''; $('result').innerHTML = ''; $('stages-box').classList.remove('d-none');
    var lis = document.querySelectorAll('#stages li'); lis.forEach(function (l) { l.className = ''; }); $('bar').style.width = '0%'; stage(0, 'run');
    try {
      var job = await DL.api.analyzeVideo(file, $('every').value, $('maxf').value, function (p) { $('bar').style.width = Math.round(p * 40) + '%'; $('prog-text').textContent = 'Uploading… ' + Math.round(p * 100) + '%'; });
      stage(0, 'done'); stage(1, 'done'); stage(2, 'run'); stage(3, 'run'); var res = await poll(job.job_id); $('bar').style.width = '100%'; for (var i = 0; i < lis.length; i++) stage(i, 'done'); $('prog-text').textContent = 'Complete'; render(res);
    } catch (e) { lis.forEach(function (l, i) { if (l.className === 'run') stage(i, 'fail'); }); $('bar').style.width = '0%'; $('prog-text').textContent = ''; $('err').innerHTML = DL.notice(e.code === 'model_not_ready' ? 'warn' : 'err', '<b>Analysis stopped.</b> ' + DL.esc(e.message)); }
    finally { setBusy(false); }
  });
  DL.api.modelStatus().then(function (m) { if (!m.ready) $('model-warn').innerHTML = DL.notice('err', '<b>Model not ready.</b> ' + DL.esc(m.message)); else if (m.warning) $('model-warn').innerHTML = DL.notice('warn', DL.esc(m.warning)); }).catch(function (e) { $('model-warn').innerHTML = DL.notice('err', DL.esc(e.message)); });
})();
