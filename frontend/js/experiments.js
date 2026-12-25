(function () {
  var $ = function (id) { return document.getElementById(id); };
  function setStatus(st) {
    $('ml-status').innerHTML = DL.notice(st.run_count ? 'good' : 'warn', '<b>MLflow:</b> ' + (st.mlflow_installed ? 'installed' : 'not installed') + ' · store ' + (st.store_present ? 'found' : 'not found') + ' · ' + st.run_count + ' run(s) · UI ' + (st.ui_reachable ? 'reachable' : 'not running') + (st.champion ? ' · registry <code>' + DL.esc(st.registered_model) + '@champion</code> = v' + st.champion.version : ' · no registered champion yet') + ' — ' + DL.esc(st.message));
    $('ui-cmd').textContent = st.ui_command; $('ui-link').href = st.ui_url; $('ui-link').textContent = st.ui_reachable ? 'Open MLflow UI' : 'MLflow UI (start it first)';
  }
  async function load() {
    try {
      var r = await DL.api.mlflowRuns(), runs = r.runs; setStatus(r.status);
      if (!runs.length) { $('runs').innerHTML = '<div class="col-12">' + DL.notice('warn', '<b>No experiments yet.</b> Nothing is shown until you train. Run a real hyper-parameter search:<pre class="code mt-2 mb-0">python scripts/prepare_dataset.py\npython scripts/tune.py --trials 8 --epochs 6</pre>') + '</div>'; $('cmp').classList.add('d-none'); return; }
      var best = runs.filter(function (x) { return x.deployed; })[0];
      $('summary').innerHTML = [['Experiments', runs.length, 1], ['Finished', runs.filter(function (x) { return x.status === 'FINISHED'; }).length, 1], ['Selected model', best ? best.name : '—'], ['Experiment', r.status.experiment]].map(function (x) { return '<div class="col-6 col-lg-3"><div class="card-dl static stat"><div class="v' + (x[2] ? '' : ' sm') + '" data-n="' + (x[2] ? x[1] : '') + '">' + (x[2] ? 0 : DL.esc(x[1])) + '</div><div class="l">' + x[0] + '</div></div></div>'; }).join('');
      $('summary').querySelectorAll('[data-n]').forEach(function (el) { if (el.dataset.n !== '') DL.countUp(el, +el.dataset.n); });
      $('runs').innerHTML = runs.map(function (x) {
        var p = x.params, m = x.metrics;
        return '<div class="col-lg-6"><div class="card-dl static"><div class="d-flex justify-content-between align-items-start gap-2"><div><h3 style="margin:0">' + DL.esc(x.name) + (x.deployed ? ' <span class="badge-real">selected</span>' : '') + '</h3><div class="muted small mono">' + DL.esc(x.run_id) + '</div></div><span class="' + (x.status === 'FINISHED' ? 'badge-real' : 'badge-warn') + '">' + DL.esc(x.status) + '</span></div>' +
          '<div class="meta-grid mt-3">' + [['Architecture', x.architecture], ['Learning rate', p.lr], ['Batch size', p.batch_size], ['Max epochs', p.epochs_max], ['Epochs run', m.epochs_run], ['Optimizer', p.optimizer], ['Weight decay', p.weight_decay], ['Dropout', p.dropout], ['Image size', p.img_size], ['Seed', p.seed], ['Training time', m.training_duration_s == null ? '—' : m.training_duration_s.toFixed(0) + ' s']].map(function (k) { return '<div><b>' + k[0] + '</b><span>' + DL.esc(k[1] == null ? '—' : k[1]) + '</span></div>'; }).join('') + '</div>' +
          '<div class="meta-grid mt-2">' + [['Best val F1', m.best_val_f1], ['Best val loss', m.best_val_loss], ['Val precision', m.val_precision], ['Val recall', m.val_recall], ['Val ROC-AUC', m.val_roc_auc], ['Val accuracy', m.val_accuracy], ['Test F1 (selected only)', m.test_f1]].map(function (k) { return '<div><b>' + k[0] + '</b><span>' + DL.fmt(k[1]) + '</span></div>'; }).join('') + '</div>' +
          '<p class="small muted mt-2 mb-0">Data: ' + DL.esc(x.data_regime || '—') + ' · pretrained weights loaded: ' + DL.esc(p.pretrained_loaded) + ' · artifacts: ' + (x.artifacts.length ? x.artifacts.map(function (a) { return '<code>' + DL.esc(a) + '</code>'; }).join(' ') : 'see MLflow UI') + '</p></div></div>'; }).join('');
      var c = await DL.api.mlflowCompare(), C = DL.charts.colors; $('cmp').classList.remove('d-none'); $('best-run').textContent = c.best_run ? 'Best run by validation F1: ' + c.best_run : '';
      var ks = ['best_val_f1', 'val_precision', 'val_recall', 'val_roc_auc'];
      DL.charts.bar('c-bars', ['Val F1', 'Val precision', 'Val recall', 'Val ROC-AUC'], c.table.map(function (t, i) { return { label: t.name + (t.deployed ? ' (selected)' : ''), data: ks.map(function (k) { return t[k]; }), backgroundColor: DL.charts.palette[i % 6] }; }), { scales: { y: { min: 0, max: 1 } } });
      ['val_loss', 'train_loss'].forEach(function (k) { var cv = c.curves[k], n = Math.max.apply(null, cv.map(function (r) { return r.points.length; }).concat([0])); if (!n) return DL.charts.empty('c-' + k, 'No history');
        DL.charts.line('c-' + k, Array.from({ length: n }, function (_, i) { return 'Epoch ' + (i + 1); }), cv.map(function (r) { return { label: r.run, data: r.points.map(function (p) { return p.value; }) }; })); });
      $('cmp-table').innerHTML = c.table.slice().sort(function (a, b) { return (b.best_val_f1 || 0) - (a.best_val_f1 || 0); }).map(function (t) { return '<tr><td>' + DL.esc(t.name) + (t.deployed ? ' <span class="badge-real">selected</span>' : '') + '</td>' + ks.concat(['best_val_loss']).map(function (k) { return '<td>' + DL.fmt(t[k]) + '</td>'; }).join('') + '<td>' + (t.training_duration_s == null ? '—' : Math.round(t.training_duration_s)) + '</td></tr>'; }).join('');
    } catch (e) { $('ml-status').innerHTML = DL.notice('err', DL.esc(e.message)); }
    try {
      var tr = await DL.api.tuningReport(), eff = tr.hyperparameter_effects || {}, keys = Object.keys(eff);
      $('tuning').innerHTML = '<div class="card-dl static"><p class="mb-2"><b>' + tr.n_experiments + ' experiments executed</b> · selection: ' + DL.esc(tr.selection_metric) + ' · test set used for selection: <b>' + (tr.test_set_used_for_selection ? 'yes' : 'no') + '</b> · generated ' + DL.esc(tr.generated.replace('T', ' ')) + '</p>' +
        (keys.length ? '<div class="row g-3">' + keys.map(function (k, i) { return '<div class="col-md-6 col-xl-4"><h4>' + DL.esc(k) + '</h4><div class="chart-box" style="height:170px"><canvas id="e-' + i + '"></canvas></div></div>'; }).join('') + '</div><p class="small muted mt-2 mb-0">Mean validation F1 for each value of a hyper-parameter, over the executed runs only (an ablation, not a causal claim).</p>' : '<p class="muted mb-0">Hyper-parameter effects need at least two executed runs.</p>') + '</div>';
      keys.forEach(function (k, i) { var vals = Object.keys(eff[k]); DL.charts.bar('e-' + i, vals, [{ data: vals.map(function (v) { return eff[k][v].mean_val_f1; }), backgroundColor: DL.charts.colors.blue }], { scales: { y: { min: 0, max: 1 } } }); });
    } catch (e) { $('tuning').innerHTML = DL.notice('info', 'No tuning report yet — created by <code>python scripts/tune.py</code>.'); }
  }
  document.addEventListener('dl:ready', load);
})();
