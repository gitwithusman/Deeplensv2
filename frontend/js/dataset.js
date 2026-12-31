(function () {
  var $ = function (id) { return document.getElementById(id); };
  async function load(deep, refresh) {
    $('state').innerHTML = '<div class="skeleton" style="height:80px"></div>';
    try {
      var d = await DL.api.datasetStatus(deep, refresh), t = d.totals, st = d.stats, C = DL.charts.colors;
      var kind = { ready: ['good', 'Prepared and verified'], smoke_test: ['warn', 'Synthetic smoke-test data (pipeline proof only)'], partial: ['warn', 'Partially prepared'], missing: ['err', 'Not prepared'] }[d.state] || ['info', d.state];
      $('state').innerHTML = DL.notice(kind[0], '<b>Dataset status: ' + DL.esc(kind[1]) + '.</b> ' + (d.populated ? t.files + ' image files found on disk.' : 'No images exist yet — folders alone do not count as a dataset.'));
      var per = st ? st.per_split : null, sc = function (k) { return per ? (per[k].REAL + per[k].FAKE) : '—'; };
      $('cells').innerHTML = [['Total images (prepared)', st ? st.total_images : t.files], ['REAL images', st ? st.real : t.real], ['FAKE images', st ? st.fake : t.fake], ['Training', sc('train')], ['Validation', sc('val')], ['Testing', sc('test')],
        ['Formats', st ? Object.keys(st.formats).join(', ').toUpperCase() : '—'], ['Typical size', st && st.size_range.most_common ? st.size_range.most_common + ' px' : '—'], ['Rejected', st ? st.rejected.total : '—'], ['Source groups', st ? st.groups : '—']].map(function (c) { return '<div class="col-6 col-lg-3"><div class="card-dl static stat"><div class="v sm">' + DL.esc(typeof c[1] === 'number' ? c[1].toLocaleString() : c[1]) + '</div><div class="l">' + c[0] + '</div></div></div>'; }).join('');
      if (st) { DL.charts.doughnut('c-class', ['REAL', 'FAKE'], [st.real, st.fake], [C.real, C.fake]);
        DL.charts.bar('c-split', ['train', 'val', 'test'], [{ label: 'REAL', data: ['train', 'val', 'test'].map(function (k) { return per[k].REAL; }), backgroundColor: C.real }, { label: 'FAKE', data: ['train', 'val', 'test'].map(function (k) { return per[k].FAKE; }), backgroundColor: C.fake }], { scales: { x: { stacked: true }, y: { stacked: true, beginAtZero: true } } });
        var rj = st.rejected.by_reason || {}, rk = Object.keys(rj); if (rk.length) DL.charts.bar('c-rej', rk, [{ data: rk.map(function (k) { return rj[k]; }), backgroundColor: C.warn }], { indexAxis: 'y' }); else DL.charts.empty('c-rej', 'No images were rejected');
        $('prep').innerHTML = 'Prepared ' + DL.esc(st.generated.replace('T', ' ')) + ' · seed ' + st.seed + ' · split ratios ' + DL.esc(JSON.stringify(st.ratios)) + ' · class weights (train) ' + DL.esc((st.class_weights_train || []).map(function (x) { return x.toFixed(3); }).join(' / '));
      } else { ['c-class', 'c-split', 'c-rej'].forEach(function (id) { DL.charts.empty(id, 'Pending — run prepare_dataset.py'); }); $('prep').textContent = ''; }
      $('checks').innerHTML = d.checks.map(function (c) { return '<div class="check"><span class="dot ' + c.status + '"></span><div><b>' + DL.esc(c.name) + '</b><span>' + DL.esc(c.detail) + '</span></div></div>'; }).join('');
      $('deep').innerHTML = d.deep ? DL.notice('info', 'Deep scan re-opened ' + d.deep.checked + ' file(s): ' + d.deep.corrupted_count + ' unreadable, ' + d.deep.duplicate_count + ' duplicate(s), ' + d.deep.small_images + ' very small.') : '';
      $('how').innerHTML = d.populated && d.state !== 'missing' ? '' : '<pre class="code">' + DL.esc(d.how_to_prepare.join('\n')) + '</pre>';
      $('imports').innerHTML = d.imports.length ? d.imports.map(function (i) { return '<div class="check"><span class="dot ok"></span><div><b>' + DL.esc(i.dataset) + '</b><span>copied ' + DL.esc(JSON.stringify(i.copied)) + ' · ' + DL.esc(i.at.replace('T', ' ')) + '</span></div></div>'; }).join('') : '<p class="muted">No import recorded yet (data/metadata/import_manifest.json).</p>';
    } catch (e) { $('state').innerHTML = DL.notice('err', DL.esc(e.message)); }
  }
  $('deep-btn').addEventListener('click', function () { load(true, true); }); $('quick-btn').addEventListener('click', function () { load(false, true); });
  document.addEventListener('dl:ready', function () { load(false, false); });
})();
