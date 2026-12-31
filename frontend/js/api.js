/* DeepLens API client. Every endpoint returns {ok, data} or {ok:false, error:{code,message}}. */
window.DL = window.DL || {};
(function () {
  function fail(json, status) { var e = new Error((json && json.error && json.error.message) || ('Request failed (' + status + ')')); e.code = (json && json.error && json.error.code) || 'http_' + status; e.status = status; return e; }
  async function req(method, path, body, json) {
    var r; try { r = await fetch(path, { method: method, body: json ? JSON.stringify(json) : body, headers: json ? { Accept: 'application/json', 'Content-Type': 'application/json' } : { Accept: 'application/json' } }); }
    catch (err) { var e = new Error('Cannot reach the DeepLens server. Is `python run.py` still running?'); e.code = 'network'; throw e; }
    var json = null; try { json = await r.json(); } catch (err) { /* non-JSON */ }
    if (!r.ok || !json || json.ok === false) throw fail(json, r.status);
    return json.data;
  }
  function upload(path, form, onProgress) {
    return new Promise(function (resolve, reject) {
      var x = new XMLHttpRequest(); x.open('POST', path); x.responseType = 'json'; x.setRequestHeader('Accept', 'application/json');
      if (x.upload && onProgress) x.upload.onprogress = function (ev) { if (ev.lengthComputable) onProgress(ev.loaded / ev.total); };
      x.onload = function () { var j = x.response; if (x.status >= 200 && x.status < 300 && j && j.ok) resolve(j.data); else reject(fail(j, x.status)); };
      x.onerror = function () { var e = new Error('Cannot reach the DeepLens server. Is `python run.py` still running?'); e.code = 'network'; reject(e); };
      x.send(form);
    });
  }
  DL.api = {
    health: function () { return req('GET', '/api/health'); }, dashboard: function () { return req('GET', '/api/dashboard'); }, clearHistory: function () { return req('DELETE', '/api/dashboard/history'); },
    modelStatus: function () { return req('GET', '/api/model/status'); }, modelMetrics: function (id) { return req('GET', '/api/model/metrics' + (id ? '?run_id=' + encodeURIComponent(id) : '')); },
    datasetStatus: function (deep, refresh) { return req('GET', '/api/dataset/status?deep=' + (deep ? 1 : 0) + (refresh ? '&refresh=1' : '')); },
    mlflowStatus: function () { return req('GET', '/api/mlflow/status'); }, mlflowRuns: function () { return req('GET', '/api/mlflow/runs'); }, mlflowCompare: function () { return req('GET', '/api/mlflow/compare'); },
    tuningReport: function () { return req('GET', '/api/experiments/report'); }, audioStatus: function () { return req('GET', '/api/audio/status'); },
    analyzeImage: function (file, onProgress) { var f = new FormData(); f.append('file', file); f.append('gradcam', '1'); return upload('/api/analyze/image', f, onProgress); },
    analyzeVideo: function (file, every, maxFrames, onProgress) { var f = new FormData(); f.append('file', file); f.append('every_n_seconds', every); f.append('max_frames', maxFrames); return upload('/api/analyze/video', f, onProgress); },
    job: function (id) { return req('GET', '/api/jobs/' + encodeURIComponent(id)); }, reportUrl: function (id, fmt) { return '/api/reports/' + encodeURIComponent(id) + '?format=' + fmt + '&download=1'; }
  };
})();
