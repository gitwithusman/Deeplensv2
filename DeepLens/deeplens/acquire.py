"""Real REAL/FAKE dataset acquisition: download -> verify -> extract -> detect classes -> organise into train/validation/test.

Target layout (created under data/datasets/):
    real_fake_dataset.zip                      the downloaded archive (kept, so it is never downloaded twice)
    download_manifest.json                     source, size, sha256, when (no credentials are ever written)
    extracted/{train,validation,test}/{REAL,FAKE}/*.jpg|png

Sources are tried in order and each failure is reported honestly:
  1. direct URL        --url / DEEPLENS_DATASET_URL  (any public ZIP that contains REAL and FAKE image folders)
  2. Kaggle            CIFAKE (birdy654/cifake-real-and-ai-generated-synthetic-images) - needs a free Kaggle login
  3. Hugging Face hub  public CIFAKE-style parquet mirrors, discovered through the public API at run time
Nothing here ever fabricates images or pretends a download worked.
"""
from __future__ import annotations
import hashlib, json, os, random, re, shutil, time, urllib.error, urllib.parse, urllib.request, zipfile
from datetime import datetime
from pathlib import Path
from typing import Callable
import config

IMG_EXTS = (".jpg", ".jpeg", ".png")
KAGGLE_SLUG = "birdy654/cifake-real-and-ai-generated-synthetic-images"
UA = "DeepLens-dataset-downloader/1.0"
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "validation", "valid": "validation", "validation": "validation", "test": "test", "testing": "test"}
SPLITS = ("train", "validation", "test")
CLASS_ALIASES = {"real": "REAL", "fake": "FAKE"}


class AcquireError(RuntimeError):
    """A download/extract problem with a message that tells the user what to do next."""


class AuthRequired(AcquireError):
    pass


Log = Callable[[str], None]


def _say(log: Log | None, msg: str) -> None:
    (log or print)(msg)


# ----------------------------------------------------------------------------- HTTP (resumable, redirect-safe)
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # surface 3xx so credentials are never forwarded to another host
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def _open(url: str, headers: dict | None = None, start: int = 0, timeout: int = 30, max_redirects: int = 6):
    hdrs = {"User-Agent": UA, **(headers or {})}
    if start:
        hdrs["Range"] = f"bytes={start}-"
    for _ in range(max_redirects + 1):
        try:
            return _opener.open(urllib.request.Request(url, headers=hdrs), timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
                nxt = urllib.parse.urljoin(url, e.headers["Location"])
                if urllib.parse.urlparse(nxt).netloc != urllib.parse.urlparse(url).netloc:
                    hdrs.pop("Authorization", None)         # never send credentials to a different host
                url = nxt
                continue
            raise
    raise AcquireError("Too many redirects.")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, headers: dict | None = None, retries: int = 5, log: Log | None = None,
                  expected_sha256: str | None = None) -> Path:
    """Download `url` to `dest`, resuming an interrupted `.part` file with HTTP Range requests and retrying with back-off."""
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        try:
            resp = _open(url, headers, have)
            status = getattr(resp, "status", 200)
            total = None
            if status == 206:
                m = re.search(r"/(\d+)$", resp.headers.get("Content-Range", ""))
                total = int(m.group(1)) if m else None
            else:                                              # server ignored Range (or fresh start): restart cleanly
                have = 0
                cl = resp.headers.get("Content-Length"); total = int(cl) if cl and cl.isdigit() else None
            mode = "ab" if status == 206 and have else "wb"
            if mode == "ab":
                _say(log, f"  resuming at {have/1e6:.1f} MB")
            done, shown = have, 0
            with open(part, mode) as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk); done += len(chunk)
                    if time.time() - shown > 2:
                        shown = time.time()
                        _say(log, f"  {done/1e6:8.1f} MB" + (f" / {total/1e6:.1f} MB ({done*100//max(total,1)}%)" if total else ""))
            if total and part.stat().st_size < total:
                raise AcquireError(f"connection closed early ({part.stat().st_size} of {total} bytes)")
            break
        except urllib.error.HTTPError as e:
            if e.code == 416 and part.exists():                # range not satisfiable: the .part file is already complete
                break
            if e.code in (401, 403):
                raise AuthRequired(f"HTTP {e.code}: the server requires authentication or the dataset is gated ({url.split('?')[0]}).")
            if e.code == 404:
                raise AcquireError(f"HTTP 404: not found ({url.split('?')[0]}).")
            last_err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, AcquireError) as e:
            last_err = e
        wait = min(30, 2 ** attempt)
        _say(log, f"  attempt {attempt}/{retries} failed ({type(last_err).__name__}: {str(last_err)[:120]}); retrying in {wait}s")
        time.sleep(wait if retries > 1 else 0)
    else:
        raise AcquireError(f"Download failed after {retries} attempts: {last_err}. The partial file is kept so the next run resumes it.")
    part.replace(dest)
    if expected_sha256 and sha256_of(dest).lower() != expected_sha256.lower():
        dest.unlink(missing_ok=True)
        raise AcquireError("SHA-256 mismatch: the downloaded file is not the expected archive and was deleted.")
    return dest


# ----------------------------------------------------------------------------- archive verification
def verify_zip(path: Path) -> dict:
    """CRC-check every member and count the images. Raises AcquireError for corrupt/empty/non-image archives."""
    path = Path(path)
    if not path.exists():
        raise AcquireError(f"{path} does not exist.")
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad:
                raise AcquireError(f"Corrupt ZIP: member '{bad}' failed its CRC check.")
            names = [n for n in z.namelist() if not n.endswith("/") and "__MACOSX" not in n]
    except zipfile.BadZipFile:
        raise AcquireError("The file is not a valid ZIP archive (interrupted or HTML error page).")
    imgs = [n for n in names if n.lower().endswith(IMG_EXTS)]
    if not imgs:
        raise AcquireError("The ZIP contains no JPG/PNG images.")
    return {"members": len(names), "images": len(imgs), "bytes": path.stat().st_size}


def safe_extract(zip_path: Path, dest: Path, log: Log | None = None) -> int:
    """Extract image members only, refusing path traversal. Returns the number of images written."""
    dest = Path(dest).resolve(); dest.mkdir(parents=True, exist_ok=True); n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir() or "__MACOSX" in info.filename or not info.filename.lower().endswith(IMG_EXTS):
                continue
            target = (dest / info.filename).resolve()
            if dest not in target.parents:
                raise AcquireError(f"Unsafe path inside archive: {info.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
            n += 1
            if n % 20000 == 0:
                _say(log, f"  extracted {n} images")
    return n


# ----------------------------------------------------------------------------- class / split detection + organisation
def _class_of(parts: tuple[str, ...]) -> tuple[str | None, int]:
    """Nearest ancestor folder named real/fake (case-insensitive) -> (class, index of that folder in parts)."""
    for i in range(len(parts) - 1, -1, -1):
        c = CLASS_ALIASES.get(parts[i].lower())
        if c:
            return c, i
    return None, -1


def scan_layout(root: Path) -> list[dict]:
    """Return one record per image: {path, cls, split|None, rel}. Detects REAL/FAKE folders and train/val/test ancestors."""
    root = Path(root); out = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMG_EXTS and "__MACOSX" not in p.parts:
            rel = p.relative_to(root); parts = rel.parts[:-1]
            cls, ci = _class_of(parts)
            if cls is None:
                continue
            split = next((SPLIT_ALIASES[x.lower()] for x in parts[:ci] if x.lower() in SPLIT_ALIASES), None)
            out.append({"path": p, "cls": cls, "split": split, "rel": rel})
    return out


def _bucket(key: str, seed: int) -> float:
    return int(hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


_GROUP_RE = re.compile(r"^(?P<g>.+?)[\s_\-]*\(\d+\)$")


def _group(rec: dict) -> str:
    stem = rec["path"].stem; m = _GROUP_RE.match(stem)
    return f"{rec['cls']}/{m.group('g') if m else stem}"


def assign_splits(records: list[dict], seed: int = config.SEED, val: float = 0.15, test: float = 0.15,
                  max_per_class: int | None = None) -> list[dict]:
    """Keep the dataset's own splits when it has them; carve a validation split out of train (by source group, never
    by single image) when only train/test exist; otherwise split everything by source group."""
    rng = random.Random(seed)
    if max_per_class:
        kept = []
        for c in ("REAL", "FAKE"):
            pool = sorted((r for r in records if r["cls"] == c), key=lambda r: str(r["rel"]))
            kept += rng.sample(pool, min(max_per_class, len(pool)))
        records = kept
    have = {r["split"] for r in records if r["split"]}
    for r in records:
        g = _bucket(_group(r), seed)
        if r["split"] is None:
            r["split"] = "test" if g < test else ("validation" if g < test + val else "train")
        elif r["split"] == "train" and "validation" not in have:
            r["split"] = "validation" if g < val else "train"
    return records


def organise(records: list[dict], out_root: Path, log: Log | None = None) -> dict:
    """Move files into out_root/<split>/<CLASS>/ (same filesystem -> no second copy). Names get a numeric suffix on clash."""
    out_root = Path(out_root)
    for s in SPLITS:
        for c in ("REAL", "FAKE"):
            (out_root / s / c).mkdir(parents=True, exist_ok=True)
    seen: dict[tuple, int] = {}
    for i, r in enumerate(records):
        d = out_root / r["split"] / r["cls"]
        name = r["path"].name; key = (r["split"], r["cls"], name.lower())
        if key in seen:
            seen[key] += 1; name = f"{r['path'].stem}__{seen[key]}{r['path'].suffix.lower()}"
        else:
            seen[key] = 0
        shutil.move(str(r["path"]), str(d / name))
        if (i + 1) % 20000 == 0:
            _say(log, f"  organised {i+1}/{len(records)}")
    return count_extracted(out_root)


def count_extracted(root: Path) -> dict:
    root = Path(root)
    return {s: {c: sum(1 for p in (root / s / c).glob("*") if p.suffix.lower() in IMG_EXTS) if (root / s / c).exists() else 0
                for c in ("REAL", "FAKE")} for s in SPLITS}


def extracted_ready(root: Path | None = None) -> bool:
    cnt = count_extracted(root or config.EXTRACTED_DIR)
    return all(cnt[s][c] > 0 for s in SPLITS for c in ("REAL", "FAKE"))


def require_balanced_layout(counts: dict) -> None:
    empty = [f"{s}/{c}" for s in SPLITS for c in ("REAL", "FAKE") if counts[s][c] == 0]
    if empty:
        raise AcquireError("These folders ended up empty: " + ", ".join(empty) + ". The archive does not look like a REAL/FAKE image dataset.")


# ----------------------------------------------------------------------------- sources
def kaggle_credentials() -> tuple[dict, str]:
    """Return (headers, description). Looks at KAGGLE_USERNAME/KAGGLE_KEY, ~/.kaggle/kaggle.json (or KAGGLE_CONFIG_DIR) and KAGGLE_API_TOKEN."""
    import base64
    u, k = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if not (u and k):
        f = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
        if f.exists():
            try:
                j = json.loads(f.read_text()); u, k = j.get("username"), j.get("key")
            except (OSError, ValueError):
                pass
    if u and k:
        return {"Authorization": "Basic " + base64.b64encode(f"{u}:{k}".encode()).decode()}, "kaggle.json / environment credentials"
    if os.environ.get("KAGGLE_API_TOKEN"):
        return {"Authorization": "Bearer " + os.environ["KAGGLE_API_TOKEN"]}, "KAGGLE_API_TOKEN"
    raise AuthRequired("Kaggle needs a free account and an API token: kaggle.com -> Settings -> API -> Create New Token, then save kaggle.json to "
                       "%USERPROFILE%\\.kaggle\\kaggle.json (or set KAGGLE_USERNAME and KAGGLE_KEY).")


def fetch_kaggle(dest: Path, log: Log | None = None, slug: str = KAGGLE_SLUG, base: str = "https://www.kaggle.com") -> dict:
    headers, how = kaggle_credentials()
    _say(log, f"Kaggle: downloading {slug} using {how}")
    url = f"{base}/api/v1/datasets/download/{slug}"
    download_file(url, dest, headers, log=log)
    return {"source": "kaggle", "dataset": slug, "url": url, "page": f"https://www.kaggle.com/datasets/{slug}"}


def fetch_url(url: str, dest: Path, log: Log | None = None, sha256: str | None = None) -> dict:
    _say(log, f"Direct URL: downloading {url}")
    download_file(url, dest, log=log, expected_sha256=sha256)
    return {"source": "url", "url": url}


def _hf_json(url: str):
    with _open(url, {"Accept": "application/json"}) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_label_names(readme: str) -> dict[int, str]:
    """Read the class_label names from a Hugging Face dataset card ('0': FAKE ...). Empty dict when absent."""
    m = re.search(r"class_label:\s*\n\s*names:\s*\n((?:\s+['\"]?\d+['\"]?:\s*\S+\s*\n)+)", readme)
    if not m:
        return {}
    return {int(a): b.strip("'\"").upper() for a, b in re.findall(r"['\"]?(\d+)['\"]?:\s*(\S+)", m.group(1))}


def parquet_to_images(parquet: Path, out_root: Path, label_names: dict[int, str], split: str | None, log: Log | None = None) -> int:
    """Write every row of an image parquet file to out_root[/split]/<CLASS>/. Refuses to guess labels."""
    import pandas as pd
    df = pd.read_parquet(parquet)
    icol = next((c for c in df.columns if len(df) and isinstance(df[c].iloc[0], dict) and "bytes" in df[c].iloc[0]), None)
    lcol = next((c for c in df.columns if c.lower() in ("label", "labels", "class", "target")), None)
    if icol is None or lcol is None:
        raise AcquireError(f"Unrecognised parquet schema {list(df.columns)}: expected an image column ({{'bytes': ...}}) and a label column.")
    n = 0
    for i, row in enumerate(df.itertuples(index=False)):
        raw = getattr(row, icol) if hasattr(row, icol) else row[list(df.columns).index(icol)]
        lab = getattr(row, lcol) if hasattr(row, lcol) else row[list(df.columns).index(lcol)]
        cname = label_names.get(int(lab)) if isinstance(lab, (int, float)) or str(lab).isdigit() else str(lab).upper()
        if cname not in ("REAL", "FAKE"):
            raise AcquireError(f"Label value {lab!r} cannot be mapped to REAL/FAKE (names found: {label_names}).")
        b = raw["bytes"]; ext = ".png" if b[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg"
        d = Path(out_root) / (split or "") / cname; d.mkdir(parents=True, exist_ok=True)
        (d / f"{parquet.stem}_{i:06d}{ext}").write_bytes(b); n += 1
    return n


def fetch_huggingface(dest: Path, work: Path, log: Log | None = None, search: str = "cifake", max_candidates: int = 8,
                      api: str = "https://huggingface.co") -> dict:
    """Find a public CIFAKE-style image-parquet dataset through the Hub API, convert it to folders and zip it as `dest`."""
    _say(log, "Hugging Face: searching public datasets for CIFAKE mirrors")
    try:
        cands = _hf_json(f"{api}/api/datasets?search={urllib.parse.quote(search)}&sort=downloads&direction=-1&limit=20")
    except Exception as e:
        raise AcquireError(f"Hugging Face API unreachable: {type(e).__name__}: {str(e)[:120]}")
    errors = []
    for c in cands[:max_candidates]:
        rid = c.get("id")
        if not rid or c.get("gated") or c.get("private"):
            continue
        try:
            files = _hf_json(f"{api}/api/datasets/{rid}/tree/main?recursive=true")
            pq = [f["path"] for f in files if f.get("type") == "file" and f["path"].endswith(".parquet")]
            if not pq:
                continue
            with _open(f"{api}/datasets/{rid}/resolve/main/README.md") as r:
                names = parse_label_names(r.read().decode("utf-8", "replace"))
            if set(names.values()) != {"REAL", "FAKE"}:
                errors.append(f"{rid}: class names {names or 'not found'} are not REAL/FAKE"); continue
            shutil.rmtree(work, ignore_errors=True); out = work / "tree"; n = 0
            for rel in pq:
                local = work / "parquet" / Path(rel).name
                download_file(f"{api}/datasets/{rid}/resolve/main/{urllib.parse.quote(rel)}", local, log=log)
                sp = next((SPLIT_ALIASES[w] for w in re.split(r"[^a-z]+", Path(rel).name.lower()) if w in SPLIT_ALIASES), None)
                n += parquet_to_images(local, out, names, sp, log)
            _say(log, f"  converted {n} images from {rid}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as z:
                for p in out.rglob("*"):
                    if p.is_file():
                        z.write(p, p.relative_to(out).as_posix())
            shutil.rmtree(work, ignore_errors=True)
            return {"source": "huggingface", "dataset": rid, "page": f"https://huggingface.co/datasets/{rid}"}
        except AuthRequired as e:
            errors.append(f"{rid}: {e}")
        except Exception as e:
            errors.append(f"{rid}: {type(e).__name__}: {str(e)[:100]}")
    raise AcquireError("No usable public Hugging Face mirror found. " + ("; ".join(errors[:4]) if errors else "Search returned no parquet image datasets."))


# ----------------------------------------------------------------------------- orchestration
def _manifest_path() -> Path:
    return config.DATASETS_DIR / "download_manifest.json"


def read_manifest() -> dict | None:
    f = _manifest_path()
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except ValueError:
        return None


def acquire(source: str = "auto", url: str | None = None, sha256: str | None = None, max_per_class: int | None = None,
            force: bool = False, seed: int = config.SEED, log: Log | None = None, local_zip: Path | None = None) -> dict:
    """Run the whole workflow and return a report. Idempotent: an existing valid archive / organised folder is reused unless `force`."""
    if config.SMOKE_MARKER.exists():
        raise AcquireError("This workspace holds synthetic smoke-test data. Use the real project folder (unset DEEPLENS_HOME).")
    cfgd = config.DATASETS_DIR; cfgd.mkdir(parents=True, exist_ok=True)
    zip_path = config.DATASET_ZIP; report: dict = {"steps": [], "failures": []}
    if force:
        shutil.rmtree(config.EXTRACTED_DIR, ignore_errors=True)
    if extracted_ready() and not force:
        _say(log, "Dataset already organised under data/datasets/extracted - nothing to download.")
        report.update(reused=True, counts=count_extracted(config.EXTRACTED_DIR), manifest=read_manifest()); return report

    # 1. archive
    info = None
    if local_zip:                                                      # a ZIP the user downloaded manually (e.g. browser)
        src = Path(local_zip); verify_zip(src)                             # keep a verified copy inside the project
        if src.resolve() != zip_path.resolve():
            _say(log, f"Copying {src.name} to {zip_path}"); shutil.copyfile(src, zip_path)
        info = {"source": "local-file", "file": src.name}
    elif zip_path.exists() and not force:
        try:
            verify_zip(zip_path); info = (read_manifest() or {}).get("origin") or {"source": "existing archive"}
            _say(log, "Reusing the existing verified archive data/datasets/real_fake_dataset.zip")
        except AcquireError as e:
            _say(log, f"Existing archive is unusable ({e}); downloading again")
            zip_path.unlink(missing_ok=True)
    if info is None:
        env_url = url or os.environ.get("DEEPLENS_DATASET_URL")
        order = {"auto": ["url" if env_url else None, "kaggle", "huggingface"], "url": ["url"], "kaggle": ["kaggle"], "huggingface": ["huggingface"]}[source]
        for s in [x for x in order if x]:
            try:
                if s == "url":
                    if not env_url:
                        raise AcquireError("No URL given (use --url or DEEPLENS_DATASET_URL).")
                    info = fetch_url(env_url, zip_path, log, sha256)
                elif s == "kaggle":
                    info = fetch_kaggle(zip_path, log)
                else:
                    info = fetch_huggingface(zip_path, cfgd / "_hf_work", log)
                verify_zip(zip_path); break
            except AcquireError as e:
                report["failures"].append({"source": s, "kind": "auth_required" if isinstance(e, AuthRequired) else "error", "message": str(e)})
                _say(log, f"  [{s}] FAILED: {e}")
                if zip_path.exists() and not zip_path.with_suffix(".zip.part").exists():
                    try: verify_zip(zip_path)
                    except AcquireError: zip_path.unlink(missing_ok=True)
                info = None
        if info is None:
            raise AcquireError("No dataset source succeeded.\n" + "\n".join(f"  - {f['source']}: {f['message']}" for f in report["failures"]) +
                               "\nManual route: download the ZIP in a browser, then run  python scripts/download_dataset.py --zip <path-to-zip>")
    ver = verify_zip(zip_path); report["steps"].append({"verified_zip": ver})
    _say(log, f"Archive OK: {ver['images']} images, {ver['bytes']/1e6:.1f} MB")

    # 2. extract + organise
    tmp = cfgd / "_extract_tmp"; shutil.rmtree(tmp, ignore_errors=True)
    try:
        n = safe_extract(zip_path, tmp, log); _say(log, f"Extracted {n} images; detecting REAL/FAKE folders and splits")
        recs = scan_layout(tmp)
        if not recs:
            raise AcquireError("No REAL / FAKE image folders were found inside the archive (expected folders named REAL and FAKE).")
        recs = assign_splits(recs, seed, max_per_class=max_per_class)
        shutil.rmtree(config.EXTRACTED_DIR, ignore_errors=True)
        counts = organise(recs, config.EXTRACTED_DIR, log); require_balanced_layout(counts)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    mf = {"origin": info, "zip_bytes": ver["bytes"], "zip_images": ver["images"], "zip_sha256": sha256_of(zip_path), "seed": seed,
          "max_per_class": max_per_class, "counts": counts, "completed": datetime.now().isoformat(timespec="seconds")}
    _manifest_path().write_text(json.dumps(mf, indent=2))
    report.update(reused=False, counts=counts, manifest=mf)
    return report
