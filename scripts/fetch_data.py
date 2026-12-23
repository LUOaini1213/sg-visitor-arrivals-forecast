"""Download the raw public tables from data.gov.sg and record provenance.

    python scripts/fetch_data.py            # fetch anything missing
    python scripts/fetch_data.py --force    # re-download everything (a new snapshot)

No API key is used or needed (public endpoints). Writes data/raw/<key>.csv,
data/raw/<key>.meta.json and data/raw/provenance.json (URL, licence, bytes, SHA-256, time).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sva import config  # noqa: E402

UA = {"User-Agent": "curl/8.4.0"}


def _get(url: str, tries: int = 8) -> bytes:
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:  # rate limits answer 429 / empty
            last = e
            time.sleep(4 + 4 * i)
    raise RuntimeError(f"failed: {url}: {last!r}")


def download_one(key: str, ds_id: str) -> tuple[bytes, dict, str]:
    """(csv bytes, metadata, UTC time). Nothing is written here: main() only touches data/raw
    after every download has succeeded, so a failed run leaves the committed snapshot intact."""
    meta = json.loads(_get(config.API_META.format(id=ds_id)))["data"]
    meta.pop("columnMetadata", None)  # keep the committed metadata small
    url = None
    for i in range(10):
        d = json.loads(_get(config.API_POLL.format(id=ds_id))).get("data") or {}
        url = d.get("url")
        if url:
            break
        time.sleep(5 + 3 * i)
    if not url:
        raise RuntimeError(f"no download url for {key}")
    raw = _get(url)
    if raw.lstrip()[:1] in (b"", b"<", b"{") or b"," not in raw.split(b"\n", 1)[0]:
        raise RuntimeError(f"{key}: the download is not a CSV table")
    return raw, meta, dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def record(key: str, ds_id: str, fetched_at: str | None) -> dict:
    csv_p = config.RAW / f"{key}.csv"
    meta_p = config.RAW / f"{key}.meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    raw = csv_p.read_bytes()
    return {
        "key": key, "dataset_id": ds_id, "name": meta.get("name"),
        "agency": meta.get("managedBy") or meta.get("managedByAgencyName"),
        "page_url": config.PAGE_URL.format(id=ds_id),
        "download_api": config.API_POLL.format(id=ds_id),
        "licence": config.LICENCE_NAME, "licence_url": config.LICENCE_URL,
        "last_updated_at": meta.get("lastUpdatedAt"),
        "file": csv_p.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
        "fetched_at_utc": fetched_at,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    config.RAW.mkdir(parents=True, exist_ok=True)
    prov_p = config.RAW / "provenance.json"
    old = {d["key"]: d for d in json.loads(prov_p.read_text())["files"]} if prov_p.exists() else {}
    new = {}
    for key, ds_id in config.DATASETS.items():
        if a.force or not (config.RAW / f"{key}.csv").exists():
            new[key] = download_one(key, ds_id)
            time.sleep(3)
    for key, (raw, meta, _) in new.items():
        (config.RAW / f"{key}.csv").write_bytes(raw)
        (config.RAW / f"{key}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    out = []
    for key, ds_id in config.DATASETS.items():
        rec = record(key, ds_id, new[key][2] if key in new else None)
        if rec["fetched_at_utc"] is None:
            rec["fetched_at_utc"] = old.get(key, {}).get("fetched_at_utc")
        out.append(rec)
        print(f"{key:32s} {rec['bytes']:>8d} {rec['sha256'][:12]} {rec['last_updated_at']}", flush=True)
    prov_p.write_text(json.dumps({"files": out}, indent=2) + "\n")


if __name__ == "__main__":
    main()
