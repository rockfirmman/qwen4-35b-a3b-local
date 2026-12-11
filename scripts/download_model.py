#!/usr/bin/env python3
"""Download model files from ModelScope with resume support (stdlib only).

Works behind the GFW where huggingface.co is unreachable. ModelScope serves
HTTP Range requests, so interrupted downloads continue from where they stopped.

Example:
    python scripts/download_model.py \
        --repo unsloth/Qwen4-35B-A3B-GGUF \
        --include "UD-IQ4_XS/*" "mmproj-F16.gguf" \
        --dest models/Qwen4-35B-A3B-GGUF
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import os
import pathlib
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://modelscope.cn/api/v1/models/{repo}/repo/files?Revision=master&Root={root}"
RESOLVE = "https://modelscope.cn/models/{repo}/resolve/master/{path}"
UA = "qwen4-local-setup/1.0"
CHUNK = 4 * 1024 * 1024


def api_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def list_tree(repo: str, root: str = "") -> list[dict]:
    data = api_json(API.format(repo=repo, root=urllib.parse.quote(root)))
    if data.get("Code") != 200:
        raise RuntimeError(f"ModelScope API error: {data}")
    out = []
    for f in data["Data"]["Files"]:
        if f["Type"] == "tree":
            out.extend(list_tree(repo, f["Path"]))
        else:
            out.append({"path": f["Path"], "size": int(f["Size"]), "sha256": f.get("Sha256", "")})
    return out


def selected(files: list[dict], patterns: list[str]) -> list[dict]:
    if not patterns:
        return files
    hits = []
    for f in files:
        for p in patterns:
            if fnmatch.fnmatch(f["path"], p) or fnmatch.fnmatch(f["path"], p.rstrip("/") + "/*"):
                hits.append(f)
                break
    return hits


def fmt(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}GB"


def download(repo: str, item: dict, dest: pathlib.Path, retries: int = 8) -> pathlib.Path:
    path, size = item["path"], item["size"]
    target = dest / path
    target.parent.mkdir(parents=True, exist_ok=True)
    url = RESOLVE.format(repo=repo, path=urllib.parse.quote(path))

    for attempt in range(1, retries + 1):
        have = target.stat().st_size if target.exists() else 0
        if have > size:
            target.unlink()
            have = 0
        if have == size:
            print(f"[done] {path} ({fmt(size)})", flush=True)
            return target

        headers = {"User-Agent": UA}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if r.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                start = time.time()
                last = start
                done = have
                with open(target, mode) as out:
                    while True:
                        chunk = r.read(CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        now = time.time()
                        if now - last >= 2:
                            speed = (done - have) / max(now - start, 1e-9)
                            pct = 100.0 * done / size if size else 0
                            print(f"\r[{pct:5.1f}%] {path}  {fmt(done)}/{fmt(size)}  {fmt(speed)}/s   ",
                                  end="", flush=True)
                            last = now
            got = target.stat().st_size
            print()
            if got == size:
                print(f"[ok]   {path} ({fmt(size)})", flush=True)
                return target
            print(f"[warn] {path}: size {got} != {size}, retrying ({attempt}/{retries})", flush=True)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            print(f"\n[warn] {path}: {e}; retry {attempt}/{retries} in {min(2 ** attempt, 20)}s", flush=True)
            time.sleep(min(2 ** attempt, 20))

    raise RuntimeError(f"failed to download {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="ModelScope model id, e.g. unsloth/Qwen4-35B-A3B-GGUF")
    ap.add_argument("--dest", required=True, help="local directory")
    ap.add_argument("--include", nargs="*", default=[], help="glob patterns, e.g. 'UD-IQ4_XS/*'")
    ap.add_argument("--workers", type=int, default=2, help="parallel file downloads")
    args = ap.parse_args()

    dest = pathlib.Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    print(f"listing {args.repo} ...", flush=True)
    files = selected(list_tree(args.repo), args.include)
    if not files:
        print("no files matched", file=sys.stderr)
        return 2
    total = sum(f["size"] for f in files)
    print(f"{len(files)} file(s), {fmt(total)} total")
    for f in files:
        print(f"  {f['path']}  {fmt(f['size'])}")

    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(download, args.repo, f, dest): f for f in files}
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                failed.append((futs[fut]["path"], str(e)))

    if failed:
        for p, e in failed:
            print(f"[fail] {p}: {e}", file=sys.stderr)
        return 1

    manifest = {
        "repo": args.repo,
        "revision": "master",
        "files": [{"path": f["path"], "size": f["size"], "sha256": f.get("sha256", "")} for f in files],
    }
    (dest / "_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("all files downloaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
