#!/usr/bin/env python3
# translate_mdx.py
import argparse
import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

import requests

DEFAULT_BASE_URL = os.getenv("RAG_TRANSLATOR_BASE_URL", "http://localhost:9000")

def stable_doc_id(path: Path) -> str:
    # doc_id stabil dari path + size + mtime agar re-ingest sama untuk file yang sama
    h = hashlib.sha1()
    h.update(str(path.resolve()).encode())
    try:
        st = path.stat()
        h.update(str(st.st_size).encode())
        h.update(str(int(st.st_mtime)).encode())
    except Exception:
        pass
    return h.hexdigest()[:12]

def post_json(url: str, payload: dict, retries: int = 3, timeout: int = 60):
    last = None
    for i in range(retries):
        try:
            r = requests.post(url, json=payload, timeout=timeout)
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
            return r.json()
        except Exception as e:
            last = e
            # backoff sederhana
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"Request failed after {retries} retries: {last}")

def ingest(base_url: str, doc_id: str, text: str):
    url = f"{base_url.rstrip('/')}/ingest"
    return post_json(url, {"doc_id": doc_id, "text": text}, retries=3)

def translate_full(base_url: str, doc_id: str, target_lang: str):
    url = f"{base_url.rstrip('/')}/translate_doc"
    # kirim kode bahasa (mis. 'id'); server kamu sudah menormalisasi ke nama bahasa
    return post_json(url, {"doc_id": doc_id, "target_lang": target_lang}, retries=3, timeout=180)

def main():
    ap = argparse.ArgumentParser(
        description="Upload MDX, translate via service, write output with language postfix."
    )
    ap.add_argument("mdx_files", nargs="+", help="Path ke file .mdx")
    ap.add_argument("--lang", "-l", default="id", help="Kode bahasa target (default: id)")
    ap.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Base URL service (default: {DEFAULT_BASE_URL})",
    )
    ap.add_argument(
        "--doc-id",
        help="Doc ID khusus (opsional). Jika tidak diisi, dibuat dari hash path.",
    )
    ap.add_argument(
        "--out-dir",
        help="Folder output (opsional). Default: satu folder dengan file sumber.",
    )
    ap.add_argument(
        "--suffix",
        default=None,
        help="Custom postfix (default: pakai kode bahasa, mis. '.id'). Contoh: --suffix '.bahasa'.",
    )
    args = ap.parse_args()

    base = args.base_url
    for f in args.mdx_files:
        p = Path(f)
        if not p.exists():
            print(f"[SKIP] File tidak ditemukan: {p}", file=sys.stderr)
            continue
        if p.suffix.lower() != ".mdx":
            print(f"[WARN] Bukan ekstensi .mdx: {p.name} (tetap diproses)")

        text = p.read_text(encoding="utf-8", errors="strict")
        # normalisasi ringan agar konsisten dengan service
        text_norm = text.replace("\r\n", "\n").replace("\r", "\n")

        did = args.doc_id or stable_doc_id(p)
        print(f"[*] Ingest {p.name} (doc_id={did}) ...", flush=True)
        ingest(base, did, text_norm)

        print(f"[*] Translate full doc → target_lang={args.lang} ...", flush=True)
        resp = translate_full(base, did, args.lang)

        out_text = resp.get("output", "")
        if not out_text:
            raise SystemExit(f"[ERR] Service tidak mengembalikan output untuk {p.name}")

        # tentukan path output
        suffix = args.suffix if args.suffix is not None else f".{args.lang}"
        out_dir = Path(args.out_dir) if args.out_dir else p.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        out_path = out_dir / f"{p.stem}{suffix}{p.suffix}"
        out_path.write_text(out_text, encoding="utf-8")
        print(f"[OK] Tersimpan: {out_path}")

if __name__ == "__main__":
    main()
