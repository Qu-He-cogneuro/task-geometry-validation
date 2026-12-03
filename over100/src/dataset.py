"""Acquisition and inventory utilities for OpenNeuro ds002306 (Over-100-Task fMRI dataset).

Data are pulled from the official public S3 mirror maintained by OpenNeuro
(s3://openneuro.org/ds002306/), which mirrors the dataset's current snapshot.
No credentials are required; the bucket is public-read.
"""

from __future__ import annotations

import csv
import hashlib
import subprocess
import time
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

S3_BASE = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds002306"
GRAPHQL_URL = "https://openneuro.org/crn/graphql"


@dataclass
class S3Object:
    key: str  # e.g. "ds002306/sub-01/func/sub-01_task-test_run-01_bold.nii.gz"
    last_modified: str
    etag: str  # S3 ETag; equals MD5 hex digest for non-multipart uploads
    size: int


def list_s3_objects(prefix: str = f"{DATASET}/") -> list[S3Object]:
    """List all objects under a prefix in the public OpenNeuro S3 bucket.

    Handles pagination (S3 caps a single listing at 1000 keys); ds002306 has
    343 objects total, so this is normally a single request.
    """
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    objects: list[S3Object] = []
    continuation_token = None
    while True:
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=1000"
        if continuation_token:
            url += f"&continuation-token={continuation_token}"
        with urllib.request.urlopen(url) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for c in root.findall("s3:Contents", ns):
            key = c.find("s3:Key", ns).text
            last_modified = c.find("s3:LastModified", ns).text
            etag = c.find("s3:ETag", ns).text.strip('"')
            size = int(c.find("s3:Size", ns).text)
            objects.append(S3Object(key, last_modified, etag, size))
        truncated = root.find("s3:IsTruncated", ns).text == "true"
        if not truncated:
            break
        token_el = root.find("s3:NextContinuationToken", ns)
        if token_el is None:
            break
        continuation_token = token_el.text
    return objects


def md5_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_object(
    obj: S3Object,
    dest_root: Path,
    log_path: Path,
    max_retries: int = 5,
    verify_checksum: bool = True,
) -> str:
    """Download one S3 object to dest_root, resumable via curl -C -.

    Returns status: "ok", "ok_verified", "size_mismatch", "checksum_mismatch", "failed".
    """
    # strip leading "ds002306/" -> keep relative path under dest_root
    rel = obj.key.split("/", 1)[1] if "/" in obj.key else obj.key
    dest = dest_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)

    def log(msg: str):
        ts = time.strftime("%Y-%m-%dT%H:%M:%S")
        with open(log_path, "a") as f:
            f.write(f"[{ts}] {msg}\n")

    url = f"{S3_BASE}/{obj.key}"
    for attempt in range(1, max_retries + 1):
        if dest.exists() and dest.stat().st_size == obj.size:
            break  # already complete
        log(f"GET {url} -> {dest} (attempt {attempt})")
        result = subprocess.run(
            ["curl", "-sS", "-f", "-C", "-", "-o", str(dest), url],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            log(f"curl failed (rc={result.returncode}): {result.stderr.strip()[:300]}")
            time.sleep(min(2**attempt, 30))
            continue
        if dest.exists() and dest.stat().st_size == obj.size:
            break
        log(
            f"size mismatch after download: got {dest.stat().st_size if dest.exists() else 0}, expected {obj.size}"
        )
    else:
        log(f"FAILED after {max_retries} attempts: {obj.key}")
        return "failed"

    if not verify_checksum:
        log(f"OK (size-verified, checksum skipped): {obj.key}")
        return "ok"

    # Non-multipart S3 uploads have ETag == md5 hex digest (no '-' suffix).
    if "-" in obj.etag:
        log(f"OK (size-verified; ETag is multipart, skipping checksum): {obj.key}")
        return "ok"
    local_md5 = md5_of_file(dest)
    if local_md5 == obj.etag:
        log(f"OK (checksum-verified): {obj.key}")
        return "ok_verified"
    log(f"CHECKSUM MISMATCH: {obj.key} local={local_md5} expected={obj.etag}")
    return "checksum_mismatch"


def write_manifest(rows: list[dict], out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size", "status", "etag_or_md5"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
