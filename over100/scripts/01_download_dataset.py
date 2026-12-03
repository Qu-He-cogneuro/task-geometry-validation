"""Download the full ds002306 raw dataset from the official OpenNeuro S3 mirror.

Resumable: re-running this script skips any file already downloaded at the
correct size. Verifies MD5 checksum against the S3 ETag for every
non-multipart object. Writes results/DOWNLOAD_MANIFEST.tsv and logs to
logs/download.log.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import list_s3_objects, download_object, write_manifest  # noqa: E402

DEST = ROOT / "data" / "raw" / "ds002306"
LOG = ROOT / "logs" / "download.log"
MANIFEST = ROOT / "results" / "DOWNLOAD_MANIFEST.tsv"


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    objects = list_s3_objects()
    print(f"Found {len(objects)} objects, total {sum(o.size for o in objects) / 1e9:.2f} GB")

    rows = []
    n_ok, n_fail = 0, 0
    for i, obj in enumerate(objects, 1):
        status = download_object(obj, DEST, LOG)
        rows.append(
            {
                "path": obj.key,
                "size": obj.size,
                "status": status,
                "etag_or_md5": obj.etag,
            }
        )
        if status.startswith("ok"):
            n_ok += 1
        else:
            n_fail += 1
        if i % 20 == 0 or i == len(objects):
            print(f"[{i}/{len(objects)}] ok={n_ok} fail={n_fail}")
        # write manifest incrementally so it's usable even if interrupted
        write_manifest(rows, MANIFEST)

    print(f"Done. ok={n_ok} fail={n_fail}. Manifest: {MANIFEST}")
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
