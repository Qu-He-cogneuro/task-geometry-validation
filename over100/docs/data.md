# Data: ds002306 (Over-100-Task fMRI dataset)

## Source

- OpenNeuro accession: **ds002306**
- Dataset name (per `dataset_description.json`): "Over 100 Task fMRI Dataset"
- Authors: Tomoya Nakai, Shinji Nishimoto
- License: CC0
- DatasetDOI (per dataset_description.json): `10.18112/openneuro.ds002306.v1.0.3`
- References:
  - Nakai & Nishimoto, bioRxiv 2019, doi:10.1101/614081
  - Nakai & Nishimoto, Nature Communications 2020, doi:10.1038/s41467-020-14913-w

## Snapshot / version used

OpenNeuro's GraphQL `latestSnapshot` resolver reports tag `1.1.0`
(created 2020-01-27T01:32:20Z), but the dataset's own `CHANGES` file shows
`1.1.0` and `1.0.1` were both created the same day with the identical
changelog entry ("Addition of README file"), an apparent duplicate/mistagged
snapshot. Snapshot **`1.0.3`** (created 2020-09-10T08:23:01Z, "Update of
sub-05's anatomical image") is the chronologically newest real revision and
is what the public S3 mirror (`s3://openneuro.org/ds002306/`, used for
download, see below) actually serves. **We treat 1.0.3 as the authoritative
current snapshot** and note the 1.1.0 tag anomaly here for transparency.

- Snapshot 1.0.3 size (via GraphQL): 22,520,221,367 bytes (22.52 GB decimal, 20.97 GiB)
- Total files: 339 (BIDS tree) + 4 top-level/.datalad files = 343 S3 objects
- Modalities: MRI only
- BIDS `task-` labels: `test`, `training` (acquisition splits, not the 103
  cognitive tasks; see `docs/analysis_units.md`)
- Subjects: sub-01 .. sub-06
- BIDSVersion: 1.0.2

## Acquisition method

No credentials were required; this is fully public, anonymous data.

The current official OpenNeuro CLI (`jsr:@openneuro/cli`) is Deno-based; the
legacy Node-based CLI is deprecated as of OpenNeuro 4.30.0. Rather than
install a new language runtime (Deno) for a one-time download, we used
OpenNeuro's own officially-documented, credential-free access paths:

1. **GraphQL metadata API** (`https://openneuro.org/crn/graphql`), used to
   confirm snapshot tags, dates, sizes, and top-level summary (tasks,
   subjects, file counts) before downloading anything.
2. **Public S3 mirror** (`https://s3.amazonaws.com/openneuro.org/ds002306/`,
   bucket `openneuro.org`, public-read, no AWS credentials needed), used for
   bulk file listing (S3 `ListObjectsV2`) and file retrieval over plain HTTPS
   `curl`. This is the same storage backend OpenNeuro's own download buttons
   and CLI ultimately pull from.

### Exact commands (representative)

```bash
# Dataset/snapshot metadata
curl -s -X POST https://openneuro.org/crn/graphql \
  -H "Content-Type: application/json" \
  -d '{"query":"query { snapshot(datasetId: \"ds002306\", tag: \"1.0.3\") { id tag created size description { Name License } summary { modalities tasks subjects size totalFiles } } }"}'

# Full object listing (343 objects, single page, not truncated)
curl -s "https://s3.amazonaws.com/openneuro.org/?list-type=2&prefix=ds002306/&max-keys=1000"

# Per-file retrieval, resumable, checksum-verified against S3 ETag (MD5 for
# non-multipart uploads): implemented in src/dataset.py::download_object(),
# driven by scripts/01_download_dataset.py
```

Manifest with per-file status and checksum:
`results/DOWNLOAD_MANIFEST.tsv`.

## Downloaded subset

Full raw BIDS dataset (all 6 subjects, anat + func, all runs). Rationale:
the total size (~22.5 GB) is small enough to download in full, and the
dataset contains **no existing derivatives, beta maps, or fieldmaps** to
selectively retrieve instead. No exclusions.

## Related but NOT downloaded into this project

The dataset's README points to a companion OSF repository
(https://osf.io/ea2jc/) hosting the original authors' MATLAB analysis code
and derived data (`SampleData/`, `SampleResult/`). We inspected its file
listing and a handful of small files (via the public OSF API, no
credentials) to evaluate it as a potential source of validated derivatives.
The reasons for not using it as the primary data are in
`docs/analysis_units.md`. Only tiny (<10 MB total) inspection files were
pulled, into `data/derivatives/osf_original/`, kept for reference only.

## Acquisition date

2026-09-08.
