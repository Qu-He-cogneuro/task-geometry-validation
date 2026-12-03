"""Parse a subject's SPM.mat (after firstlevel_subject.m + build_contrasts.m)
into a machine-readable manifest: one row per condition-per-run beta image
(and, where present, its matching T-contrast image).

SPM25 with ~1300 regressors / ~1200 contrasts saves SPM.mat in MATLAB v7.3
(HDF5) format, not the older v5/v7 format scipy.io.loadmat handles -- this
parses the HDF5 layout directly via h5py (struct fields -> HDF5 groups,
cell arrays of strings -> object-reference arrays needing per-element
dereference).

Regressor names in SPM.xX.name look like 'Sn(3) TaskName*bf(1)' for task
conditions, 'Sn(3) R1'..'R6' for motion, 'Sn(3) constant' for the session
intercept. We only emit rows for genuine task conditions (same parsing
logic as scripts/spm/build_contrasts.m), and separately flag FeedbackPos
rows (present as a beta, but excluded from the task-activation matrix).

Session (Sn) index -> (split, run) is recovered from the same alphabetical
ordering of raw files used throughout the pipeline (test runs 01-06 then
training runs 01-12), which must match how sessions were entered in
firstlevel_subject.m.
"""

import argparse
import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT = Path(__file__).resolve().parents[2]


def h5_str(f, ref) -> str:
    obj = f[ref]
    arr = obj[:, 0] if obj.ndim == 2 else obj[:]
    return "".join(chr(c) for c in arr)


def session_to_run_label(root: Path, subject: str, sess_idx: int) -> tuple[str, str]:
    """sess_idx is 1-based, matching SPM's Sn(k). Returns (split, run_str)."""
    raw_func = root / "data" / "raw" / "ds002306" / subject / "func"
    files = sorted(raw_func.glob(f"{subject}_task-*_bold.nii.gz"))
    assert len(files) >= sess_idx, f"session index {sess_idx} out of range ({len(files)} runs)"
    fname = files[sess_idx - 1].name
    m = re.match(rf"{subject}_task-(\w+?)_run-(\d+)_bold\.nii\.gz", fname)
    return m.group(1), m.group(2)


def parse_v73(spm_mat_path: Path):
    """Returns (names: list[str], beta_fnames: list[str],
    con_lookup: dict[col_idx -> (con_fname, spmT_fname, con_name)])."""
    f = h5py.File(str(spm_mat_path), "r")
    spm = f["SPM"]

    name_ds = spm["xX"]["name"]
    names = [h5_str(f, name_ds[i, 0]) for i in range(name_ds.shape[0])]

    fname_ds = spm["Vbeta"]["fname"]
    beta_fnames = [h5_str(f, fname_ds[i, 0]) for i in range(fname_ds.shape[0])]

    con_lookup = {}
    if "xCon" in spm:
        xcon = spm["xCon"]
        n_con = xcon["name"].shape[0]
        for i in range(n_con):
            con_name = h5_str(f, xcon["name"][i, 0])
            c_ref = xcon["c"][i, 0]
            c_arr = np.array(f[c_ref]).ravel()
            nz = np.nonzero(c_arr)[0]
            if len(nz) != 1:
                continue
            col = int(nz[0])
            vcon_grp = f[xcon["Vcon"][i, 0]]
            vspm_grp = f[xcon["Vspm"][i, 0]]
            con_fname = "".join(chr(c) for c in vcon_grp["fname"][:, 0])
            spmT_fname = "".join(chr(c) for c in vspm_grp["fname"][:, 0])
            con_lookup[col] = (con_fname, spmT_fname, con_name)
    f.close()
    return names, beta_fnames, con_lookup


def parse_pre73(spm_mat_path: Path):
    d = sio.loadmat(str(spm_mat_path), struct_as_record=False, squeeze_me=True)
    SPM = d["SPM"]
    names = list(SPM.xX.name)
    beta_fnames = [v.fname for v in SPM.Vbeta]

    con_lookup = {}
    xCon = getattr(SPM, "xCon", None)
    if xCon is not None:
        xCon_arr = xCon if hasattr(xCon, "__len__") else [xCon]
        for con in xCon_arr:
            w = np.asarray(con.c if hasattr(con, "c") else con.weights).ravel()
            nz = np.nonzero(w)[0]
            if len(nz) != 1:
                continue
            col = int(nz[0])
            con_lookup[col] = (con.Vcon.fname, con.Vspm.fname, con.name)
    return names, beta_fnames, con_lookup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", help="e.g. sub-01")
    ap.add_argument("--root", default=str(ROOT))
    args = ap.parse_args()
    root = Path(args.root)
    subject = args.subject

    spm_mat_path = (
        root / "data" / "derivatives" / "spm25" / subject / "firstlevel" / "native" / "SPM.mat"
    )
    assert spm_mat_path.exists(), f"SPM.mat not found: {spm_mat_path}"

    try:
        names, beta_fnames, con_lookup = parse_pre73(spm_mat_path)
        fmt = "pre-7.3 (scipy)"
    except NotImplementedError:
        names, beta_fnames, con_lookup = parse_v73(spm_mat_path)
        fmt = "v7.3 (h5py)"
    print(
        f"Parsed {spm_mat_path.name} as {fmt}: {len(names)} regressors, "
        f"{len(beta_fnames)} betas, {len(con_lookup)} single-regressor contrasts"
    )

    rows = []
    for col_idx, name in enumerate(names):
        tok = re.match(r"^Sn\((\d+)\) (.+)\*bf\(1\)$", name)
        if not tok:
            continue
        sess_idx = int(tok.group(1))
        cond_name = tok.group(2)
        split, run = session_to_run_label(root, subject, sess_idx)

        con_fname, spmT_fname, con_name = con_lookup.get(col_idx, ("", "", ""))
        rows.append(
            {
                "subject": subject,
                "run": run,
                "split": split,
                "session_index": sess_idx,
                "condition": cond_name,
                "is_task": cond_name != "FeedbackPos",
                "task_family": "",
                "beta_file": beta_fnames[col_idx],
                "contrast_file": con_fname,
                "spmT_file": spmT_fname,
                "beta_column_index": col_idx + 1,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(["condition", "split", "run"]).reset_index(drop=True)
    df["repetition"] = df.groupby("condition").cumcount() + 1

    n_events_col = []
    for _, row in df.iterrows():
        cond_mat = (
            root
            / "data"
            / "interim"
            / "spm_conditions"
            / subject
            / f"{subject}_task-{row['split']}_run-{row['run']}_conditions.mat"
        )
        cd = sio.loadmat(cond_mat)
        names_arr = cd["names"][0]
        idx = [i for i, n in enumerate(names_arr) if n[0] == row["condition"]]
        if idx:
            onsets = cd["onsets"][0, idx[0]]
            n_events_col.append(onsets.size)
        else:
            n_events_col.append(np.nan)
    df["n_events"] = n_events_col

    df["native_or_mni"] = "native"
    df["smoothing_mm"] = 0

    out_name = "SUB01_BETA_MANIFEST.tsv" if subject == "sub-01" else f"{subject}_BETA_MANIFEST.tsv"
    out_path = root / "results" / out_name
    df.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print(
        f"  task rows: {df['is_task'].sum()}, nuisance (FeedbackPos) rows: {(~df['is_task']).sum()}"
    )
    print(f"  unique conditions: {df['condition'].nunique()}")
    print(f"  rows missing contrast_file: {(df['contrast_file'] == '').sum()}")


if __name__ == "__main__":
    main()
