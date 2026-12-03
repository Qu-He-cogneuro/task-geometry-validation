"""Generate sub-01 (or any processed subject) QC figures from SPM25
derivatives. Python/nilearn/matplotlib per project convention (SPM does the
image preprocessing; Python does downstream visualization/QC).

Usage: python scripts/qc_subject.py sub-01
Outputs: figures/qc/<subject>/*.png
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nilearn import plotting

ROOT = Path(__file__).resolve().parents[1]


def resolve_path(base_dir: Path, filename: str) -> Path:
    """Resolve a filename that may or may not be gzip-compressed on disk
    (derivatives are compressed post-hoc; manifests store plain names)."""
    p = base_dir / filename
    if p.exists():
        return p
    gz = p.with_suffix(p.suffix + ".gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(f"neither {p} nor {gz} exists")


def motion_traces(work_func_dir: Path, subject: str, out_dir: Path):
    rp_files = sorted(work_func_dir.glob(f"rp_{subject}_task-*_bold.txt"))
    assert rp_files, f"no rp_*.txt found in {work_func_dir}"

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)
    summary_rows = []
    offset = 0
    xticks, xlabels = [], []
    for rp in rp_files:
        run_label = rp.stem.replace(f"rp_{subject}_task-", "").replace("_bold", "")
        params = np.loadtxt(rp)  # n_vols x 6: x,y,z (mm), pitch,roll,yaw (rad)
        trans = params[:, :3]
        rot = np.degrees(params[:, 3:])
        n = params.shape[0]
        t = np.arange(n) + offset
        for i, lab in enumerate(["x", "y", "z"]):
            axes[0].plot(t, trans[:, i], lw=0.7, label=lab if offset == 0 else None)
        for i, lab in enumerate(["pitch", "roll", "yaw"]):
            axes[1].plot(t, rot[:, i], lw=0.7, label=lab if offset == 0 else None)
        xticks.append(offset)
        xlabels.append(run_label)
        offset += n

        fd = np.sum(np.abs(np.diff(params, axis=0)) * np.array([1, 1, 1, 50, 50, 50]), axis=1)
        summary_rows.append(
            {
                "run": run_label,
                "max_abs_translation_mm": float(np.max(np.abs(trans))),
                "max_abs_rotation_deg": float(np.max(np.abs(rot))),
                "mean_fd_mm": float(np.mean(fd)) if len(fd) else np.nan,
                "max_fd_mm": float(np.max(fd)) if len(fd) else np.nan,
                "n_volumes": n,
            }
        )

    for ax, ylab in zip(axes, ["translation (mm)", "rotation (deg)"]):
        ax.set_xticks(xticks)
        ax.set_xticklabels(xlabels, rotation=90, fontsize=6)
        ax.set_ylabel(ylab)
        ax.legend(fontsize=7, loc="upper right")
        ax.axhline(0, color="gray", lw=0.5)
    axes[1].set_xlabel("run")
    fig.suptitle(f"{subject} motion parameters (per run, concatenated)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{subject}_motion.png", dpi=150)
    plt.close(fig)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(ROOT / "results" / "qc" / f"{subject}_motion_summary.tsv", sep="\t", index=False)
    flagged = summary[(summary.max_fd_mm > 2.0) | (summary.max_abs_translation_mm > 3.0)]
    return summary, flagged


def coreg_overlay(work_func_dir: Path, work_anat_dir: Path, subject: str, out_dir: Path):
    mean_candidates = list(work_func_dir.glob("mean*.nii"))
    assert len(mean_candidates) == 1
    mean_epi = mean_candidates[0]
    t1 = work_anat_dir / f"{subject}_T1w.nii"

    fig = plt.figure(figsize=(14, 5))
    display = plotting.plot_anat(
        str(t1), display_mode="ortho", figure=fig, title=f"{subject}: mean EPI (edges) on T1"
    )
    display.add_edges(str(mean_epi))
    fig.savefig(out_dir / f"{subject}_epi_t1_coreg.png", dpi=150)
    plt.close(fig)


def normalization_overlay(work_anat_dir: Path, subject: str, out_dir: Path):
    """Apply the forward deformation to the T1 itself via nilearn resample
    is not equivalent to SPM's own Normalise:Write, so instead we just
    display the (already-segmented, still-native) T1 next to the MNI
    template edges using an approximate affine check -- full SPM-space
    normalization QC is done once beta maps are normalized."""
    from nilearn import datasets

    t1 = work_anat_dir / f"{subject}_T1w.nii"
    mni = datasets.load_mni152_template(resolution=2)
    fig = plt.figure(figsize=(14, 5))
    display = plotting.plot_anat(
        mni,
        display_mode="ortho",
        figure=fig,
        title=f"MNI152 template (edges) on {subject} T1 space check "
        "-- placeholder until normalized betas exist",
    )
    fig.savefig(out_dir / f"{subject}_t1_mni_placeholder.png", dpi=150)
    plt.close(fig)


def design_matrix_plot(firstlevel_dir: Path, subject: str, out_dir: Path):
    import scipy.io as sio

    spm_mat = firstlevel_dir / "SPM.mat"
    try:
        d = sio.loadmat(str(spm_mat), struct_as_record=False, squeeze_me=True)
        X = d["SPM"].xX.X
    except NotImplementedError:
        import h5py

        with h5py.File(str(spm_mat), "r") as f:
            X = np.array(f["SPM"]["xX"]["X"]).T  # MATLAB HDF5 stores transposed
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(X, aspect="auto", cmap="gray", interpolation="nearest")
    ax.set_xlabel("regressor")
    ax.set_ylabel("scan (concatenated sessions)")
    ax.set_title(f"{subject} design matrix ({X.shape[0]} scans x {X.shape[1]} regressors)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{subject}_design_matrix.png", dpi=150)
    plt.close(fig)


def example_task_maps(firstlevel_dir: Path, manifest_path: Path, subject: str, out_dir: Path):
    manifest = pd.read_csv(manifest_path, sep="\t")
    task_rows = manifest[manifest.is_task]
    example_conditions = ["PressLeft", "RecallFace", "RateBeautyPic", "RestOpen", "CalcHard"]
    picked = []
    for c in example_conditions:
        sub = task_rows[task_rows.condition == c]
        if len(sub):
            picked.append(sub.iloc[0])
    if not picked:
        picked = [task_rows.iloc[i] for i in np.linspace(0, len(task_rows) - 1, 5).astype(int)]

    fig, axes = plt.subplots(len(picked), 1, figsize=(10, 3 * len(picked)))
    if len(picked) == 1:
        axes = [axes]
    for ax, row in zip(axes, picked):
        beta_path = resolve_path(firstlevel_dir, row.beta_file)
        plotting.plot_stat_map(
            str(beta_path),
            axes=ax,
            display_mode="z",
            cut_coords=5,
            title=f"{row.condition} (run {row.run}, {row.split})",
            colorbar=True,
        )
    fig.tight_layout()
    fig.savefig(out_dir / f"{subject}_example_task_maps.png", dpi=150)
    plt.close(fig)


def beta_distribution_summary(
    firstlevel_dir: Path, manifest_path: Path, subject: str, out_dir: Path
):
    manifest = pd.read_csv(manifest_path, sep="\t")
    sample = manifest.sample(min(40, len(manifest)), random_state=0)
    stats = []
    for _, row in sample.iterrows():
        img = nib.load(str(resolve_path(firstlevel_dir, row.beta_file)))
        data = img.get_fdata()
        finite = data[np.isfinite(data)]
        stats.append(
            {
                "condition": row.condition,
                "run": row.run,
                "mean": np.mean(finite),
                "std": np.std(finite),
                "pct_nan_or_inf": 100 * (1 - finite.size / data.size),
            }
        )
    df = pd.DataFrame(stats)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df["std"], bins=20)
    ax.set_xlabel("within-image beta SD")
    ax.set_ylabel("count (sampled beta images)")
    ax.set_title(f"{subject}: beta-image SD distribution (n={len(df)} sampled)")
    fig.tight_layout()
    fig.savefig(out_dir / f"{subject}_beta_distribution.png", dpi=150)
    plt.close(fig)
    df.to_csv(ROOT / "results" / "qc" / f"{subject}_beta_stats_sample.tsv", sep="\t", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("subject")
    args = ap.parse_args()
    subject = args.subject

    out_dir = ROOT / "figures" / "qc" / subject
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "qc").mkdir(parents=True, exist_ok=True)

    work_func_dir = ROOT / "data" / "interim" / "spm_work" / subject / "func"
    work_anat_dir = ROOT / "data" / "interim" / "spm_work" / subject / "anat"
    firstlevel_dir = ROOT / "data" / "derivatives" / "spm25" / subject / "firstlevel" / "native"
    manifest_path = (
        ROOT
        / "results"
        / ("SUB01_BETA_MANIFEST.tsv" if subject == "sub-01" else f"{subject}_BETA_MANIFEST.tsv")
    )

    print("motion traces...")
    summary, flagged = motion_traces(work_func_dir, subject, out_dir)
    print(summary.to_string())
    if len(flagged):
        print(f"FLAGGED runs (max FD>2mm or max translation>3mm): {flagged['run'].tolist()}")

    print("coreg overlay...")
    coreg_overlay(work_func_dir, work_anat_dir, subject, out_dir)

    if manifest_path.exists():
        print("design matrix...")
        design_matrix_plot(firstlevel_dir, subject, out_dir)
        print("example task maps...")
        example_task_maps(firstlevel_dir, manifest_path, subject, out_dir)
        print("beta distribution...")
        beta_distribution_summary(firstlevel_dir, manifest_path, subject, out_dir)
    else:
        print(f"manifest not found at {manifest_path}, skipping first-level QC figures")

    print(f"QC figures written to {out_dir}")


if __name__ == "__main__":
    main()
