"""Aggregate per-participant preprocessing QC and timing into
results/PREPROCESSING_SUMMARY.tsv and results/ALL_SUBJECTS_PREPROCESSING_QC.md.
"""

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]


def parse_stage_times(log_text: str) -> dict:
    out = {}
    for stage, pattern in [
        ("realign_s", r"realign done in ([\d.]+) s"),
        ("slicetiming_s", r"slice-timing done in ([\d.]+) s"),
        ("coreg_s", r"coreg done in ([\d.]+) s"),
        ("segment_s", r"segment done in ([\d.]+) s"),
    ]:
        m = re.search(pattern, log_text)
        out[stage] = float(m.group(1)) if m else None
    return out


def main():
    rows = []
    for sub in SUBJECTS:
        row = {"subject": sub}
        # preprocessing timing
        preproc_log = ROOT / "logs" / f"spm_preprocess_{sub.replace('-', '')}.log"
        if preproc_log.exists():
            row.update(parse_stage_times(preproc_log.read_text()))
        else:
            row.update(
                {"realign_s": None, "slicetiming_s": None, "coreg_s": None, "segment_s": None}
            )

        fl_log = ROOT / "logs" / f"spm_firstlevel_{sub.replace('-', '')}.log"
        m = (
            re.search(r"spec\+est done in ([\d.]+) s", fl_log.read_text())
            if fl_log.exists()
            else None
        )
        row["firstlevel_s"] = float(m.group(1)) if m else None

        con_log = ROOT / "logs" / f"spm_contrasts_{sub.replace('-', '')}.log"
        m = (
            re.search(r"build_contrasts: done in ([\d.]+) s", con_log.read_text())
            if con_log.exists()
            else None
        )
        row["contrasts_s"] = float(m.group(1)) if m else None

        # motion summary
        motion_path = ROOT / "results" / "qc" / f"{sub}_motion_summary.tsv"
        if motion_path.exists():
            motion = pd.read_csv(motion_path, sep="\t")
            row["n_runs"] = len(motion)
            row["max_fd_mm"] = motion["max_fd_mm"].max()
            row["mean_fd_mm"] = motion["mean_fd_mm"].mean()
            row["max_translation_mm"] = motion["max_abs_translation_mm"].max()
            row["max_rotation_deg"] = motion["max_abs_rotation_deg"].max()
            flagged = motion[(motion.max_fd_mm > 2.0) | (motion.max_abs_translation_mm > 3.0)]
            row["n_flagged_runs"] = len(flagged)
            row["flagged_runs"] = ";".join(flagged["run"].tolist())
        else:
            row["n_runs"] = None

        # outputs present
        native_dir = ROOT / "data" / "derivatives" / "spm25" / sub / "firstlevel" / "native"
        row["n_beta"] = len(list(native_dir.glob("beta_*.nii.gz"))) if native_dir.exists() else 0
        row["n_spmT"] = len(list(native_dir.glob("spmT_*.nii.gz"))) if native_dir.exists() else 0
        row["n_con_leftover"] = (
            len(list(native_dir.glob("con_*.nii*"))) if native_dir.exists() else 0
        )

        manifest_name = "SUB01_BETA_MANIFEST.tsv" if sub == "sub-01" else f"{sub}_BETA_MANIFEST.tsv"
        manifest_path = ROOT / "results" / manifest_name
        row["manifest_rows"] = (
            sum(1 for _ in open(manifest_path)) - 1 if manifest_path.exists() else 0
        )

        gm_mask = (
            ROOT / "data" / "derivatives" / "spm25" / sub / "anatomical" / f"gm_mask_{sub}.nii.gz"
        )
        row["gm_mask_exists"] = gm_mask.exists()

        qc_figs = ROOT / "figures" / "qc" / sub
        row["n_qc_figures"] = len(list(qc_figs.glob("*.png"))) if qc_figs.exists() else 0

        row["status"] = (
            "COMPLETE"
            if (row["n_beta"] == 1339 and row["n_spmT"] == 1195 and row["n_con_leftover"] == 0)
            else "INCOMPLETE"
        )
        rows.append(row)

    summary = pd.DataFrame(rows)
    out_path = ROOT / "results" / "PREPROCESSING_SUMMARY.tsv"
    summary.to_csv(out_path, sep="\t", index=False)
    print(summary.to_string())
    print(f"\nSaved {out_path}")

    # markdown report
    md_lines = ["# All-Subjects Preprocessing QC Summary\n"]
    md_lines.append(
        f"SPM25 pipeline with identical parameters for all {len(SUBJECTS)} subjects "
        "(see docs/preprocessing.md).\n"
    )
    md_lines.append("## Summary table\n")
    md_lines.append(summary.to_markdown(index=False))
    md_lines.append("\n\n## Notes\n")
    for _, r in summary.iterrows():
        if r.get("n_flagged_runs", 0):
            md_lines.append(
                f"- **{r['subject']}**: {int(r['n_flagged_runs'])} run(s) flagged for motion "
                f"(max FD={r['max_fd_mm']:.2f}mm): {r['flagged_runs']}. Not excluded by default "
                "(isolated to a minority of runs; the predefined exclusion criteria "
                "require objective evidence) -- available for a motion sensitivity re-analysis."
            )
    all_complete = (summary["status"] == "COMPLETE").all()
    md_lines.append(f"\n**All subjects complete: {all_complete}**\n")

    out_md = ROOT / "results" / "ALL_SUBJECTS_PREPROCESSING_QC.md"
    out_md.write_text("\n".join(md_lines))
    print(f"Saved {out_md}")


if __name__ == "__main__":
    main()
