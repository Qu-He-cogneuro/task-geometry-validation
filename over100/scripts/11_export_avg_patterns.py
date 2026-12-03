"""Export averaged task patterns per participant and block as native-space NIfTI maps,
ready for SPM25 Normalise:Write into MNI space.

Per participant: 103 TEST-averaged and 103 TRAINING-averaged maps (206 maps instead of all
1339 repetition-level betas). Averaging uses raw beta values; centring is applied later,
inside the common MNI mask, so the maps can be reused with any centring scheme.

Output: data/interim/mni_work/<sub>/native/{split}_{condition}.nii (uncompressed, because
SPM cannot read .nii.gz).
"""

import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from repeat_index import load_repeat_index  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="*", default=None)
    args = ap.parse_args()

    idx = load_repeat_index(ROOT)
    subjects = args.subjects or sorted(idx["subject"].unique())

    manifest_rows = []
    for sub in subjects:
        out_dir = ROOT / "data" / "interim" / "mni_work" / sub / "native"
        out_dir.mkdir(parents=True, exist_ok=True)
        sub_rows = idx[(idx.subject == sub) & (idx.is_task)]
        ref_img = nib.load(sub_rows.iloc[0]["beta_path"])
        shape, affine, header = ref_img.shape, ref_img.affine, ref_img.header

        n_written = 0
        for split in ["test", "training"]:
            split_rows = sub_rows[sub_rows.split == split]
            for cond, grp in split_rows.groupby("condition"):
                acc = np.zeros(shape, dtype=np.float64)
                n_ok = 0
                for p in grp["beta_path"]:
                    d = nib.load(p).get_fdata()
                    acc += np.nan_to_num(d, nan=0.0)
                    n_ok += 1
                mean_map = (acc / n_ok).astype(np.float32)
                out_path = out_dir / f"{split}_{cond}.nii"
                nib.save(nib.Nifti1Image(mean_map, affine, header), str(out_path))
                manifest_rows.append(
                    {
                        "subject": sub,
                        "split": split,
                        "condition": cond,
                        "n_reps_averaged": n_ok,
                        "native_path": str(out_path.relative_to(ROOT)),
                    }
                )
                n_written += 1
        print(f"{sub}: wrote {n_written} averaged native maps to {out_dir}")

    man = pd.DataFrame(manifest_rows)
    man_path = ROOT / "results" / "cross_subject" / "AVG_PATTERN_MANIFEST.tsv"
    man_path.parent.mkdir(parents=True, exist_ok=True)
    man.to_csv(man_path, sep="\t", index=False)
    print(f"\nWrote manifest: {man_path} ({len(man)} maps)")
    print(man.groupby(["subject", "split"]).size().to_string())


if __name__ == "__main__":
    main()
