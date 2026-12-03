"""Leave-one-participant-out (LOSO) generalization of the task geometry, in MNI space.

The group (five participants) never includes the held-out participant. Three families of
statistics are computed:
  (1) subspace overlap and principal angles between group and held-out bases. Projector
      overlap is invariant to permuting task rows (X and PX share their right singular
      vectors), so it measures shared spatial structure, not shared task geometry;
  (2) correspondence between the group RSM and the held-out participant's RSM, against a
      task-label permutation null;
  (3) identification of the held-out participant's task patterns from the group's mean
      patterns.
Families (2) and (3) test task geometry. Where indicated, group and held-out data come from
different blocks (group TRAINING with held-out TEST, and the reverse), so block-specific
nuisance cannot inflate the result.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mni_data import build_common_mask, load_mni_matrices, center  # noqa: E402
from subspaces import right_basis_all, overlap_all_ranks, principal_angles  # noqa: E402
from nulls import random_orthonormal_overlap  # noqa: E402

SEED = 20260909
RANKS = list(range(1, 21))
KMAX = max(RANKS)
SUBJECTS = [f"sub-0{i}" for i in range(1, 7)]
N_PERM = 2000


def rsm_upper(X):
    Xn = X - X.mean(axis=1, keepdims=True)
    Xn = Xn / (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-12)
    R = Xn @ Xn.T
    return R, R[np.triu_indices(R.shape[0], k=1)]


def corr_rows(A, B):
    An = A - A.mean(axis=1, keepdims=True)
    Bn = B - B.mean(axis=1, keepdims=True)
    An /= np.linalg.norm(An, axis=1, keepdims=True) + 1e-12
    Bn /= np.linalg.norm(Bn, axis=1, keepdims=True) + 1e-12
    return An @ Bn.T


def main():
    out_dir = ROOT / "results" / "cross_subject"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("Building common MNI mask (GM ∩ all-subject EPI coverage)...")
    mask_path = build_common_mask(SUBJECTS)
    import nibabel as nib

    n_vox = int(nib.load(str(mask_path)).get_fdata().astype(bool).sum())
    print(f"  common mask voxels: {n_vox}")

    print("Loading MNI matrices...")
    mats, conditions = load_mni_matrices(SUBJECTS, mask_path)
    C = {k: center(v.astype(np.float64), across_tasks=True) for k, v in mats.items()}
    n_tasks = len(conditions)

    gen_rows, rec_rows, ang_rows, dec_rows = [], [], [], []

    for held in SUBJECTS:
        others = [s for s in SUBJECTS if s != held]
        print(f"\n=== held-out: {held} ===")

        for group_split in ["test", "training"]:
            eval_split = "training" if group_split == "test" else "test"
            G = np.mean([C[(s, group_split)] for s in others], axis=0)
            Xh = C[(held, eval_split)]

            V_G = right_basis_all(G, KMAX)
            V_h = right_basis_all(Xh, KMAX)
            ov = overlap_all_ranks(V_G, V_h, RANKS)

            for r in RANKS:
                ang = np.degrees(principal_angles(V_G[:r], V_h[:r]))
                null = random_orthonormal_overlap(n_vox, r, n_reps=40, seed=SEED + r)
                proj = Xh @ V_G[:r].T @ V_G[:r]
                rec = float(np.sum(proj**2) / np.sum(Xh**2))
                gen_rows.append(
                    dict(
                        held_out=held,
                        group_split=group_split,
                        eval_split=eval_split,
                        rank=r,
                        projector_overlap=ov[r],
                        null_random_overlap_95pct=float(np.percentile(null, 95)),
                        above_random_null=bool(ov[r] > np.percentile(null, 95)),
                        mean_principal_angle_deg=float(ang.mean()),
                        min_principal_angle_deg=float(ang.min()),
                        task_correspondence_invariant=True,
                    )
                )
                rec_rows.append(
                    dict(
                        held_out=held,
                        group_split=group_split,
                        eval_split=eval_split,
                        rank=r,
                        recon_group_basis_on_heldout=rec,
                        null_recon_expected=r / n_vox,
                        task_correspondence_invariant=True,
                    )
                )
                for k, a in enumerate(ang):
                    ang_rows.append(
                        dict(
                            held_out=held,
                            group_split=group_split,
                            rank=r,
                            angle_index=k + 1,
                            angle_deg=float(a),
                        )
                    )

            # ---------- (2) cross-subject RSM correspondence ----------
            Rg, vg = rsm_upper(G)
            Rh, vh = rsm_upper(Xh)
            r_p = float(np.corrcoef(vg, vh)[0, 1])
            r_s, _ = spearmanr(vg, vh)
            iu = np.triu_indices(n_tasks, k=1)
            null_r = np.empty(N_PERM)
            for i in range(N_PERM):
                perm = rng.permutation(n_tasks)
                null_r[i] = np.corrcoef(Rg[np.ix_(perm, perm)][iu], vh)[0, 1]

            # ---------- (3) cross-subject task identification ----------
            Rcross = corr_rows(Xh, G)  # rows: held-out task i, cols: group task j
            diag = np.diag(Rcross)
            off = Rcross[~np.eye(n_tasks, dtype=bool)]
            top1 = float((np.argmax(Rcross, axis=1) == np.arange(n_tasks)).mean())
            ranks_correct = np.array([(Rcross[i] >= Rcross[i, i]).sum() for i in range(n_tasks)])
            null_top1 = np.empty(N_PERM)
            pred = np.argmax(Rcross, axis=1)
            for i in range(N_PERM):
                null_top1[i] = float((pred == rng.permutation(n_tasks)).mean())

            dec_rows.append(
                dict(
                    held_out=held,
                    group_split=group_split,
                    eval_split=eval_split,
                    rsm_pearson=r_p,
                    rsm_spearman=float(r_s),
                    rsm_null_95pct=float(np.percentile(null_r, 95)),
                    rsm_empirical_p=float((null_r >= r_p).mean()),
                    ident_top1_acc=top1,
                    ident_null_top1_95pct=float(np.percentile(null_top1, 95)),
                    ident_empirical_p=float((null_top1 >= top1).mean()),
                    ident_median_rank_of_correct=float(np.median(ranks_correct)),
                    same_task_r_mean=float(diag.mean()),
                    diff_task_r_mean=float(off.mean()),
                    diag_minus_offdiag=float(diag.mean() - off.mean()),
                    n_tasks=n_tasks,
                )
            )
            print(
                f"  [{group_split}->{eval_split}] RSM r={r_p:.4f} (p={ (null_r>=r_p).mean():.4f}) | "
                f"ident top1={top1:.4f} (p={(null_top1>=top1).mean():.4f}) | "
                f"diag-offdiag={diag.mean()-off.mean():.4f}"
            )

    pd.DataFrame(gen_rows).to_csv(out_dir / "LOSO_CORE_GENERALIZATION.tsv", sep="\t", index=False)
    pd.DataFrame(rec_rows).to_csv(out_dir / "LOSO_RECONSTRUCTION.tsv", sep="\t", index=False)
    pd.DataFrame(ang_rows).to_csv(out_dir / "LOSO_PRINCIPAL_ANGLES.tsv", sep="\t", index=False)
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(out_dir / "loso_tests.tsv", sep="\t", index=False)

    print("\n=== Cross-subject tests of task geometry (task-correspondence dependent) ===")
    print(
        dec[
            [
                "held_out",
                "group_split",
                "rsm_pearson",
                "rsm_empirical_p",
                "ident_top1_acc",
                "ident_empirical_p",
                "diag_minus_offdiag",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"\nSaved LOSO tables to {out_dir}")


if __name__ == "__main__":
    main()
