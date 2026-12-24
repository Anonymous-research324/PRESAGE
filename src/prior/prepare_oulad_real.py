"""
Prepare the real OULAD student-level table (Kuzilek et al., Scientific Data 2017, CC BY 4.0)
from the official UCI/Open University archive (`04_data/oulad/oulad_uci.zip`).

Taskbook Section 5.1 specification:
- 32,593 students, 7 courses (code_module), 22 presentations (code_module x code_presentation)
- Features: student demographics + aggregated assessment scores + aggregated VLE click activity
- Target: `passed` (1 if final_result in {'Pass', 'Distinction'} else 0)
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OULAD_DIR = ROOT / "04_data" / "oulad"


def main():
    zip_path = OULAD_DIR / "oulad_uci.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Official OULAD archive not found at {zip_path}")

    extract_dir = OULAD_DIR / "raw"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    # Locate CSVs even if nested inside a subdirectory
    def find_csv(name: str) -> Path:
        matches = list(extract_dir.rglob(name))
        if not matches:
            raise FileNotFoundError(f"Could not find {name} inside {zip_path}")
        return matches[0]

    stu_info = pd.read_csv(find_csv("studentInfo.csv"))
    stu_assess = pd.read_csv(find_csv("studentAssessment.csv"))
    assess = pd.read_csv(find_csv("assessments.csv"))
    stu_vle = pd.read_csv(find_csv("studentVle.csv"))

    # 1. Merge assessment metadata to key by (code_module, code_presentation, id_student)
    sa = stu_assess.merge(assess[["id_assessment", "code_module", "code_presentation", "weight"]], on="id_assessment", how="left")
    sa["score"] = pd.to_numeric(sa["score"], errors="coerce")
    sa_agg = (
        sa.groupby(["code_module", "code_presentation", "id_student"], as_index=False)
        .agg(
            n_assessments_submitted=("id_assessment", "count"),
            avg_assessment_score=("score", "mean"),
            min_assessment_score=("score", "min"),
            max_assessment_score=("score", "max"),
        )
    )

    # 2. Aggregate VLE clicks by (code_module, code_presentation, id_student)
    vle_agg = (
        stu_vle.groupby(["code_module", "code_presentation", "id_student"], as_index=False)
        .agg(
            vle_total_clicks=("sum_click", "sum"),
            vle_active_days=("date", "nunique"),
            vle_n_interactions=("sum_click", "count"),
        )
    )

    # 3. Join onto studentInfo
    df = stu_info.merge(sa_agg, on=["code_module", "code_presentation", "id_student"], how="left")
    df = df.merge(vle_agg, on=["code_module", "code_presentation", "id_student"], how="left")

    # Fill genuine zero-activity students (no submissions / no clicks) with 0 where appropriate
    for c in ["n_assessments_submitted", "vle_total_clicks", "vle_active_days", "vle_n_interactions"]:
        df[c] = df[c].fillna(0.0)
    for c in ["avg_assessment_score", "min_assessment_score", "max_assessment_score"]:
        df[c] = df[c].fillna(0.0)

    # Binary target: Pass / Distinction -> 1, Fail / Withdrawn -> 0
    df["passed"] = df["final_result"].isin(["Pass", "Distinction"]).astype(int)

    # Drop identifier and leaky outcome column
    feature_cols = [
        "code_module",
        "code_presentation",
        "gender",
        "region",
        "highest_education",
        "imd_band",
        "age_band",
        "num_of_prev_attempts",
        "studied_credits",
        "disability",
        "n_assessments_submitted",
        "avg_assessment_score",
        "min_assessment_score",
        "max_assessment_score",
        "vle_total_clicks",
        "vle_active_days",
        "vle_n_interactions",
        "passed",
    ]
    df_out = df[feature_cols].copy()

    out_csv = OULAD_DIR / "oulad_student_table.csv"
    df_out.to_csv(out_csv, index=False)

    audit = {
        "source": "Official UCI ML Repository ID 349 (Kuzilek et al., Scientific Data 2017, CC BY 4.0)",
        "n_rows": int(len(df_out)),
        "n_cols": int(df_out.shape[1]),
        "n_courses": int(stu_info["code_module"].nunique()),
        "n_presentations": int(stu_info[["code_module", "code_presentation"]].drop_duplicates().shape[0]),
        "passed_rate": round(float(df_out["passed"].mean()), 4),
        "columns": feature_cols,
        "output_csv": str(out_csv),
    }
    (OULAD_DIR / "oulad_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
