"""Validate a Kaggle submission CSV against sample_submission.csv."""

import sys
import pandas as pd


def validate(sub_path: str, sample_path: str = "sample_submission.csv") -> None:
    sub = pd.read_csv(sub_path)
    sample = pd.read_csv(sample_path)

    assert sub.shape == sample.shape, f"Shape mismatch: {sub.shape} != {sample.shape}"
    assert list(sub.columns) == list(sample.columns), f"Columns mismatch: {list(sub.columns)}"
    assert (sub["id"] == sample["id"]).all(), "ID column does not match sample_submission.csv"
    assert sub.isnull().sum().sum() == 0, f"Null values found: {sub.isnull().sum().to_dict()}"
    assert (sub["is_fraud"] >= 0).all() and (sub["is_fraud"] <= 1).all(), "Predictions outside [0, 1]"

    print(f"OK: {sub_path}")
    print(f"  Rows:  {len(sub)}")
    print(f"  Range: [{sub['is_fraud'].min():.6e}, {sub['is_fraud'].max():.6f}]")
    print(f"  Mean:  {sub['is_fraud'].mean():.6f}")


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else "submission_best.csv"
    validate(target)
