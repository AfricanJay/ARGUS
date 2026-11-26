
from pathlib import Path
import pandas as pd

# Project directories
BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

audit_results = []

for file_path in sorted(RAW_DIR.glob("*.csv")):
    print(f"\n{'=' * 60}")
    print(f"FILE: {file_path.name}")
    print(f"{'=' * 60}")

    # Read a sample first to inspect structure
    sample = pd.read_csv(file_path, nrows=5)

    print("\nCOLUMNS:")
    print(sample.columns.tolist())

    print("\nFIRST FIVE ROWS:")
    print(sample.to_string(index=False))

    # Read full dataset for basic quality checks
    df = pd.read_csv(file_path, low_memory=False)

    print(f"\nROWS: {len(df):,}")
    print(f"COLUMNS: {len(df.columns)}")

    print("\nDATA TYPES:")
    print(df.dtypes)

    print("\nMISSING VALUES:")
    print(df.isna().sum())

    print("\nDUPLICATE ROWS:")
    print(df.duplicated().sum())

    for column in df.columns:
        audit_results.append({
            "file": file_path.name,
            "column": column,
            "data_type": str(df[column].dtype),
            "total_rows": len(df),
            "missing_values": int(df[column].isna().sum()),
            "missing_pct": round(
                df[column].isna().mean() * 100, 2
            ),
            "unique_values": df[column].nunique(
                dropna=True
            ),
            "file_duplicate_rows": int(
                df.duplicated().sum()
            )
        })

# Save audit report
audit_df = pd.DataFrame(audit_results)

output_path = REPORT_DIR / "data_audit.csv"
audit_df.to_csv(output_path, index=False)

print("\nAUDIT COMPLETE!")
print(f"Report saved to: {output_path}")
