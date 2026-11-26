import pandas as pd

df = pd.read_csv(
    "data/processed/transactions_clean.csv",
    usecols=["household_key"]
)

households = df[["household_key"]].drop_duplicates()

households.to_csv(
    "data/processed/household_keys.csv",
    index=False
)

print(f"Unique households: {len(households):,}")

