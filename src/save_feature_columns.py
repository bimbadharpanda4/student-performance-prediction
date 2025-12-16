import pandas as pd
df = pd.read_csv("data/processed/train.csv")
# drop target if present
if "target" in df.columns:
    df = df.drop(columns=["target"])
# write features in the same order used for training
with open("models/feature_columns.txt", "w") as f:
    for col in df.columns:
        f.write(f"{col}\n")
print("Saved models/feature_columns.txt with", len(df.columns), "features.")