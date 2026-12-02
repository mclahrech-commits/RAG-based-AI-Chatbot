import pandas as pd

df = pd.read_json("raw.jsonl", lines=True)

print(df.shape)
print(df["text"].str.len().describe())
print("duplicate titles:", df.duplicated(subset="title").sum())
print("too short:", (df["text"].str.len() < 50).sum())
print("\n--- titles sample ---")
print(df["title"].head(15).tolist())
print("\n--- text sample ---")
print(df.iloc[0]["text"][:600])