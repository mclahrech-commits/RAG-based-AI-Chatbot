from datasets import load_dataset
import pandas as pd

ds = load_dataset("wikimedia/wikipedia", "20231101.simple",
                  split="train", streaming=True)

keywords = ["disease", "symptoms", "treatment", "vitamin", "syndrome", "medicine"]
rows = []
scanned = 0
MAX_SCAN = 15000    

for item in ds:
    scanned += 1
    title = item["title"].lower()
    intro = item["text"][:300].lower()
    if any(k in title or k in intro for k in keywords):
        rows.append({"title": item["title"], "text": item["text"], "url": item["url"]})
    if len(rows) >= 800 or scanned >= MAX_SCAN:
        break

df = pd.DataFrame(rows)
df.to_json("raw.jsonl", orient="records", lines=True, force_ascii=False)
print(f"Scanned {scanned}, saved {len(df)} articles")