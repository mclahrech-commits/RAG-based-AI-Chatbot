import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

df = pd.read_json("clean.jsonl", lines=True)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " "],
)

rows = []
for article in df.itertuples():
    pieces = splitter.split_text(article.text)
    for i, piece in enumerate(pieces):
        piece = piece.strip()
        if len(piece) < 80:          # نتجاهل القطع التافهة
            continue
        rows.append({
            "id": f"{article.title}__{i}",
            # نضيف العنوان لأول النص: يحسّن البحث كثيراً
            "text": f"{article.title}: {piece}",
            "title": article.title,
            "url": article.url,
        })

out = pd.DataFrame(rows)
out.to_json("chunks.jsonl", orient="records", lines=True, force_ascii=False)

print("Articles:", len(df))
print("Chunks:", len(out))
print("Avg chunk length:", int(out["text"].str.len().mean()))
print("\n--- sample chunk ---")
print(out.iloc[5]["text"])