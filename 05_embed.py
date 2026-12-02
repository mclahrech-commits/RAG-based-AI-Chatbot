import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer

df = pd.read_json("chunks.jsonl", lines=True)

# نموذج صغير (~90 MB) سريع ويعمل على CPU
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

print("Encoding", len(df), "chunks...")
embeddings = model.encode(
    df["text"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
)

client = chromadb.PersistentClient(path="./db")
# نحذف المجموعة القديمة إن وُجدت حتى لا تتكرر البيانات عند إعادة التشغيل
try:
    client.delete_collection("medical")
except Exception:
    pass
col = client.create_collection("medical", metadata={"hnsw:space": "cosine"})

BATCH = 200
for i in range(0, len(df), BATCH):
    part = df.iloc[i:i + BATCH]
    col.add(
        ids=part["id"].tolist(),
        documents=part["text"].tolist(),
        embeddings=embeddings[i:i + BATCH].tolist(),
        metadatas=[{"title": t, "url": u} for t, u in zip(part["title"], part["url"])],
    )

print("Stored:", col.count(), "chunks")

# ---------- اختبار بحث سريع ----------
for q in ["What causes malaria?", "How to treat a burn?", "symptoms of vitamin C deficiency"]:
    res = col.query(
        query_embeddings=model.encode([q], normalize_embeddings=True).tolist(),
        n_results=3,
    )
    print("\nQ:", q)
    for meta, dist in zip(res["metadatas"][0], res["distances"][0]):
        print("  ->", meta["title"], round(dist, 3))