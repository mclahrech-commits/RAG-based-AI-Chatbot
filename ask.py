import os
from dotenv import load_dotenv
load_dotenv()
import time
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI

MAX_DISTANCE = 0.55
TOP_K = 5

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
col = chromadb.PersistentClient(path="./db").get_collection("medical")

llm = OpenAI(
    base_url=os.environ["LLM_BASE_URL"],
    api_key=os.environ["LLM_API_KEY"],
)
LLM_MODEL = os.environ["LLM_MODEL"]

SYSTEM = (
    "You are a medical information assistant. Answer ONLY using the provided "
    "context. If the context does not contain the answer, say you don't have "
    "enough information. Keep answers short and clear. This is general "
    "information, not a diagnosis; suggest seeing a doctor for personal medical concerns."
)

def call_llm(messages):
    for attempt in range(4):
        try:
            r = llm.chat.completions.create(
                model=LLM_MODEL, messages=messages, temperature=0.2
            )
            return r.choices[0].message.content
        except Exception as e:
            print(f"  (LLM error: {type(e).__name__}, retry {attempt + 1}/4)")
            time.sleep(3 * (attempt + 1))
    return None

def ask(question):
    res = col.query(
        query_embeddings=model.encode([question], normalize_embeddings=True).tolist(),
        n_results=TOP_K,
    )
    items = [
        (doc, meta, dist)
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        if dist <= MAX_DISTANCE
    ]
    if not items:
        return "I don't have enough information about that in my knowledge base.", []

    context = "\n---\n".join(doc for doc, _, _ in items)
    answer = call_llm([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ])
    sources = sorted({(m["title"], m["url"]) for _, m, _ in items})
    if answer is None:
        return "The AI service is busy right now. Please try again in a moment.", sources
    return answer, sources

if __name__ == "__main__":
    while True:
        q = input("\nQuestion (or 'exit'): ").strip()
        if q.lower() == "exit":
            break
        answer, sources = ask(q)
        print("\n" + answer)
        for title, url in sources:
            print(f"  [source] {title}: {url}")