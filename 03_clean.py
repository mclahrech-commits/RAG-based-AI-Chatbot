import re
import pandas as pd

df = pd.read_json("raw.jsonl", lines=True)
print("Before:", len(df))

# ============ 1) إعدادات الفلترة ============

MED_WORDS = [
    "disease", "symptom", "treatment", "vitamin", "syndrome", "medicine",
    "doctor", "patient", "infection", "virus", "bacteria", "illness",
    "medical", "health", "diagnosis", "cure", "drug", "cancer", "pain",
    "disorder", "condition", "surgery", "hospital", "blood", "body",
]

# حذف إجباري: خارج الموضوع، يتغلب على كل شيء
BAD_TITLES = {
    "Application", "Lime", "Statistics", "Classical element", "Nobel Prize",
    "Arthur Conan Doyle", "Technology", "Profession", "Occupation",
    "Condition", "Conversion", "Prevention", "Blackout", "Minerva", "Apollo",
    "Chemist", "Sigmund Freud", "Edvard Munch", "Gómez Pereira",
    "Turquoise (color)", "Henry Addington, 1st Viscount Sidmouth",
    "The Masque of the Red Death", "Plant pathology", "Graham Chapman",
    "Linda Ronstadt", "Anastacia", "Janet Reno", "Colleen Fitzpatrick",
    "Eugene McCarthy", "Karel Svoboda", "Bertolt Brecht", "Atahualpa",
    "Dr. Hook & The Medicine Show", "People for the Ethical Treatment of Animals",
    "Black comedy", "Laramie, Wyoming", "MB", "MVP", "O", "Sewer",
    "European sprat", "Camucamu", "Cherry", "Blackcurrant", "Orange (fruit)",
    "Chili pepper", "Olive oil", "Garlic", "Herb", "Tannin", "Rose hip",
    "Ecosystem services", "Bartholomew the Apostle", "Paul Karrer",
    "Myxobolus cerebralis", "Medicine man", "Biotechnology",
}

# إبقاء إجباري: مقالات طبية يظلمها الفلتر الآلي
KEEP_TITLES = {
    "Insomnia", "Pertussis", "Anthrax", "Sildenafil", "Cryptorchidism",
    "Neurosurgery", "Encephalopathy", "Cytokine", "Prion", "Gingivitis",
    "Infertility", "Kuru", "Birth control", "Salicylic acid",
    "Great Plague of London", "Vytorin", "Coprolalia", "Germ", "Histology",
    "Food pyramid", "Iodised salt", "Paraphilia", "Sex education",
    "Biological warfare", "Alimentary canal", "Glans penis", "Sick",
    "Bolus", "Malignant",
}

DISAMBIG = ["may mean", "can mean", "may refer to", "can refer to",
            "has several uses"]

STOP_SECTIONS = {"references", "other websites", "related pages",
                 "external links", "see also", "notes", "further reading"}

# ============ 2) دوال مساعدة ============

def med_stats(text):
    t = text.lower()
    total = sum(t.count(w) for w in MED_WORDS)
    distinct = sum(1 for w in MED_WORDS if w in t)
    density = total / (len(t) / 1000 + 0.001)   # لكل 1000 حرف
    return density, distinct

def bad_title(t):
    return (
        t.startswith("List of")
        or "(disambiguation)" in t
        or bool(re.fullmatch(r"\d{1,4}", t))            # 1920
        or bool(re.fullmatch(r"[A-Z][a-z]+ \d{1,2}", t))  # April 25
    )

def is_disambig(text):
    return any(p in text[:250].lower() for p in DISAMBIG)

def clean_text(text):
    kept = []
    for line in text.split("\n"):
        if line.strip().strip("=").strip().lower() in STOP_SECTIONS:
            break                                   # نقطع عند أول قسم غير مفيد
        kept.append(line)
    t = "\n".join(kept)
    t = re.sub(r"<[^>]+>", " ", t)                  # HTML
    t = re.sub(r"http\S+", "", t)                   # روابط
    t = re.sub(r"\[\d+\]", "", t)                   # مراجع [1]
    t = re.sub(r"[ \t]+", " ", t)                   # مسافات
    t = re.sub(r"\n{3,}", "\n\n", t)                # أسطر فارغة
    return t.strip()

# ============ 3) التطبيق ============

df["text"] = df["text"].apply(clean_text)
stats = df["text"].apply(med_stats)
df["density"] = [s[0] for s in stats]
df["distinct"] = [s[1] for s in stats]

auto_reject = (
    df["title"].apply(bad_title)
    | df["text"].apply(is_disambig)
    | (df["text"].str.len() < 200)
    | (df["density"] < 3)
    | (df["distinct"] < 3)
)

# الترتيب: الآلي ← الإبقاء الإجباري يلغيه ← الحذف الإجباري يتغلب على الكل
reject = (auto_reject & ~df["title"].isin(KEEP_TITLES)) | df["title"].isin(BAD_TITLES)

# القوائم اليدوية لا تنقذ صفحات التوضيح الحقيقية
reject = reject | df["title"].apply(bad_title) | df["text"].apply(is_disambig)

removed = df[reject]
df = df[~reject].drop(columns=["density", "distinct"])
df = df.drop_duplicates(subset="title").reset_index(drop=True)

df.to_json("clean.jsonl", orient="records", lines=True, force_ascii=False)

# ============ 4) تقرير ============

print(f"Removed: {len(removed)}")
print("After:", len(df))
print("Avg length:", int(df["text"].str.len().mean()))
print("\nKept titles:")
print(df["title"].tolist())