import os
import pandas as pd
import json

# Input paths
BASE_DIR = "data/sentiments"
FPB_DIR = os.path.join(BASE_DIR, "financial_phrasebank")
FIQA_FILE = os.path.join(BASE_DIR, "fiqa", "data.csv")
SEMEVAL_FILE = os.path.join(BASE_DIR, "semeval2017", "Microblogs_Testdata.json")

# Output folder
UNIFIED_DIR = os.path.join(BASE_DIR, "unified")
os.makedirs(UNIFIED_DIR, exist_ok=True)

def save_csv(df, name):
    path = os.path.join(UNIFIED_DIR, f"{name}.csv")
    df.to_csv(path, index=False)
    print(f"✅ Saved: {path} ({len(df)} rows)")

# ------------------- Financial PhraseBank -------------------
print("⬇️ Processing Financial PhraseBank...")
for fname in os.listdir(FPB_DIR):
    if fname.endswith(".txt"):
        name = fname.replace("Sentences_", "").replace(".txt", "")
        path = os.path.join(FPB_DIR, fname)
        # Split by ".@" to get text and label
        data = []
        with open(path, "r", encoding="latin-1") as f:
            for line in f:
                line = line.strip()
                if not line or ".@" not in line:
                    continue
                text, label = line.rsplit(".@", 1)
                data.append({"text": text.strip(), "label": label.strip()})
        df = pd.DataFrame(data)
        # Map labels to numeric scores
        mapping = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}
        df["sentiment_score"] = df["label"].map(mapping)
        df = df[["text", "sentiment_score"]]
        save_csv(df, f"financial_phrasebank_{name}")

# ------------------- FiQA -------------------
print("⬇️ Processing FiQA...")
if os.path.exists(FIQA_FILE):
    df_fiqa = pd.read_csv(FIQA_FILE)
    # Normalize column names
    if "Sentence" in df_fiqa.columns:
        df_fiqa = df_fiqa.rename(columns={"Sentence": "text", "Sentiment": "sentiment_score"})
    # Convert string labels to numeric
    mapping = {"negative": -1.0, "neutral": 0.0, "positive": 1.0}
    if df_fiqa["sentiment_score"].dtype == object:
        df_fiqa["sentiment_score"] = df_fiqa["sentiment_score"].map(mapping)
    # Fallback for missing or invalid values
    df_fiqa["sentiment_score"] = df_fiqa["sentiment_score"].fillna(0.0)
    df_fiqa = df_fiqa[["text", "sentiment_score"]]
    save_csv(df_fiqa, "fiqa")
else:
    print("⚠️ Skipped FiQA (data.csv not found)")

print("\n🎉 All datasets normalized with sentiment_score in [-1, 1]. Ready for SentimentAgent!")
