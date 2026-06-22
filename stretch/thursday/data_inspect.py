"""
data_inspect.py
───────────────
Inspection utilities for the Summarize-then-QA stretch assignment.

Usage:
    python stretch/thursday/data_inspect.py              # print all 12 target articles + verify test set
    python stretch/thursday/data_inspect.py NEWS_0005    # print one article only
"""

import sys
import pandas as pd

# ── Config ───────────────────────────────────────────────────────────────────

TARGET_IDS = [
    "NEWS_0001",
    "NEWS_0003",
    "NEWS_0005",
    "NEWS_0006",
    "NEWS_0007",
    "NEWS_0008",
    "NEWS_0009",
    "NEWS_0010",
    "NEWS_0011",
    "NEWS_0013",
    "NEWS_0014",
    "NEWS_0017",
]

# ── Load data ────────────────────────────────────────────────────────────────

df = pd.read_csv("data/tech_news_articles.csv")
df["token_length"] = df["text"].apply(lambda t: len(str(t).split()))
lookup = df.set_index("article_id")

# ── Article printer ──────────────────────────────────────────────────────────

ids_to_print = [sys.argv[1]] if len(sys.argv) > 1 else TARGET_IDS

for aid in ids_to_print:
    if aid not in lookup.index:
        print(f"Article {aid} not found.")
        continue
    row = lookup.loc[aid]
    bar = "═" * 72
    print(f"\n{bar}")
    print(f"  ARTICLE ID : {aid}")
    print(f"  TOKENS     : {row['token_length']}")
    print(f"  SOURCE     : {row.get('source', 'N/A')}")
    print(f"  CATEGORY   : {row.get('category_keyword', 'N/A')}")
    print(bar)
    print(row["text"])
    print()

# ── Test set verifier (runs only when printing all articles) ─────────────────

if len(sys.argv) == 1:
    print("\n" + "─" * 72)
    print("  TEST SET VERIFICATION")
    print("─" * 72)

    qa = pd.read_csv("stretch/thursday/qa_test_set.csv")
    assert len(qa) == 20, f"Expected 20 rows, got {len(qa)}"

    all_ok = True
    for _, row in qa.iterrows():
        text = lookup.loc[row["article_id"]]["text"]
        found = row["gold_answer"] in text
        status = "✅" if found else "❌"
        if not found:
            all_ok = False
        print(
            f"{status}  {row['qid']}  [{row['article_id']}]  '{row['gold_answer'][:60]}'"
        )

    print()
    if all_ok:
        print("✅  All 20 gold_answers verified — ready to submit.")
    else:
        print("❌  Some answers failed — fix before submitting.")

# ── Substring verifier (call interactively) ──────────────────────────────────


def verify(article_id: str, gold_answer: str) -> bool:
    """Quick helper to verify a copy-pasted answer is an exact substring."""
    text = lookup.loc[article_id]["text"]
    found = gold_answer in text
    status = "✅ FOUND" if found else "❌ NOT FOUND"
    print(f"{status}: '{gold_answer[:80]}' in {article_id}")
    return found
