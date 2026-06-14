"""
Dataset ingestion script — converts Kaggle Stack Overflow CSV to JSON for the RAG pipeline.

Usage:
  python scripts/ingest_dataset.py \
    --answers data/Answers.csv \
    --questions data/Questions.csv \
    --output data/sample_qa.json \
    --limit 5000
"""

import argparse
import json
import logging
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def ingest(answers_path: str, questions_path: str, output_path: str, limit: int):
    logger.info("Reading questions CSV...")
    questions_df = pd.read_csv(
        questions_path,
        usecols=["Id", "Title", "Body"],
        # usecols=["Id", "Title", "Body", "Tags"],
        encoding="ISO-8859-1",
        nrows=limit * 3,
    )
    questions_df.rename(columns={"Id": "QuestionId"}, inplace=True)

    logger.info("Reading answers CSV...")
    answers_df = pd.read_csv(
        answers_path,
        usecols=["Id", "ParentId", "Body", "Score"],
        encoding="ISO-8859-1",
        nrows=limit * 5,
    )

    # Keep only the highest-scored answer per question
    logger.info("Merging best answers...")
    best_answers = (
        answers_df.sort_values("Score", ascending=False)
        .drop_duplicates("ParentId")
        .rename(columns={"ParentId": "QuestionId", "Body": "AnswerBody"})
    )

    merged = questions_df.merge(best_answers[["QuestionId", "AnswerBody", "Score"]], on="QuestionId")
    merged = merged[merged["Score"] > 0].head(limit)

    # Clean HTML tags from body text (simple strip)
    import re
    def clean_html(text: str) -> str:
        return re.sub(r"<[^>]+>", " ", str(text)).strip()

    qa_pairs = []
    for i, row in merged.iterrows():
        tags = [t.strip("<>") for t in str(row.get("Tags", "")).split("><") if t]
        qa_pairs.append({
            "id": int(row["QuestionId"]),
            "question": clean_html(row["Title"]),
            "answer": clean_html(row["AnswerBody"])[:2000],  # truncate very long answers
            "tags": tags,
        })

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump(qa_pairs, f, indent=2)

    logger.info("Saved %d Q&A pairs to %s", len(qa_pairs), output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Stack Overflow dataset")
    parser.add_argument("--answers", required=True, help="Path to Answers.csv")
    parser.add_argument("--questions", required=True, help="Path to Questions.csv")
    parser.add_argument("--output", default="data/sample_qa.json")
    parser.add_argument("--limit", type=int, default=5000, help="Max Q&A pairs to import")
    args = parser.parse_args()

    ingest(args.answers, args.questions, args.output, args.limit)
