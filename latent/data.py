"""One reviewed human reply per root prompt, no threaded continuations."""
import gzip
import json
from hashlib import sha256


def clean(row):
    labels = row.get("labels") or {}
    return (row.get("lang") == "ru" and row.get("deleted") is False
            and row.get("review_result") is True and row.get("synthetic") is False
            and row.get("text", "").strip() and "<|" not in row["text"]
            and not any(labels.get(k, {}).get("value", 0) > 0
                        for k in ("pii", "spam", "not_appropriate", "sexual_content", "hate_speech")))


def normalize(text):
    return " ".join(text.casefold().split())


def split(rows):
    roots = {}
    replies = []
    for row in rows:
        if not clean(row):
            continue
        if row["role"] == "prompter" and row.get("parent_id") is None:
            roots[row["message_id"]] = row["text"].strip()
        elif row["role"] == "assistant" and row.get("rank") == 0:
            replies.append((row["parent_id"], row["text"].strip()))
    questions, answers = set(), set()
    train, test = [], []
    for parent, answer in replies:
        if parent not in roots:
            continue
        prompt = roots[parent]
        q, a = normalize(prompt), normalize(answer)
        if q in questions or a in answers:
            continue
        questions.add(q)
        answers.add(a)
        held = sha256(q.encode()).digest()[0] < 51
        (test if held else train).append((prompt, answer))
    return train, test


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return split(map(json.loads, f))
