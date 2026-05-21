import re
import string
from collections import Counter
from transformers import pipeline


def get_qa_model_name() -> str:
    return "distilbert-base-cased-distilled-squad"


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = " ".join(s.split())
    return s


def exact_match(pred: str, gold: str) -> int:
    return int(normalize_answer(gold) == normalize_answer(pred))


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = normalize_answer(pred).split()
    gold_tokens = normalize_answer(gold).split()

    if not pred_tokens and not gold_tokens:
        return 1.0

    if not pred_tokens or not gold_tokens:
        return 0.0

    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)

    common = pred_counter & gold_counter
    num_same = sum(common.values())

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def build_qa_pipeline(model_name: str):
    return pipeline("question-answering", model=model_name)


def predict_one(qa, question: str, context: str) -> str:
    output = qa(question=question, context=context)
    return output["answer"]
