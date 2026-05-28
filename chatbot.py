"""Clean, defensive inference wrapper for Mining AI Chatbot.

This module intentionally keeps heavy ML imports optional so the package can be
imported in minimal environments. If a fine-tuned model exists in ./model and
the transformers/torch libraries are available, the model will be used for
prediction; otherwise a compact rule-based fallback is used.
"""

import json
import os
import logging
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except Exception:
    torch = None

"""Clean, defensive inference wrapper for Mining AI Chatbot.

This module intentionally keeps heavy ML imports optional so the package can be
imported in minimal environments. If a fine-tuned model exists in ./model and
the transformers/torch libraries are available, the model will be used for
prediction; otherwise a compact rule-based fallback is used.
"""

import json
import os
import logging
from typing import Any, Dict, List, Optional, Tuple

try:
    import torch
except Exception:
    torch = None

try:
    from transformers import BertForSequenceClassification, BertTokenizer
except Exception:
    BertForSequenceClassification = None
    BertTokenizer = None

BASE = os.path.dirname(__file__)
MODEL_DIR = os.path.join(BASE, "model")
DATA_PATH = os.path.join(BASE, "data.json")
KB_PATH = os.path.join(BASE, "knowledge.json")

logger = logging.getLogger("mining_chatbot")
logger.addHandler(logging.NullHandler())

# Load intents defensively
try:
    with open(DATA_PATH, "r") as f:
        data = json.load(f)
        if not isinstance(data, dict) or "intents" not in data:
            raise ValueError("data.json missing 'intents' key")
except Exception as e:
    logger.warning("Failed to load intents from %s: %s", DATA_PATH, e)
    data = {"intents": []}

# Load labels if present
labels: Optional[List[str]] = None
labels_file = os.path.join(MODEL_DIR, "labels.json")
if os.path.exists(labels_file):
    try:
        with open(labels_file, "r") as f:
            labels = json.load(f)
            if not isinstance(labels, list):
                labels = None
    except Exception as e:
        logger.warning("Failed to load labels.json: %s", e)
        labels = None

if labels is None:
    labels = [it.get("tag") for it in data.get("intents", []) if "tag" in it]


def _load_model(model_dir: str) -> Tuple[Optional[Any], Optional[Any]]:
    if not os.path.exists(model_dir):
        logger.info("Model directory not found: %s", model_dir)
        return None, None
    if BertTokenizer is None or BertForSequenceClassification is None or torch is None:
        logger.info("Transformers/torch not available; skipping model load")
        return None, None
    try:
        tok = BertTokenizer.from_pretrained(model_dir)
        mdl = BertForSequenceClassification.from_pretrained(model_dir)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mdl.to(device)
        mdl.eval()
        logger.info("Loaded model from %s", model_dir)
        return tok, mdl
    except Exception as e:
        logger.warning("Model load failed: %s", e)
        return None, None


tokenizer, model = _load_model(MODEL_DIR)

# Load KB
kb: List[Dict[str, Any]] = []
if os.path.exists(KB_PATH):
    try:
        with open(KB_PATH, "r") as f:
            kb_data = json.load(f)
            if isinstance(kb_data, dict):
                kb = kb_data.get("kb", []) or []
    except Exception as e:
        logger.warning("Failed to load KB: %s", e)


def retrieve_kb(query: str, top_k: int = 2) -> List[Dict[str, Any]]:
    if not query or not kb:
        return []
    q = query.lower()
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for entry in kb:
        score = 0
        for t in entry.get("tags", []) if isinstance(entry.get("tags", []), list) else []:
            if t.lower() in q:
                score += 2
        text = (entry.get("text") or "").lower()
        for w in q.split():
            if w and w in text:
                score += 1
        if score > 0:
            scored.append((score, entry))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [s[1] for s in scored[:top_k]]


def predict(text: str) -> str:
    if model is not None and tokenizer is not None and torch is not None:
        try:
            device = next(model.parameters()).device
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                pred = int(torch.argmax(outputs.logits, dim=1).item())
                if isinstance(labels, list) and 0 <= pred < len(labels):
                    return labels[pred]
        except Exception as e:
            logger.warning("Model inference failed, falling back to rules: %s", e)

    q = (text or "").lower()
    for intent in data.get("intents", []):
        for p in intent.get("patterns", []):
            try:
                if p.lower() in q or q in p.lower():
                    return intent.get("tag")
            except Exception:
                continue

    if any(w in q for w in ["helmet", "ppe", "safety", "incident"]):
        return "safety"
    if any(w in q for w in ["excavator", "bulldozer", "equipment"]):
        return "equipment"
    if any(w in q for w in ["drill", "blasting", "process"]):
        return "process"
    if any(w in q for w in ["environment", "sustainable", "water"]):
        return "environment"
    if any(w in q for w in ["bye", "goodbye", "see you"]):
        return "goodbye"
    return "greeting"


def get_response(tag: str, query: Optional[str] = None) -> Dict[str, Any]:
    resp = ""
    for intent in data.get("intents", []):
        if intent.get("tag") == tag:
            resp = intent.get("responses", [""])[0]
            break
    kb_snips = retrieve_kb(query or "") if query else []
    return {"tag": tag, "response": resp, "kb": kb_snips}


if __name__ == "__main__":
    print("Mining AI Chatbot (type 'exit' to quit)")
    while True:
        msg = input("You: ")
        if msg.strip().lower() in ["exit", "quit"]:
            break
        tag = predict(msg)
        out = get_response(tag, msg)
        print("Bot:", out.get("response"))
        if out.get("kb"):
            print("KB snippets:")
            for s in out.get("kb"):
                print("-", s.get("title"), "->", (s.get("text") or "")[:200])


        def predict(text: str) -> str:
            if model is not None and tokenizer is not None and torch is not None:
                try:
                    device = next(model.parameters()).device
                    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    with torch.no_grad():
                        outputs = model(**inputs)
                        pred = int(torch.argmax(outputs.logits, dim=1).item())
                        if isinstance(labels, list) and 0 <= pred < len(labels):
                            return labels[pred]
                except Exception as e:
                    logger.warning("Model inference failed, falling back to rules: %s", e)

            q = (text or "").lower()
            for intent in data.get("intents", []):
                for p in intent.get("patterns", []):
                    try:
                        if p.lower() in q or q in p.lower():
                            return intent.get("tag")
                    except Exception:
                        continue

            if any(w in q for w in ["helmet", "ppe", "safety", "incident"]):
                return "safety"
            if any(w in q for w in ["excavator", "bulldozer", "equipment"]):
                return "equipment"
            if any(w in q for w in ["drill", "blasting", "process"]):
                return "process"
            if any(w in q for w in ["environment", "sustainable", "water"]):
                return "environment"
            if any(w in q for w in ["bye", "goodbye", "see you"]):
                return "goodbye"
            return "greeting"


        def get_response(tag: str, query: Optional[str] = None) -> Dict[str, Any]:
            resp = ""
            for intent in data.get("intents", []):
                if intent.get("tag") == tag:
                    resp = intent.get("responses", [""])[0]
                    break
            kb_snips = retrieve_kb(query or "") if query else []
            return {"tag": tag, "response": resp, "kb": kb_snips}


        if __name__ == "__main__":
            print("Mining AI Chatbot (type 'exit' to quit)")
            while True:
                msg = input("You: ")
                if msg.strip().lower() in ["exit", "quit"]:
                    break
                tag = predict(msg)
                out = get_response(tag, msg)
                print("Bot:", out.get("response"))
                if out.get("kb"):
                    print("KB snippets:")
                    for s in out.get("kb"):
                        print("-", s.get("title"), "->", (s.get("text") or "")[:200])
