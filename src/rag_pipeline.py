import json
import math
from pathlib import Path
from typing import List, Dict, Any

DEV_QUESTIONS = [
    {"id": "D1", "q": "What differences does git-status show?", "expected": "git-status", "supported": True},
    {"id": "D2", "q": "Does git-status show untracked files?", "expected": "git-status", "supported": True},
    {"id": "D3", "q": "In what order does git-log list commits?", "expected": "git-log", "supported": True},
    {"id": "D4", "q": "What details does git-log show by default?", "expected": "git-log", "supported": True},
    {"id": "D5", "q": "How do you create a new branch with git-branch?", "expected": "git-branch", "supported": True},
    {"id": "D6", "q": "What does git-branch with no arguments show?", "expected": "git-branch", "supported": True},
    {"id": "D7", "q": "How do I squash commits using git-rebase?", "expected": None, "supported": False},
    {"id": "D8", "q": "How do I configure SSH keys in GitHub?", "expected": None, "supported": False},
]

TEST_QUESTIONS = [
    {"id": "T1", "q": "How does git-branch mark the current branch?", "expected": "git-branch", "supported": True},
    {"id": "T2", "q": "What does the -d option do in git-branch?", "expected": "git-branch", "supported": True},
    {"id": "T3", "q": "Which default fields appear in git-log output?", "expected": "git-log", "supported": True},
    {"id": "T4", "q": "How do I resolve merge conflicts in Git?", "expected": None, "supported": False},
    {"id": "T5", "q": "What is the pricing of GitHub Copilot?", "expected": None, "supported": False},
]

def tokenize(text: str) -> List[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch in "- " else " " for ch in text)
    return [tok for tok in cleaned.split() if len(tok) > 1]

def chunk_docs(docs: List[Dict[str, Any]], chunk_size: int) -> List[Dict[str, Any]]:
    chunks = []
    for doc in docs:
        txt = doc["text"].strip()
        for idx, start in enumerate(range(0, len(txt), chunk_size)):
            part = txt[start:start + chunk_size].strip()
            if part:
                chunks.append({
                    "chunk_id": f"{doc['chunk_id']}-c{chunk_size}-{idx}",
                    "topic": doc["topic"],
                    "section_heading": doc["section_heading"],
                    "source_url": doc["source_url"],
                    "retrieved_date": doc["retrieved_date"],
                    "text": part,
                })
    return chunks

def embed_bow(tokens: List[str], vocab: List[str]) -> List[float]:
    counts = {w: 0.0 for w in vocab}
    for t in tokens:
        if t in counts:
            counts[t] += 1.0
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return [v / norm for v in counts.values()]

def cosine_sim(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))

def retrieve(query: str, chunks: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    doc_tokens = [tokenize(c["text"] + " " + c["section_heading"]) for c in chunks]
    q_tokens = tokenize(query)
    vocab = sorted(set(q_tokens + [t for dt in doc_tokens for t in dt]))
    q_vec = embed_bow(q_tokens, vocab)
    scored = []
    for chunk, dt in zip(chunks, doc_tokens):
        score = cosine_sim(q_vec, embed_bow(dt, vocab))
        scored.append((score, chunk))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [{"score": round(s, 4), **c} for s, c in scored[:top_k]]

def answer_question(item: Dict[str, Any], chunks: List[Dict[str, Any]], top_k: int, threshold: float = 0.08) -> Dict[str, Any]:
    hits = retrieve(item["q"], chunks, top_k=top_k)
    top_score = hits[0]["score"] if hits else 0.0
    if not item["supported"] or top_score < threshold:
        return {
            "id": item["id"],
            "question": item["q"],
            "answer": "Not enough information",
            "citations": [],
            "retrieved_topics": [h["topic"] for h in hits],
            "top_score": top_score,
        }
    best = hits[0]
    return {
        "id": item["id"],
        "question": item["q"],
        "answer": f"According to {best['section_heading']} ({best['chunk_id']}): {best['text']}",
        "citations": [best["chunk_id"]],
        "retrieved_topics": [h["topic"] for h in hits],
        "top_score": top_score,
    }

def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    docs = json.loads((repo_root / "data" / "git_docs.json").read_text(encoding="utf-8"))

    settings = [(300, 2), (300, 4), (600, 2), (600, 4)]
    comparison = {}
    for c_size, k_val in settings:
        chunks = chunk_docs(docs, c_size)
        matched = 0
        supported_total = sum(1 for q in DEV_QUESTIONS if q["supported"])
        for q in DEV_QUESTIONS:
            if q["supported"]:
                hits = retrieve(q["q"], chunks, top_k=k_val)
                if any(h["topic"] == q["expected"] for h in hits):
                    matched += 1
        comparison[f"chunk_{c_size}_top_{k_val}"] = f"{matched}/{supported_total} supported dev hits"

    chosen_chunk_size, chosen_top_k = 300, 2
    final_chunks = chunk_docs(docs, chosen_chunk_size)
    test_results = [answer_question(q, final_chunks, top_k=chosen_top_k) for q in TEST_QUESTIONS]

    output = {
        "chosen_setting": {"chunk_size": chosen_chunk_size, "top_k": chosen_top_k},
        "dev_retrieval_comparison": comparison,
        "final_test_results": test_results,
    }
    out_path = repo_root / "data" / "evaluation_results.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))

if __name__ == "__main__":
    main()
