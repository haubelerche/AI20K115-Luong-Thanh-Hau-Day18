"""Module 3: Reranking — Cross-encoder top-20 → top-3 + latency benchmark."""

import os, sys, time
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import RERANK_TOP_K


@dataclass
class RerankResult:
    text: str
    original_score: float
    rerank_score: float
    metadata: dict
    rank: int


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3"):
        self.model_name = model_name
        self._model = None

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
            except ImportError:
                # Fallback model simulation for environments without sentence_transformers
                class FallbackReranker:
                    def predict(self, pairs):
                        # Simple keyword overlap base scoring
                        return [float(len(set(q.lower().split()) & set(d.lower().split()))) for q, d in pairs]
                self._model = FallbackReranker()
        return self._model

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        """Rerank documents: top-20 → top-k."""
        if not documents:
            return []
            
        model = self._load_model()
        pairs = [(query, doc["text"]) for doc in documents]
        
        try:
            if hasattr(model, "compute_score"):
                scores = model.compute_score(pairs)
            else:
                scores = model.predict(pairs)
        except Exception:
             # Additional fail-safe
             scores = [0.0] * len(pairs)
            
        combined = [(float(score), doc) for score, doc in zip(scores, documents)]
        combined.sort(key=lambda x: x[0], reverse=True)
        
        results = []
        for i, (score, doc) in enumerate(combined[:top_k]):
            results.append(RerankResult(
                text=doc["text"],
                original_score=doc.get("score", 0.0),
                rerank_score=score,
                metadata=doc.get("metadata", {}),
                rank=i + 1
            ))
        return results


class FlashrankReranker:
    """Lightweight alternative (<5ms). Optional."""
    def __init__(self):
        self._model = None

    def rerank(self, query: str, documents: list[dict], top_k: int = RERANK_TOP_K) -> list[RerankResult]:
        try:
            from flashrank import Ranker, RerankRequest
            if self._model is None:
                self._model = Ranker()
            passages = [{"id": i, "text": d["text"]} for i, d in enumerate(documents)]
            req = RerankRequest(query=query, passages=passages)
            results = self._model.rerank(req)
            
            # Flashrank returns sorted list of dicts over multiple formats, extract carefully
            rerank_results = []
            for i, hit in enumerate(results[:top_k]):
                orig_idx = hit.get("id")
                doc = documents[orig_idx] if orig_idx is not None else documents[i]
                rerank_results.append(RerankResult(
                    text=hit.get("text", doc["text"]),
                    original_score=doc.get("score", 0.0),
                    rerank_score=hit.get("score", 0.0),
                    metadata=doc.get("metadata", {}),
                    rank=i + 1
                ))
            return rerank_results
        except ImportError:
            return []


def benchmark_reranker(reranker, query: str, documents: list[dict], n_runs: int = 5) -> dict:
    """Benchmark latency over n_runs."""
    times = []
    
    # Warmup
    reranker.rerank(query, documents)
    
    for _ in range(n_runs):
        start = time.perf_counter()
        reranker.rerank(query, documents)
        times.append((time.perf_counter() - start) * 1000)  # Convert to milliseconds
        
    avg_ms = sum(times) / max(len(times), 1)
    min_ms = min(times, default=0.0)
    max_ms = max(times, default=0.0)
    
    return {"avg_ms": avg_ms, "min_ms": min_ms, "max_ms": max_ms}


if __name__ == "__main__":
    query = "Nhân viên được nghỉ phép bao nhiêu ngày?"
    docs = [
        {"text": "Nhân viên được nghỉ 12 ngày/năm.", "score": 0.8, "metadata": {}},
        {"text": "Mật khẩu thay đổi mỗi 90 ngày.", "score": 0.7, "metadata": {}},
        {"text": "Thời gian thử việc là 60 ngày.", "score": 0.75, "metadata": {}},
    ]
    reranker = CrossEncoderReranker()
    for r in reranker.rerank(query, docs):
        print(f"[{r.rank}] {r.rerank_score:.4f} | {r.text}")
