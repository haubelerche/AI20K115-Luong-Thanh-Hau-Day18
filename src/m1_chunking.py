"""
Module 1: Advanced Chunking Strategies
=======================================
Implement semantic, hierarchical, và structure-aware chunking.
So sánh với basic chunking (baseline) để thấy improvement.

Test: pytest tests/test_m1.py
"""

import os, sys, glob, re
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (DATA_DIR, HIERARCHICAL_PARENT_SIZE, HIERARCHICAL_CHILD_SIZE,
                    SEMANTIC_THRESHOLD)


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)
    parent_id: str | None = None


def load_documents(data_dir: str = DATA_DIR) -> list[dict]:
    """Load all markdown/text files from data/. (Đã implement sẵn)"""
    docs = []
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.md"))):
        with open(fp, encoding="utf-8") as f:
            docs.append({"text": f.read(), "metadata": {"source": os.path.basename(fp)}})
    return docs


# ─── Baseline: Basic Chunking (để so sánh) ──────────────


def chunk_basic(text: str, chunk_size: int = 500, metadata: dict | None = None) -> list[Chunk]:
    """
    Basic chunking: split theo paragraph (\\n\\n).
    Đây là baseline — KHÔNG phải mục tiêu của module này.
    (Đã implement sẵn)
    """
    metadata = metadata or {}
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for i, para in enumerate(paragraphs):
        if len(current) + len(para) > chunk_size and current:
            chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
            current = ""
        current += para + "\n\n"
    if current.strip():
        chunks.append(Chunk(text=current.strip(), metadata={**metadata, "chunk_index": len(chunks)}))
    return chunks


# ─── Strategy 1: Semantic Chunking ───────────────────────


def chunk_semantic(text: str, threshold: float = SEMANTIC_THRESHOLD,
                   metadata: dict | None = None) -> list[Chunk]:
    """
    Split text by sentence similarity — nhóm câu cùng chủ đề.
    Tốt hơn basic vì không cắt giữa ý.

    Args:
        text: Input text.
        threshold: Cosine similarity threshold. Dưới threshold → tách chunk mới.
        metadata: Metadata gắn vào mỗi chunk.

    Returns:
        List of Chunk objects grouped by semantic similarity.
    """
    metadata = metadata or {}
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n\n', text) if s.strip()]
    if not sentences:
        return []
        
    try:
        from sentence_transformers import SentenceTransformer
        from numpy import dot
        from numpy.linalg import norm
        import warnings
        import logging
        import os
        
        # Suppress long logs during test
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        model = SentenceTransformer("all-MiniLM-L6-v2")
        embeddings = model.encode(sentences)
        
        def cosine_sim(a, b):
            if norm(a) == 0 or norm(b) == 0: return 0.0
            return dot(a, b) / (norm(a) * norm(b))
            
        chunks = []
        current_group = [sentences[0]]
        for i in range(1, len(sentences)):
            sim = cosine_sim(embeddings[i-1], embeddings[i])
            if sim < threshold:
                chunks.append(Chunk(text=" ".join(current_group), metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"}))
                current_group = []
            current_group.append(sentences[i])
            
        if current_group:
            chunks.append(Chunk(text=" ".join(current_group), metadata={**metadata, "chunk_index": len(chunks), "strategy": "semantic"}))
        return chunks
    except ImportError:
        # Fallback behavior when library is missing
        return chunk_basic(text, chunk_size=500, metadata={**metadata, "strategy": "semantic_fallback"})


# ─── Strategy 2: Hierarchical Chunking ──────────────────


def chunk_hierarchical(text: str, parent_size: int = HIERARCHICAL_PARENT_SIZE,
                       child_size: int = HIERARCHICAL_CHILD_SIZE,
                       metadata: dict | None = None) -> tuple[list[Chunk], list[Chunk]]:
    """
    Parent-child hierarchy: retrieve child (precision) → return parent (context).
    Đây là default recommendation cho production RAG.

    Args:
        text: Input text.
        parent_size: Chars per parent chunk.
        child_size: Chars per child chunk.
        metadata: Metadata gắn vào mỗi chunk.

    Returns:
        (parents, children) — mỗi child có parent_id link đến parent.
    """
    metadata = metadata or {}
    parents_list = []
    children_list = []
    
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    current_parent_text = ""
    p_index = 0
    
    # 1. Split text into parents
    for para in paragraphs:
        if len(current_parent_text) + len(para) > parent_size and current_parent_text:
            pid = f"parent_{p_index}"
            parents_list.append(Chunk(text=current_parent_text.strip(), metadata={**metadata, "chunk_type": "parent", "parent_id": pid}))
            current_parent_text = ""
            p_index += 1
        current_parent_text += para + "\n\n"
        
    if current_parent_text.strip():
        pid = f"parent_{p_index}"
        parents_list.append(Chunk(text=current_parent_text.strip(), metadata={**metadata, "chunk_type": "parent", "parent_id": pid}))
        
    # 2. Split each parent into children
    for parent in parents_list:
        pid = parent.metadata["parent_id"]
        parent_text = parent.text
        
        # Simple slide window / child chunks per parent
        c_index = 0
        start = 0
        while start < len(parent_text):
            child_text = parent_text[start:start+child_size].strip()
            if child_text:
                children_list.append(Chunk(text=child_text, metadata={**metadata, "chunk_type": "child", "child_index": c_index}, parent_id=pid))
            start += child_size
            c_index += 1
            
    return parents_list, children_list


# ─── Strategy 3: Structure-Aware Chunking ────────────────


def chunk_structure_aware(text: str, metadata: dict | None = None) -> list[Chunk]:
    """
    Parse markdown headers → chunk theo logical structure.
    Giữ nguyên tables, code blocks, lists — không cắt giữa chừng.

    Args:
        text: Markdown text.
        metadata: Metadata gắn vào mỗi chunk.

    Returns:
        List of Chunk objects, mỗi chunk = 1 section (header + content).
    """
    metadata = metadata or {}
    
    # 1. Split by markdown headers
    sections = re.split(r'(^#{1,3}\s+.+$)', text, flags=re.MULTILINE)
    
    # 2. Pair headers with their content
    chunks = []
    current_header = ""
    current_content = ""
    
    for part in sections:
        if re.match(r'^#{1,3}\s+', part):
            if current_content.strip():
                chunks.append(Chunk(
                    text=(current_header + "\n" + current_content).strip() if current_header else current_content.strip(),
                    metadata={**metadata, "section": current_header.strip(), "strategy": "structure"}
                ))
            current_header = part.strip()
            current_content = ""
        else:
            current_content += part
            
    if current_content.strip() or current_header.strip():
        chunks.append(Chunk(
            text=(current_header + "\n" + current_content).strip() if current_header else current_content.strip(),
            metadata={**metadata, "section": current_header.strip(), "strategy": "structure"}
        ))
        
    return chunks


# ─── A/B Test: Compare All Strategies ────────────────────


def compare_strategies(documents: list[dict]) -> dict:
    """
    Run all strategies on documents and compare.

    Returns:
        {"basic": {...}, "semantic": {...}, "hierarchical": {...}, "structure": {...}}
    """
    results = {}
    basic_chunks, semantic_chunks, structure_chunks = [], [], []
    hierarchical_parents, hierarchical_children = [], []
    
    for doc in documents:
        text = doc["text"]
        metadata = doc["metadata"]
        
        basic_chunks.extend(chunk_basic(text, metadata=metadata))
        semantic_chunks.extend(chunk_semantic(text, metadata=metadata))
        p, c = chunk_hierarchical(text, metadata=metadata)
        hierarchical_parents.extend(p)
        hierarchical_children.extend(c)
        structure_chunks.extend(chunk_structure_aware(text, metadata=metadata))
        
    def get_stats(chunks, c2=None):
        if c2 is not None:
             avg_len = sum(len(c.text) for c in chunks) / max(len(chunks), 1)
             min_len = min((len(c.text) for c in c2), default=0)
             max_len = max((len(c.text) for c in chunks), default=0)
             return {"num_chunks": f"{len(chunks)}p/{len(c2)}c", "avg_length": int(avg_len), "min_length": min_len, "max_length": max_len}
             
        avg_len = sum(len(c.text) for c in chunks) / max(len(chunks), 1)
        min_len = min((len(c.text) for c in chunks), default=0)
        max_len = max((len(c.text) for c in chunks), default=0)
        return {"num_chunks": str(len(chunks)), "avg_length": int(avg_len), "min_length": min_len, "max_length": max_len}
        
    results["basic"] = get_stats(basic_chunks)
    results["semantic"] = get_stats(semantic_chunks)
    results["hierarchical"] = get_stats(hierarchical_parents, hierarchical_children)
    results["structure"] = get_stats(structure_chunks)
    
    print(f"\n{'Strategy':<15} | {'Chunks':<10} | {'Avg Len':<8} | {'Min':<6} | {'Max':<6}")
    print("-" * 55)
    for k, v in results.items():
        print(f"{k:<15} | {v['num_chunks']:<10} | {v['avg_length']:<8} | {v['min_length']:<6} | {v['max_length']:<6}")
        
    return results


if __name__ == "__main__":
    docs = load_documents()
    print(f"Loaded {len(docs)} documents")
    results = compare_strategies(docs)
    for name, stats in results.items():
        print(f"  {name}: {stats}")
