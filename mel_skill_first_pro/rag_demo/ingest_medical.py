import re
from pathlib import Path
from typing import List, Tuple

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "medical_knowledge.md"
VECTOR_STORE_PATH = Path(__file__).resolve().parent / "vector_store_medical.npz"


def load_knowledge(path: Path) -> List[str]:
    """加载并切分医疗科普知识文件。"""
    text = path.read_text(encoding="utf-8")
    raw_chunks = [block.strip() for block in text.split("\n\n") if block.strip()]

    chunks: List[str] = []
    buffer = ""
    max_len = 600

    for block in raw_chunks:
        candidate = (buffer + "\n\n" + block).strip() if buffer else block
        if len(candidate) <= max_len:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            buffer = block

    if buffer:
        chunks.append(buffer)

    return chunks


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def build_vocab_and_embeddings(texts: List[str]) -> Tuple[np.ndarray, List[str]]:
    vocab_set = set()
    tokenized_chunks: List[List[str]] = []
    for t in texts:
        tokens = tokenize(t)
        tokenized_chunks.append(tokens)
        vocab_set.update(tokens)

    vocab = sorted(vocab_set)
    vocab_index = {w: i for i, w in enumerate(vocab)}

    embeddings = np.zeros((len(texts), len(vocab)), dtype="float32")
    for row, tokens in enumerate(tokenized_chunks):
        for token in tokens:
            col = vocab_index.get(token)
            if col is not None:
                embeddings[row, col] += 1.0

    return embeddings, vocab


def build_vector_store() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Medical knowledge file not found: {DATA_PATH}")

    print(f"Loading medical knowledge from: {DATA_PATH}")
    chunks = load_knowledge(DATA_PATH)
    print(f"Loaded {len(chunks)} medical chunks.")

    embeddings, vocab = build_vocab_and_embeddings(chunks)

    VECTOR_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        VECTOR_STORE_PATH,
        embeddings=embeddings,
        texts=np.array(chunks, dtype=object),
        vocab=np.array(vocab, dtype=object),
    )

    print(f"Medical vector store saved to: {VECTOR_STORE_PATH}")
    print(f"Embeddings shape: {embeddings.shape}, vocab size: {len(vocab)}")


if __name__ == "__main__":
    build_vector_store()

