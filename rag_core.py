import json
from pathlib import Path
import numpy as np
import requests

DATA = Path(__file__).resolve().parent / 'data'
MODEL = 'nomic-embed-text'


def embed(text, query=False):
    prefix = 'search_query: ' if query else 'search_document: '
    response = requests.post('http://localhost:11434/api/embed', json={'model': MODEL, 'input': prefix + text}, timeout=120)
    response.raise_for_status()
    vector = np.asarray(response.json()['embeddings'][0], dtype=np.float32)
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('Некорректный эмбеддинг')
    return vector / norm


def retrieve(question, top_k=3):
    if not question.strip():
        return []
    try:
        chunks = json.loads((DATA / 'chunks.json').read_text(encoding='utf-8'))
        vectors = np.load(DATA / 'embeddings.npy', allow_pickle=False)
    except FileNotFoundError as exc:
        raise RuntimeError('Сначала выполните python build_index.py') from exc
    query = embed(question, query=True)
    if vectors.shape != (len(chunks), len(query)):
        raise RuntimeError('Индекс несовместим. Повторите python build_index.py')
    scores = vectors @ query
    return [dict(chunks[i], score=float(scores[i])) for i in np.argsort(scores)[::-1][:top_k]]


def format_context(hits):
    return '\n\n'.join(f"[{h['id']}] {h['source']} (сходство {h['score']:.3f})\n{h['text']}" for h in hits)
