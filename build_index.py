import json
import re
import numpy as np
from rag_core import DATA, embed


def split_text(text, size=600, overlap=120):
    if not 0 <= overlap < size:
        raise ValueError('Некорректное перекрытие')
    text = re.sub(r'\s+', ' ', text).strip()
    return [text[i:i+size] for i in range(0, len(text), size-overlap) if text[i:i+size].strip()]


def main():
    paths = [DATA / 'source.txt', *sorted((DATA / 'documents').glob('*.txt'))]
    if len(paths) < 2:
        raise RuntimeError('Нужны дополнительные документы: python fetch_sources.py')
    chunks = []
    for path in paths:
        for part in split_text(path.read_text(encoding='utf-8-sig')):
            chunks.append({'id': f'S{len(chunks)+1}', 'source': path.name, 'text': part})
    vectors = []
    for i, chunk in enumerate(chunks, 1):
        vectors.append(embed(chunk['text']))
        if i % 20 == 0 or i == len(chunks):
            print(f'{i}/{len(chunks)}')
    np.save(DATA / 'embeddings.npy', np.stack(vectors))
    (DATA / 'chunks.json').write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Индекс готов: {len(chunks)} фрагментов')


if __name__ == '__main__':
    main()
