
import json
import re
import numpy as np

from rag_core import DATA, embed


# Разбиение текста на фрагменты
def split_text(text, size=600, overlap=120):
    if not 0 <= overlap < size:
        raise ValueError("Некорректное перекрытие")

    text = re.sub(r"\s+", " ", text).strip()

    return [
        text[i:i + size]
        for i in range(0, len(text), size - overlap)
        if text[i:i + size].strip()
    ]


def main():
    # Поиск всех текстовых документов
    paths = sorted(DATA.glob("*.txt"))

    chunks = []
    documents_count = 0

    for path in paths:
        text = path.read_text(encoding="utf-8-sig")

        if not text.strip():
            print(f"Пропущен пустой файл: {path.name}")
            continue

        parts = split_text(text)
        documents_count += 1

        print(f"{path.name}: {len(parts)} чанков")

        for part in parts:
            chunks.append({
                "id": f"S{len(chunks) + 1}",
                "source": path.name,
                "text": part
            })

    if documents_count < 2:
        raise RuntimeError(
            "Для построения индекса нужны минимум два документа."
        )

    # Создание эмбеддингов
    vectors = []

    for i, chunk in enumerate(chunks, 1):
        vectors.append(embed(chunk["text"]))

        if i % 20 == 0 or i == len(chunks):
            print(f"{i}/{len(chunks)}")

    # Сохранение индекса
    np.save(DATA / "embeddings.npy", np.stack(vectors))

    (DATA / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"Обработано документов: {documents_count}")
    print(f"Индекс готов: {len(chunks)} фрагментов")


if __name__ == "__main__":
    main()
