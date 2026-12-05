import json
from pathlib import Path

# Пути к файлам базы знаний
DATA_DIR = Path(__file__).resolve().parent / "data"
GLOSSARY_PATH = DATA_DIR / "glossary.json"
NOTES_DIR = DATA_DIR / "notes"


# Поиск определения термина в глоссарии
def lookup_glossary(term: str) -> str:
    if not term.strip():
        return f"Термин {term} не найден в глоссарии."

    try:
        with open(GLOSSARY_PATH, "r", encoding="utf-8") as file:
            glossary = json.load(file)

        if not isinstance(glossary, dict):
            return "Некорректный формат глоссария."

        normalized_term = term.strip().lower().replace("-", "")

        for key, definition in glossary.items():
            normalized_key = key.strip().lower().replace("-", "")

            if normalized_key == normalized_term:
                return definition

        return f"Термин {term} не найден в глоссарии."

    except FileNotFoundError:
        return "Файл глоссария не найден."

    except json.JSONDecodeError:
        return "Ошибка формата JSON в глоссарии."


# Чтение заметки по указанной теме
def read_notes(topic: str) -> str:
    if not topic.strip():
        return "Тема не указана."

    topic_name = topic.strip().lower()

    # Поиск только среди файлов папки notes
    for file_path in NOTES_DIR.glob("*.txt"):
        if file_path.stem == topic_name:
            try:
                return file_path.read_text(encoding="utf-8")
            except FileNotFoundError:
                break

    return f"Заметок по теме {topic} не найдено."


# Описание инструментов для языковой модели
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_glossary",
            "description": "Ищет определение психологического термина в глоссарии.",
            "parameters": {
                "type": "object",
                "required": ["term"],
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Термин, например «эндо-психика»"
                    }
                }
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": "Читает тематическую заметку о личности.",
            "parameters": {
                "type": "object",
                "required": ["topic"],
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Название темы заметки",
                        "enum": [
                            "definition",
                            "structure",
                            "classification",
                            "development"
                        ]
                    }
                }
            }
        }
    }
]