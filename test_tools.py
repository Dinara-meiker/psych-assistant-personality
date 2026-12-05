from tools import lookup_glossary, read_notes


# Проверка существующего термина
def test_lookup_existing_term():
    result = lookup_glossary("эндо-психика")
    assert result.startswith("Внутренняя сторона личности")


# Проверка несуществующего термина
def test_lookup_missing_term():
    result = lookup_glossary("несуществующий термин")
    assert "не найден" in result


# Проверка пустой строки
def test_lookup_empty_term():
    result = lookup_glossary("")
    assert "не найден" in result


# Проверка существующей заметки
def test_read_existing_notes():
    result = read_notes("structure")
    assert "Структура личности" in result
    assert "эндо-психика" in result.lower()


# Проверка несуществующей заметки
def test_read_missing_notes():
    result = read_notes("unknown")
    assert "не найдено" in result


# Запуск всех тестов
if __name__ == "__main__":
    test_lookup_existing_term()
    test_lookup_missing_term()
    test_lookup_empty_term()
    test_read_existing_notes()
    test_read_missing_notes()

    print("Все 5 тестов успешно пройдены.")