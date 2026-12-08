
from pathlib import Path
from pypdf import PdfReader

DATA_DIR = Path(__file__).resolve().parent / "data"


# Извлечение текста из одного PDF
def parse_pdf(pdf_path):
    try:
        reader = PdfReader(pdf_path)

        # Проверка защиты документа
        if reader.is_encrypted:
            print(f"{pdf_path.name}: файл защищён паролем.")
            return False

        pages = []

        # Извлечение текста со всех страниц
        for number, page in enumerate(reader.pages, start=1):
            text = page.extract_text()

            if not text or not text.strip():
                print(
                    f"{pdf_path.name}: "
                    f"страница {number} не содержит текста."
                )
                continue

            pages.append(text.strip())

        # Проверка наличия извлечённого текста
        if not pages:
            print(f"{pdf_path.name}: текст не извлечён.")
            return False

        # Объединение страниц
        text = "\n\n".join(pages)

        # Сохранение текста рядом с PDF
        output_path = pdf_path.with_suffix(".txt")
        output_path.write_text(text, encoding="utf-8")

        print(f"\nДокумент: {pdf_path.name}")
        print(f"Всего страниц: {len(reader.pages)}")
        print(f"Страниц с текстом: {len(pages)}")
        print(f"Извлечено символов: {len(text)}")
        print(f"Результат: {output_path.name}\n")

        return True

    except FileNotFoundError:
        print(f"Файл {pdf_path.name} не найден.")
        return False

    except Exception as error:
        print(f"Ошибка обработки {pdf_path.name}: {error}")
        return False


# Обработка всех PDF в папке data
def main():
    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("В папке data не найдено PDF-файлов.")
        return

    successful = 0

    for pdf_path in pdf_files:
        if parse_pdf(pdf_path):
            successful += 1

    print(f"Успешно обработано: {successful} из {len(pdf_files)}")


if __name__ == "__main__":
    main()
