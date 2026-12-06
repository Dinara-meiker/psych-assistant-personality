
import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

from multi_agent_core import run_pipeline
from tools import GLOSSARY_PATH, NOTES_DIR


BASE_DIR = Path(__file__).resolve().parent
OLLAMA_URL = "http://localhost:11434"

SYSTEM_PROMPT = (
    "Ты учебный ассистент по психологии. "
    "Тема проекта — личность в теории А. Ф. Лазурского."
)

# Настройка страницы
st.set_page_config(
    page_title="Мультиагентный ассистент психолога",
    layout="wide"
)


# Загрузка глоссария с кешированием
@st.cache_data
def load_glossary():
    with open(GLOSSARY_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


# Получение списка установленных моделей
def get_models():
    fallback = ["qwen2.5:3b", "qwen2.5:7b"]

    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=5
        )
        response.raise_for_status()

        models = [
            item["name"]
            for item in response.json()["models"]
            if "embed" not in item["name"].lower()
        ]

        return models or fallback, True

    except requests.exceptions.RequestException:
        return fallback, False


# Отображение ошибок
def show_error(error):
    if isinstance(error, requests.exceptions.ConnectionError):
        st.error(
            "Ollama не запущена. "
            "Запустите приложение Ollama."
        )

    elif isinstance(error, requests.exceptions.HTTPError):
        if (
            error.response is not None
            and error.response.status_code == 404
        ):
            st.error(
                "Модель не найдена. "
                "Выполните команду: ollama pull qwen2.5:3b"
            )
        else:
            st.error(f"Ошибка HTTP: {error}")

    elif isinstance(error, requests.exceptions.Timeout):
        st.error("Превышено время ожидания ответа модели.")

    else:
        st.error(f"Ошибка: {error}")


# Отображение результата работы агентов
def show_result(result, show_steps, use_judge):
    if result.get("answer_steps") and result["answer_steps"][0]["step"] == 0:
        with st.expander("Источники RAG"):
            st.write(result["answer_steps"][0]["tool_calls"][0]["result"])
    col1, col2, col3 = st.columns(3)

    # Первая колонка — Ответчик
    with col1:
        st.subheader("1. Ответчик")
        st.write(result["answer"])

        if show_steps:
            with st.expander("🔧 Шаги"):
                for step in result["answer_steps"]:
                    st.markdown(f"**Шаг {step['step']}**")

                    for call in step["tool_calls"]:
                        st.write("Инструмент:", call["name"])
                        st.write("Аргументы:")
                        st.json(call["args"])
                        st.write("Результат:", call["result"])

                    if step["assistant_content"]:
                        st.write(step["assistant_content"])

    # Вторая колонка — Критик
    with col2:
        st.subheader("2. Критик")
        st.write(result["critique"])

    # Третья колонка — Корректор
    with col3:
        st.subheader("3. Корректор")
        st.write(result["final"])

    # Если Ответчик не справился, оценка не выводится
    if result["answer"].startswith("Ответчик не смог"):
        st.error(result["answer"])
        return

    # Отображение результата исправления
    if result["final"] != result["answer"]:
        st.success("Корректор улучшил ответ")
    else:
        st.info("Критик не нашёл проблем")

    # Отображение оценки Судьи
    if use_judge:
        score = result["judge"]["score"]
        reason = result["judge"]["reason"]

        st.metric("Оценка судьи", f"{score}/10")
        st.caption(reason)


# Инициализация истории сообщений
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]


# Проверка наличия файлов базы знаний
if not GLOSSARY_PATH.exists():
    st.warning("glossary.json не найден в data/")
else:
    try:
        glossary = load_glossary()
    except json.JSONDecodeError:
        st.warning("Ошибка формата JSON в глоссарии.")
    except OSError as error:
        st.warning(f"Ошибка чтения глоссария: {error}")

if not NOTES_DIR.exists():
    st.warning("Папка data/notes/ не найдена")


# Получение списка моделей
models, ollama_available = get_models()


# Боковая панель
with st.sidebar:
    st.header("⚙️ Настройки")

    model = st.selectbox(
        "Выбор модели",
        models
    )

    show_steps = st.checkbox(
        "Показывать шаги Ответчика",
        value=True
    )

    use_judge = st.checkbox(
        "Вызывать судью",
        value=True
    )

    if st.button("Очистить историю"):
        st.session_state.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]
        st.rerun()


# Основная область приложения
st.title("🧠 Мультиагентный ассистент психолога")
st.subheader("Личность")

st.caption(
    "⚠️ Ассистент не заменяет консультацию специалиста. "
    "Ответы носят информационный характер."
)

tab_chat, tab_evaluation = st.tabs(
    ["💬 Чат", "📊 Оценка"]
)


# Вкладка чата
with tab_chat:

    # Отображение истории сообщений
    for message in st.session_state.messages:

        if message["role"] == "system":
            continue

        with st.chat_message(message["role"]):

            if message["role"] == "user":
                st.write(message["content"])

            elif message["role"] == "assistant":
                if "result" in message:
                    show_result(
                        message["result"],
                        show_steps,
                        message["use_judge"]
                    )
                else:
                    st.write(message["content"])

    example_question = None

    # Пустое состояние чата
    if len(st.session_state.messages) == 1:
        st.write(
            "Здравствуйте! Задайте вопрос о личности "
            "в теории А. Ф. Лазурского."
        )

        examples = [
            "Что такое эндо-психика?",
            "Что такое экзо-психика?",
            "Какие психические уровни выделял Лазурский?",
            "Как окружающая среда влияет на развитие личности?"
        ]

        for example in examples:
            if st.button(example):
                example_question = example

    # Получение вопроса пользователя
    question = st.chat_input("Ваш вопрос:")

    if example_question:
        question = example_question

    # Игнорирование пустого ввода
    if question and question.strip():

        question = question.strip()

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            if not ollama_available:
                demo_answer = (
                    "Это демо-версия. "
                    "Полноценный ассистент работает локально, см. README."
                )

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": demo_answer
                })

                st.rerun()

            else:
                try:
                    with st.spinner("Агенты обрабатывают вопрос..."):
                        result = run_pipeline(
                            question,
                            model,
                            use_judge
                        )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["final"],
                        "result": result,
                        "use_judge": use_judge
                    })

                    st.rerun()

                except Exception as error:
                    show_error(error)


# Вкладка оценки
with tab_evaluation:

    if not ollama_available:
        st.info(
            "Оценка доступна только при локальном запуске. "
            "См. README."
        )

    else:
        questions_path = BASE_DIR / "test_questions.json"

        try:
            with open(
                questions_path,
                "r",
                encoding="utf-8"
            ) as file:
                test_questions = json.load(file)

        except FileNotFoundError:
            st.warning("Файл test_questions.json не найден.")
            test_questions = []

        except json.JSONDecodeError:
            st.error("Ошибка формата test_questions.json.")
            test_questions = []

        if test_questions and st.button("Прогнать все"):

            rows = []
            scores = []
            problems_count = 0

            try:
                with st.spinner("Выполняется оценка ответов..."):

                    for item in test_questions:

                        # Получаем вопрос из тестового файла
                        if isinstance(item, str):
                            test_question = item
                        else:
                            test_question = item["question"]

                        # При оценке Судья всегда включён
                        result = run_pipeline(
                            test_question,
                            model
                        )

                        failed = result["answer"].startswith(
                            "Ответчик не смог"
                        )

                        # Проверяем наличие ключевых слов в итоговом ответе
                        found = not failed and all(
                            keyword.lower() in result["final"].lower()
                            for keyword in item["expected_keywords"]
                        )

                        # Проверяем наличие замечаний Критика
                        critic_found = (
                            not failed
                            and bool(result["critique"].strip())
                            and result["critique"].strip().lower().rstrip(".")
                            != "проблем не найдено"
                        )

                        if critic_found:
                            problems_count += 1

                        score = result["judge"]["score"]
                        scores.append(score)

                        rows.append({
                            "Вопрос": test_question,
                            "Найден": "Да" if found else "Нет",
                            "Критик нашёл": "Да" if critic_found else "Нет",
                            "Корректор изменил": (
                                "Да" if result["changed"] else "Нет"
                            ),
                            "Оценка судьи": score
                        })

                # Таблица результатов
                dataframe = pd.DataFrame(rows)
                st.dataframe(dataframe, use_container_width=True)

                # Итоговые показатели
                avg = round(sum(scores) / len(scores), 2)
                pct = round(
                    problems_count / len(test_questions) * 100,
                    2
                )

                st.metric("Средняя оценка", f"{avg}/10")

                st.metric(
                    "Доля случаев, где Критик нашёл проблемы",
                    f"{pct}%"
                )

            except Exception as error:
                show_error(error)
