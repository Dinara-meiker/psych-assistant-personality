
from agents import (
    answer_agent,
    critic_agent,
    corrector_agent,
    judge_agent
)


# Последовательный запуск агентов
def run_pipeline(
    question: str,
    model: str,
    use_judge: bool = True
) -> dict:

    # Получаем первоначальный ответ
    answer_result = answer_agent(question, model)

    answer = answer_result["answer"]
    answer_steps = answer_result["steps"]

    # Если Ответчик не справился, остальные агенты не вызываются
    if answer.startswith("Ответчик не смог"):
        return {
            "question": question,
            "answer": answer,
            "answer_steps": answer_steps,
            "critique": "",
            "final": answer,
            "judge": {
                "score": 0,
                "reason": "Ответчик не смог сформировать ответ."
            },
            "changed": False
        }

    # Проверяем первоначальный ответ
    critique = critic_agent(question, answer, model)

    # Исправляем ответ с учётом замечаний Критика
    final_answer = corrector_agent(
        question, answer, critique, model
    )

    # Вызываем Судью, если он включён в настройках
    if use_judge:
        judge = judge_agent(
            question, answer, final_answer, model
        )
    else:
        judge = {
            "score": 0,
            "reason": "Судья отключён."
        }

    # Возвращаем результаты работы агентов
    return {
        "question": question,
        "answer": answer,
        "answer_steps": answer_steps,
        "critique": critique,
        "final": final_answer,
        "judge": judge,
        "changed": answer != final_answer
    }
