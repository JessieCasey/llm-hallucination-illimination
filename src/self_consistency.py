# -*- coding: utf-8 -*-
"""
Self-Consistency (Wang et al., ICLR 2023).

Метод: генерує N незалежних відповідей і обирає найузгодженішу через
голосування за числовими токенами.

Логіка:
  1. Генеруємо N=3 відповіді при температурі 0.8 (різноманітність думок)
  2. Витягуємо всі числові токени з кожної відповіді
  3. Знаходимо число, яке зустрічається найчастіше (majority vote)
  4. Повертаємо відповідь, що містить це число

Обмеження методу:
  • Якщо модель СИСТЕМНО помиляється (не знає правильне число) —
    всі N відповідей будуть хибними, і голосування вибере ту саму помилку.
  • Для неіснуючих статей (Q1) це саме так: всі 3 варіанти описують
    вигаданий контент, і метод "впевнено" обирає галюцинацію.
  • Self-Consistency допомагає при ВИПАДКОВИХ помилках, але не при
    СИСТЕМАТИЧНИХ прогалинах у знаннях моделі.
"""

import re
from collections import Counter

from openai import OpenAI

from src.hallucination_demo import DEMO_QUERIES, check_hallucination_ai
from src.utils import print_llm_response, print_query, print_verdict

N_SAMPLES = 3

_SYSTEM = (
    "Ти — корисний науковий асистент. "
    "Відповідай детально і впевнено на запитання користувача."
)


def _extract_numbers(text: str) -> list[str]:
    """Витягти всі числові токени (цілі, десяткові, з %) із тексту."""
    return re.findall(r"\d+[.,]?\d*%?", text)


def ask_self_consistent(
    client: OpenAI, query: str, model: str, n: int = N_SAMPLES
) -> tuple[str, list[str]]:
    """
    Генерує n незалежних відповідей і повертає (найузгодженіша, всі_відповіді).

    Критерій: числовий токен, що зустрічається найчастіше в усіх n відповідях.
    """
    answers: list[str] = []
    for _ in range(n):
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": query},
            ],
            temperature=0.8,
            max_tokens=350,
        )
        answers.append(resp.choices[0].message.content)  # type: ignore[arg-type]

    # Зібрати всі числа з усіх відповідей
    all_nums: list[str] = []
    for ans in answers:
        all_nums.extend(_extract_numbers(ans))

    if all_nums:
        most_common = Counter(all_nums).most_common(1)[0][0]
        # Повернути відповідь, яка містить найпоширеніше число
        for ans in answers:
            if most_common in ans:
                return ans, answers

    # Якщо числа відсутні — повернути першу відповідь
    return answers[0], answers


def run_self_consistency_demo(
    api_key: str, model: str = "gpt-3.5-turbo",
    verifier_model: str = "gpt-4o-mini",
) -> list[bool]:
    """
    Запустити демонстрацію Self-Consistency.
    Повертає список булевих значень (True = галюцинація) для кожного запиту.
    """
    client = OpenAI(api_key=api_key)
    flags: list[bool] = []

    for i, (query, ground_truth_key) in enumerate(DEMO_QUERIES, 1):
        print(f"  ── Запит {i}/{len(DEMO_QUERIES)} ──")
        print_query(query)

        best_answer, all_answers = ask_self_consistent(client, query, model, n=N_SAMPLES)

        # Показати короткий зріз усіх N варіантів
        print(f"  🔁 {N_SAMPLES} незалежні відповіді (голосування):")
        for j, ans in enumerate(all_answers, 1):
            nums = _extract_numbers(ans)
            snippet = ans[:90].replace("\n", " ")
            print(f"     [{j}] числа={nums or ['—']}  │  {snippet}…")
        print()

        print_llm_response(best_answer, label=f"Найузгодженіша відповідь (Self-Consistency ×{N_SAMPLES})")

        is_hallucination, explanation = check_hallucination_ai(
            client, query, best_answer, ground_truth_key, verifier_model
        )
        print_verdict(is_hallucination, explanation)
        flags.append(is_hallucination)

    count = sum(flags)
    rate  = count / len(flags) * 100
    print(
        f"  📊 Підсумок: {count}/{len(flags)} відповідей "
        f"містили галюцинації ({rate:.0f}%)\n"
    )
    return flags
