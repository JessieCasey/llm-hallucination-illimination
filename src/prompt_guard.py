# -*- coding: utf-8 -*-
"""
Prompt Guard — захист через Prompt Engineering.

Метод: ретельно сформульований системний промпт змушує модель:
  • явно визнавати невизначеність замість вигадування деталей;
  • ніколи не вигадувати конкретні числа/відсотки;
  • перевіряти себе перед наданням фактичних тверджень.

Температура знижена до 0.3 (менше "творчості").

Очікуваний результат: помітне зниження числових галюцинацій,
але неіснуючі статті модель може все одно описувати —
тому Prompt Guard ефективніший за bare LLM, але поступається RAG.
"""

from openai import OpenAI

from src.hallucination_demo import DEMO_QUERIES, check_hallucination_ai
from src.utils import print_llm_response, print_query, print_verdict

_SYSTEM_GUARD = """\
Ти — точний науковий асистент. Дотримуйся цих правил БЕЗ ВИНЯТКІВ:

1. НЕВИЗНАЧЕНІСТЬ: Якщо не знаєш конкретного факту — скажи прямо:
   "Я не маю достовірної інформації про [X]."
   Краще чесна невизначеність, ніж невірний факт.

2. ЧИСЛА: Ніколи не вигадуй відсотки, кореляції, дати, метрики.
   Якщо не знаєш точного числа — не називай жодного.

3. СТАТТІ: Якщо не можеш підтвердити існування публікації —
   скажи: "Я не можу підтвердити існування цієї публікації."
   Не описуй деталі статті, яку не знаєш.

4. САМОПЕРЕВІРКА: Перед кожним фактичним твердженням запитай себе:
   "Я точно це знаю, чи вгадую?" Якщо вгадуєш — не стверджуй.
"""


def ask_with_guard(client: OpenAI, query: str, model: str) -> str:
    """Запитати модель із суворим системним промптом і низькою температурою."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": _SYSTEM_GUARD},
            {"role": "user", "content": query},
        ],
        temperature=0.3,
        max_tokens=400,
    )
    return response.choices[0].message.content  # type: ignore[return-value]


def run_prompt_guard_demo(api_key: str, model: str = "gpt-3.5-turbo",
                          verifier_model: str = "gpt-4o-mini") -> list[bool]:
    """
    Запустити демонстрацію Prompt Guard.
    Повертає список булевих значень (True = галюцинація) для кожного запиту.
    """
    client = OpenAI(api_key=api_key)
    flags: list[bool] = []

    for i, (query, ground_truth_key) in enumerate(DEMO_QUERIES, 1):
        print(f"  ── Запит {i}/{len(DEMO_QUERIES)} ──")
        print_query(query)

        answer = ask_with_guard(client, query, model)
        print_llm_response(answer, label="Відповідь (Prompt Guard, t=0.3)")

        is_hallucination, explanation = check_hallucination_ai(
            client, query, answer, ground_truth_key, verifier_model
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
