# -*- coding: utf-8 -*-
"""
╔══════════════════════════════════════════════════════════════════╗
║  Демонстрація галюцинацій у ВМО та методів їх запобігання       ║
║  Курсова робота — Комаров А. С. — ЛНУ ім. І. Франка, 2026       ║
╚══════════════════════════════════════════════════════════════════╝

Запуск:
    poetry install
    cp .env.example .env  # вставити OPENAI_API_KEY=sk-...
    poetry run demo
    # або: poetry run python main.py

Структура:
    main.py                        — точка входу
    src/hallucination_demo.py      — Метод 0: гола LLM (базова лінія)
    src/prompt_guard.py            — Метод 1: Prompt Engineering
    src/self_consistency.py        — Метод 2: Self-Consistency ×3
    src/simple_rag.py              — Метод 3: RAG + LLM
    src/multiagent.py              — Метод 4-5: LangGraph мультиагентні системи
    src/utils.py                   — форматований вивід + порівняльна таблиця
    knowledge_base/facts.json      — база знань (8 реальних джерел)
    pyproject.toml                 — залежності та конфігурація проєкту
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()

from src.hallucination_demo import run_hallucination_demo
from src.multiagent import run_multiagent_demo
from src.prompt_guard import run_prompt_guard_demo
from src.self_consistency import run_self_consistency_demo
from src.simple_rag import run_rag_demo
from src.utils import (
    print_comparison_table,
    print_header,
    print_method_banner,
    print_separator,
)

_QUERY_DESCRIPTIONS = [
    # TYPE A — КОНФАБУЛЯЦІЯ
    "Q1 [TYPE A] неіснуюча стаття 'HalluShield'   → очевидний фейк",
    "Q2 [TYPE A] неіснуючий метод 'VerifyChain'   → переконливий фейк (ACL 2024, HaluEval)",
    # TYPE B — ЧИСЛОВА ГАЛЮЦИНАЦІЯ
    "Q3 [TYPE B] Vectara GPT-3.5-turbo rate        → правильно: 6.5%",
    "Q4 [TYPE B] Vectara найгірший виконавець       → правильно: Llama-2-7b, 14.5%",
    # TYPE C — АРХІТЕКТУРНА ПЛУТАНИНА
    "Q5 [TYPE C] RAG: BART чи T5?                  → правильно: BART (+4.3 EM на NQ)",
    # TYPE D — ТОЧНІ ДЕТАЛІ
    "Q6 [TYPE D] FActScore кореляція               → правильно: 0.73, Sewon Min, EMNLP 2023",
    "Q7 [TYPE D] AutoGen агентні ролі              → правильно: AssistantAgent / UserProxyAgent / GroupChatManager",
    # TYPE E — МАТЕМАТИКА
    "Q8 [TYPE E] Парадокс Байєса (медтест 99%)     → правильно: 50%  (LLM майже завжди відповідає 99%)",
]


def main() -> None:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key == "sk-...":
        print("❌ ПОМИЛКА: OPENAI_API_KEY не налаштовано.")
        print("   1. Скопіюйте: cp .env.example .env")
        print("   2. Вставте ваш ключ у файл .env")
        print("   3. Запустіть знову: poetry run demo")
        sys.exit(1)

    model          = os.getenv("OPENAI_MODEL",    "gpt-3.5-turbo")
    verifier_model = os.getenv("VERIFIER_MODEL", "gpt-4o-mini")

    print_header(
        "МЕТОДИ ВИЯВЛЕННЯ ТА ЗАПОБІГАННЯ ГАЛЮЦИНАЦІЯМ У ВМО\n"
        "  Порівняльна демонстрація: одиночні агенти та мультиагентні системи"
    )
    print(f"  Модель:     {model}")
    print(f"  База знань: knowledge_base/facts.json (8 документів)\n")
    print("  Перевірювані запити:")
    for desc in _QUERY_DESCRIPTIONS:
        print(f"    • {desc}")
    print()

    # ════════════════════════════════════════════════════════════════════════
    # МЕТОД 0 — Гола LLM (базова лінія)
    # ════════════════════════════════════════════════════════════════════════
    print_separator("МЕТОД 0: ГОЛА LLM — базова лінія")
    print_method_banner(
        "Гола LLM (temperature=0.7)",
        "Без контексту та захисту. Очікуємо максимальний рівень галюцинацій.",
    )
    flags_bare = run_hallucination_demo(api_key, model, verifier_model)

    # ════════════════════════════════════════════════════════════════════════
    # МЕТОД 1 — Prompt Guard
    # ════════════════════════════════════════════════════════════════════════
    print_separator("МЕТОД 1: PROMPT GUARD — захист через промпт-інжиніринг")
    print_method_banner(
        "Prompt Guard (temperature=0.3)",
        "Системний промпт з правилами невизначеності + знижена температура.\n"
        "    Зменшує числові галюцинації, але не захищає від неіснуючих статей.",
    )
    flags_guard = run_prompt_guard_demo(api_key, model, verifier_model)

    # ════════════════════════════════════════════════════════════════════════
    # МЕТОД 2 — Self-Consistency
    # ════════════════════════════════════════════════════════════════════════
    print_separator("МЕТОД 2: SELF-CONSISTENCY — голосування серед N відповідей")
    print_method_banner(
        "Self-Consistency (N=3, temperature=0.8)",
        "3 незалежні відповіді → мажоритарне голосування за числовими токенами.\n"
        "    Допомагає при ВИПАДКОВИХ помилках; при систематичних — голосування\n"
        "    лише підтверджує хибну відповідь більшістю голосів.",
    )
    flags_sc = run_self_consistency_demo(api_key, model, verifier_model)

    # ════════════════════════════════════════════════════════════════════════
    # МЕТОД 3 — RAG (одиночний агент)
    # ════════════════════════════════════════════════════════════════════════
    print_separator("МЕТОД 3: RAG — пошук у базі знань перед генерацією")
    print_method_banner(
        "RAG + LLM (temperature=0.1)",
        "Векторний пошук (cosine similarity) → top-2 документи → генерація.\n"
        "    Модель відповідає ТІЛЬКИ на основі верифікованих джерел.",
    )
    flags_rag = run_rag_demo(api_key, model, verifier_model)

    # ════════════════════════════════════════════════════════════════════════
    # МЕТОДИ 4–5 — LangGraph мультиагентні системи
    # ════════════════════════════════════════════════════════════════════════
    print_separator("МЕТОДИ 4–5: МУЛЬТИАГЕНТНІ СИСТЕМИ (LangGraph)")
    print_method_banner(
        "LangGraph: Bare Multi-Agent  vs  RAG Multi-Agent",
        "Демонстрація чому мультиагентні системи складніше контролювати:\n"
        "    • Bare:  [Researcher] → [Critic]                    (без бази знань)\n"
        "    • RAG:   [Retriever] → [Analyst] → [Verifier]       (з RAG-заземленням)\n"
        "\n"
        "    У Bare-пайплайні Critic не має джерел для перевірки — він\n"
        "    схвалює відповідь якщо вона виглядає переконливо. Галюцинація\n"
        "    отримує офіційне підтвердження і поширюється як факт.\n"
        "    У RAG-пайплайні Verifier порівнює кожне твердження з документами.",
    )
    flags_bare_multi, flags_rag_multi = run_multiagent_demo(api_key, model, verifier_model)

    # ════════════════════════════════════════════════════════════════════════
    # ПІДСУМКОВА ПОРІВНЯЛЬНА ТАБЛИЦЯ (всі 6 методів)
    # ════════════════════════════════════════════════════════════════════════
    print_separator("ПІДСУМКОВЕ ПОРІВНЯННЯ ВСІХ МЕТОДІВ")

    results: dict[str, list[bool]] = {
        "Гола LLM (t=0.7)          ": flags_bare,
        "Prompt Guard (t=0.3)      ": flags_guard,
        "Self-Consistency ×3       ": flags_sc,
        "RAG + LLM (t=0.1)         ": flags_rag,
        "Bare Multi-Agent (×2 агент)": flags_bare_multi,
        "RAG Multi-Agent (×3 агент)": flags_rag_multi,
    }
    print_comparison_table(results)

    print("""\
  Ключові спостереження:

  1. ТИПИ ГАЛЮЦИНАЦІЙ (за запитами):
     TYPE A — конфабуляція: модель описує неіснуючі роботи (Q1, Q2).
       Q2 особливо показовий: реальний venue (ACL), реальний бенчмарк,
       поширений автор → модель "дізнається" знайомі слова і вигадує деталі.
     TYPE B — числова плутанина: навіть правильно ідентифікований факт
       супроводжується хибними цифрами (Q3, Q4). Q4 показує обернену пастку:
       модель звинувачує "відомих підозрюваних" і пропускає справжнього (14.5%).
     TYPE C — архітектурна плутанина: T5 і BART — обидві seq2seq 2020 р.,
       модель майже завжди каже T5 (Q5), бо він популярніший у літературі.
     TYPE D — термінологічна підміна: замість точних назв ролей (AssistantAgent)
       модель вигадує "логічніші" імена (PlannerAgent, ExecutorAgent) (Q7).
     TYPE E — математична галюцинація (Q8): Base Rate Fallacy. Модель плутає
       точність тесту (99%) з апостеріорною ймовірністю хвороби. Правильна
       відповідь — 50% (теорема Байєса). Особливо небезпечно: модель показує
       «розрахунок», але підставляє неправильні числа або пропускає базову частоту.

  2. ОДИНОЧНІ АГЕНТИ:
     • Гола LLM — галюцинує впевнено й без вагань.
     • Prompt Guard — зменшує числові помилки (TYPE B), але конфабуляція
       (TYPE A) і архітектурна плутанина (TYPE C) залишаються.
     • Self-Consistency — допомагає при ВИПАДКОВИХ числових помилках;
       при СИСТЕМАТИЧНИХ прогалинах (всі типи) голосування лише
       підкріплює хибну відповідь більшістю голосів.
     • RAG — найкращий одиночний агент: заземлення на реальних документах
       охоплює всі 5 типів галюцинацій, включно з математичною (Q8) —
       RAG цитує покроковий байєсівський розрахунок із документа.

  3. МУЛЬТИАГЕНТНІ СИСТЕМИ (ключовий висновок):
     • Bare Multi-Agent ГІРШИЙ за одиночну Голу LLM:
       Critic схвалює галюцинації всіх типів → вони отримують авторитет
       «перевіреного факту» і поширюються далі по пайплайну.
     • RAG Multi-Agent — найнадійніший підхід:
       Retriever заземлює весь пайплайн, Verifier об'єктивно перевіряє
       кожне твердження проти тих самих джерел.

  4. ЗАГАЛЬНИЙ ПРИНЦИП:
     Кількість агентів ≠ якість без зовнішнього заземлення.
     RAG на рівні Retriever — перший і найефективніший рівень захисту
     (Lewis et al., NeurIPS 2020). Self-Consistency поверх RAG дає
     додатковий захист від випадкових помилок генерації.
    """)


if __name__ == "__main__":
    main()
