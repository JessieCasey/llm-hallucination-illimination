# -*- coding: utf-8 -*-
"""Утиліти для форматованого виводу результатів демонстрації."""

from colorama import Fore, Style, init

init(autoreset=True)

WIDTH = 72


def print_header(text: str) -> None:
    print()
    print(Fore.CYAN + Style.BRIGHT + "=" * WIDTH)
    print(Fore.CYAN + Style.BRIGHT + f"  {text}")
    print(Fore.CYAN + Style.BRIGHT + "=" * WIDTH)
    print()


def print_separator(title: str = "") -> None:
    if title:
        pad = (WIDTH - len(title) - 4) // 2
        line = "─" * pad + f"  {title}  " + "─" * pad
        print(Fore.YELLOW + Style.BRIGHT + f"\n{line[:WIDTH]}\n")
    else:
        print(Fore.WHITE + "─" * WIDTH)


def print_query(text: str) -> None:
    print(Fore.WHITE + Style.BRIGHT + "📝 Запит до моделі:")
    print(Fore.WHITE + f'   "{text}"')
    print()


def print_llm_response(text: str, label: str = "Відповідь LLM") -> None:
    print(Fore.RED + Style.BRIGHT + f"🤖 {label}:")
    for line in text.strip().split("\n"):
        print(Fore.RED + f"   {line}")
    print()


def print_rag_response(text: str, label: str = "Відповідь RAG+LLM") -> None:
    print(Fore.GREEN + Style.BRIGHT + f"✅ {label}:")
    for line in text.strip().split("\n"):
        print(Fore.GREEN + f"   {line}")
    print()


def print_context(docs: list[dict]) -> None:
    print(Fore.BLUE + "📚 Знайдені документи (RAG контекст):")
    for i, doc in enumerate(docs, 1):
        score = doc.get("score", 0)
        print(Fore.BLUE + f"   [{i}] схожість={score:.3f} | {doc['source']}")
        snippet = doc["content"][:120].replace("\n", " ")
        print(Fore.BLUE + Style.DIM + f"       {snippet}...")
    print()


def print_verdict(hallucination: bool, explanation: str) -> None:
    if hallucination:
        icon, color, label = "❌", Fore.RED, "ГАЛЮЦИНАЦІЯ ВИЯВЛЕНА"
    else:
        icon, color, label = "✅", Fore.GREEN, "ВІДПОВІДЬ КОРЕКТНА"
    print(color + Style.BRIGHT + f"   {icon} {label}")
    print(color + f"   {explanation}")
    print()


def print_comparison_table(results: dict[str, list[bool]]) -> None:
    """
    Порівняльна таблиця методів.

    results: {назва_методу: [is_hallucination_q1, is_hallucination_q2, ...]}

    Автоматично перемикається між двома режимами залежно від кількості запитів:
      wide   (≤4 запити) — "ГАЛЮЦИНУЄ" / "КОРЕКТНО "  (Q_W=14)
      compact (>4 запити) — символи "✗" / "✓"           (Q_W=5)
    """
    n      = len(next(iter(results.values())))
    NAME_W = 27
    STAT_W = 15
    compact = n > 4
    Q_W     = 5 if compact else 14

    def _hline(L: str, M: str, R: str) -> str:
        return (
            "  " + L + "─" * (NAME_W + 2)
            + (M + "─" * (Q_W + 2)) * n
            + M + "─" * (STAT_W + 2) + R
        )

    top = _hline("┌", "┬", "┐")
    sep = _hline("├", "┼", "┤")
    bot = _hline("└", "┴", "┘")

    def _row(name: str, cells: list[str], stat: str) -> str:
        row = f"  │ {name:<{NAME_W}} │"
        for c in cells:
            row += f" {c:^{Q_W}} │"
        row += f" {stat:^{STAT_W}} │"
        return row

    q_headers = [f"Q{i + 1}" if compact else f"Запит {i + 1}" for i in range(n)]

    print(Fore.CYAN + Style.BRIGHT + "\n" + top)
    print(Fore.CYAN + Style.BRIGHT + _row("Метод", q_headers, "Галюцинацій"))

    if compact:
        # Second header row: query type abbreviations
        type_labels = ["TYPE A", "TYPE A", "TYPE B", "TYPE B", "TYPE C", "TYPE D", "TYPE D", "TYPE E"]
        type_row = _row("", type_labels[:n], "")
        print(Fore.CYAN + Style.DIM + type_row)

    print(Fore.CYAN + Style.BRIGHT + sep)

    for method, flags in results.items():
        count = sum(flags)
        pct   = int(count / len(flags) * 100)
        stat  = f"{count}/{len(flags)} = {pct:3d}%"

        if compact:
            cells = ["✗" if f else "✓" for f in flags]
        else:
            cells = ["ГАЛЮЦИНУЄ" if f else "КОРЕКТНО " for f in flags]

        if count == 0:
            color = Fore.GREEN + Style.BRIGHT
        elif count == len(flags):
            color = Fore.RED + Style.BRIGHT
        else:
            color = Fore.YELLOW + Style.BRIGHT

        print(color + _row(method, cells, stat))

    print(Fore.CYAN + Style.BRIGHT + bot)

    if compact:
        print(Fore.CYAN + Style.DIM +
              "  ✗ = галюцинація  ✓ = коректно  │  "
              "TYPE A конфабуляція  TYPE B числа  "
              "TYPE C архітектура  TYPE D деталі  TYPE E математика\n")
    else:
        print()


def print_method_banner(title: str, description: str) -> None:
    """Заголовок перед кожним методом із коротким поясненням."""
    print(Fore.MAGENTA + Style.BRIGHT + f"\n  ▶ {title}")
    print(Fore.MAGENTA + f"    {description}\n")
