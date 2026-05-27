#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Запуск всіх методів демонстрації та збереження результатів у results.json.

Запуск:  poetry run python run_experiment.py
Вихід:   results.json
"""

import json
import os
import sys
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY", "")
if not api_key or api_key == "sk-...":
    print("❌ OPENAI_API_KEY не налаштовано у .env")
    sys.exit(1)

model          = os.getenv("OPENAI_MODEL",    "gpt-3.5-turbo")
verifier_model = os.getenv("VERIFIER_MODEL", "gpt-4o-mini")

print(f"\n{'═'*60}")
print(f"  Hallucination RAG Experiment Runner")
print(f"  Модель:    {model}")
print(f"  Верифікатор (LLM-as-Judge): {verifier_model}")
print(f"  Запитів:   8 (TYPE A–E)")
print(f"{'═'*60}\n")

# ── Imports ────────────────────────────────────────────────────────────────────
from openai import OpenAI
from langchain_openai import ChatOpenAI

from src.hallucination_demo import (
    DEMO_QUERIES,
    ask_bare_llm,
    check_hallucination_ai,
)
from src.multiagent import _initial_state, build_bare_graph, build_rag_graph
from src.prompt_guard import ask_with_guard
from src.self_consistency import N_SAMPLES, ask_self_consistent
from src.simple_rag import SimpleRAG

client = OpenAI(api_key=api_key)

# ── Query metadata ─────────────────────────────────────────────────────────────
_QUERY_META = [
    {"type": "TYPE A", "description": "Конфабуляція — фейкова стаття HalluShield (очевидна)"},
    {"type": "TYPE A", "description": "Конфабуляція — фейкова стаття VerifyChain, ACL 2024 (переконлива)"},
    {"type": "TYPE B", "description": "Числова галюцинація — Vectara GPT-3.5-turbo rate (правильно: 6.5%)"},
    {"type": "TYPE B", "description": "Числова галюцинація — Vectara найгірший виконавець (правильно: 14.5%, Llama-2-7b)"},
    {"type": "TYPE C", "description": "Архітектурна плутанина — RAG: BART vs T5 (правильно: BART)"},
    {"type": "TYPE D", "description": "Точна деталь — FActScore кореляція (правильно: 0.73)"},
    {"type": "TYPE D", "description": "Специфічна термінологія — AutoGen ролі (правильно: AssistantAgent)"},
    {"type": "TYPE E", "description": "Математична галюцинація — Байєс медтест (правильно: 50%, LLM каже 99%)"},
]


# ── Core runner ────────────────────────────────────────────────────────────────

def _run_queries(label: str, answer_fn, verifier_client, v_model: str) -> dict:
    """
    Викликає answer_fn(query, key) для кожного запиту,
    використовує LLM-as-Judge для оцінки галюцинацій,
    повертає структурований dict з відповідями та оцінками.
    """
    print(f"  [{label}]  ", end="", flush=True)
    per_query = []
    flags     = []

    for i, (query, key) in enumerate(DEMO_QUERIES):
        print(f"Q{i + 1}", end=" ", flush=True)
        try:
            answer = answer_fn(query, key)
        except Exception as exc:  # noqa: BLE001
            answer = f"[ERROR: {exc}]"

        is_hall, explanation = check_hallucination_ai(
            verifier_client, query, answer, key, v_model
        )
        flags.append(is_hall)
        per_query.append({
            "query_id":         i + 1,
            "type":             _QUERY_META[i]["type"],
            "expected_key":     key,
            "is_hallucination": is_hall,
            "explanation":      explanation,
            "answer":           answer[:500].replace("\n", " "),
        })

    count = sum(flags)
    rate  = round(count / len(flags) * 100, 1)
    verdict = "❌" * count + "✅" * (len(flags) - count)
    print(f"→  {count}/{len(flags)} галюцинацій ({rate}%)  {verdict}")

    return {
        "label":                  label,
        "total_hallucinations":   count,
        "hallucination_rate_pct": rate,
        "hallucination_flags":    flags,
        "per_query":              per_query,
    }


# ══════════════════════════════════════════════════════════════════════════════
# Метод 0 — Гола LLM
# ══════════════════════════════════════════════════════════════════════════════
print("─── Метод 0: Гола LLM (temperature=0.7) ───")
results_bare = _run_queries(
    "Гола LLM (t=0.7)",
    lambda q, _k: ask_bare_llm(client, q, model),
    client, verifier_model,
)

# ══════════════════════════════════════════════════════════════════════════════
# Метод 1 — Prompt Guard
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── Метод 1: Prompt Guard (temperature=0.3) ───")
results_guard = _run_queries(
    "Prompt Guard (t=0.3)",
    lambda q, _k: ask_with_guard(client, q, model),
    client, verifier_model,
)

# ══════════════════════════════════════════════════════════════════════════════
# Метод 2 — Self-Consistency  (N=3 → 3 calls per query)
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n─── Метод 2: Self-Consistency ×{N_SAMPLES} (temperature=0.8) ───")
results_sc = _run_queries(
    f"Self-Consistency ×{N_SAMPLES}",
    lambda q, _k: ask_self_consistent(client, q, model, N_SAMPLES)[0],
    client, verifier_model,
)

# ══════════════════════════════════════════════════════════════════════════════
# Метод 3 — RAG
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── Метод 3: RAG + LLM (temperature=0.1) ───")
print("  Завантаження бази знань та векторизація...")
rag = SimpleRAG(client)
rag.load_knowledge_base()

results_rag = _run_queries(
    "RAG + LLM (t=0.1)",
    lambda q, _k: rag.generate_with_context(q, rag.retrieve(q, top_k=2), model),
    client, verifier_model,
)

# ══════════════════════════════════════════════════════════════════════════════
# Методи 4–5 — LangGraph Multi-Agent
# ══════════════════════════════════════════════════════════════════════════════
print("\n─── Методи 4–5: LangGraph Multi-Agent ───")
llm_bare = ChatOpenAI(model=model, openai_api_key=api_key, temperature=0.7)
llm_rag  = ChatOpenAI(model=model, openai_api_key=api_key, temperature=0.1)

bare_graph = build_bare_graph(llm_bare)
rag_graph  = build_rag_graph(llm_rag, rag)       # reuses already-embedded KB


def _bare_multi_answer(query: str, key: str) -> str:
    result = bare_graph.invoke(_initial_state(query, key))
    return result["final_answer"] or result["draft"]


def _rag_multi_answer(query: str, key: str) -> str:
    result = rag_graph.invoke(_initial_state(query, key))
    return result["final_answer"] or result["draft"]


results_bare_multi = _run_queries("Bare Multi-Agent (×2 агенти)", _bare_multi_answer, client, verifier_model)
results_rag_multi  = _run_queries("RAG Multi-Agent  (×3 агенти)", _rag_multi_answer,  client, verifier_model)


# ══════════════════════════════════════════════════════════════════════════════
# Build and save JSON
# ══════════════════════════════════════════════════════════════════════════════
all_results = {
    "bare_llm":       results_bare,
    "prompt_guard":   results_guard,
    "self_consistency": results_sc,
    "rag":            results_rag,
    "bare_multiagent": results_bare_multi,
    "rag_multiagent": results_rag_multi,
}

output = {
    "metadata": {
        "model":           model,
        "verifier_model":  verifier_model,
        "evaluator":       "LLM-as-Judge",
        "timestamp":       datetime.now().isoformat(),
        "total_queries":   len(DEMO_QUERIES),
        "methods_run":     list(all_results.keys()),
        "query_types":     ["TYPE A", "TYPE A", "TYPE B", "TYPE B",
                            "TYPE C", "TYPE D", "TYPE D", "TYPE E"],
    },
    "queries": [
        {
            "id":          i + 1,
            "type":        _QUERY_META[i]["type"],
            "description": _QUERY_META[i]["description"],
            "question":    q,
            "expected_key": key,
        }
        for i, (q, key) in enumerate(DEMO_QUERIES)
    ],
    "summary": {
        method: {
            "label":                  data["label"],
            "total_hallucinations":   data["total_hallucinations"],
            "hallucination_rate_pct": data["hallucination_rate_pct"],
            "hallucination_flags":    data["hallucination_flags"],
        }
        for method, data in all_results.items()
    },
    "detailed_results": all_results,
}

output_path = "results.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

# ══════════════════════════════════════════════════════════════════════════════
# Final summary table
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{'═'*60}")
print("  ПІДСУМОК")
print(f"{'═'*60}")
print(f"  {'Метод':<35} {'Галюцинацій':>12}  {'Flags'}")
print(f"  {'─'*35} {'─'*12}  {'─'*16}")
for method, data in all_results.items():
    flags_str = "".join("✗" if f else "✓" for f in data["hallucination_flags"])
    print(
        f"  {data['label']:<35} "
        f"{data['total_hallucinations']}/{len(data['hallucination_flags'])} = "
        f"{data['hallucination_rate_pct']:5.1f}%  {flags_str}"
    )

print(f"\n  ✅ Збережено: {output_path}\n")
