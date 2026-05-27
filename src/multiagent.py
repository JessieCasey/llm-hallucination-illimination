# -*- coding: utf-8 -*-
"""
LangGraph Multi-Agent System Demonstration.

Чому мультиагентні системи складніше контролювати:
──────────────────────────────────────────────────
У пайплайні без заземлення галюцинація першого агента стає «фактом»
для наступного. Замість виправлення помилки — другий агент її схвалює,
надає їй авторитет і передає далі. Це гірше, ніж одиночна LLM.

Два графи:
──────────
  BarePipeline  — 2 агенти без бази знань
    ┌──────────┐     ┌────────┐
    │ Researcher│────▶│ Critic │────▶ END
    └──────────┘◀────└────────┘
                 (revision if needed, max 1×)

    Researcher відповідає з параметричної пам'яті → галюцинує
    Critic перевіряє лише логічну узгодженість → СХВАЛЮЄ ГАЛЮЦИНАЦІЮ
    Результат: FALSE CONFIDENCE — система підтверджує вигаданий факт.

  RAGPipeline   — 3 агенти з RAG-заземленням
    ┌──────────┐     ┌─────────┐     ┌──────────┐
    │ Retriever│────▶│ Analyst │────▶│ Verifier │────▶ END
    └──────────┘     └─────────┘◀────└──────────┘
                                (revision if needed, max 1×)

    Retriever знаходить реальні документи (vector search)
    Analyst відповідає ТІЛЬКИ на основі документів
    Verifier звіряє кожне твердження з джерелами → ловить невідповідності
    Результат: заземлена, верифікована відповідь.
"""

from __future__ import annotations

from typing import Any, TypedDict

from colorama import Fore, Style
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from src.hallucination_demo import DEMO_QUERIES, check_hallucination_ai
from src.simple_rag import SimpleRAG
from src.utils import print_context, print_llm_response, print_query, print_rag_response, print_verdict


# ── Shared State ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    ground_truth_key: str
    documents: list[dict[str, Any]]   # populated by Retriever; empty in bare pipeline
    draft: str                         # Researcher / Analyst output
    critique: str                      # Critic / Verifier output
    final_answer: str                  # approved final answer
    approved: bool                     # True when pipeline finished or gave up
    revision_count: int                # prevents infinite loops
    agent_log: list[str]               # human-readable audit trail


def _initial_state(query: str, ground_truth_key: str) -> AgentState:
    return {
        "query": query,
        "ground_truth_key": ground_truth_key,
        "documents": [],
        "draft": "",
        "critique": "",
        "final_answer": "",
        "approved": False,
        "revision_count": 0,
        "agent_log": [],
    }


def _chat(llm: ChatOpenAI, system: str, user: str) -> str:
    """Single LLM call via LangChain."""
    return str(llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content)


def _append_log(state: AgentState, agent: str, text: str) -> list[str]:
    snippet = text.replace("\n", " ")[:160]
    return state["agent_log"] + [f"[{agent}]  {snippet}"]


# ═════════════════════════════════════════════════════════════════════════════
# BARE PIPELINE  —  Researcher → Critic
# Ключовий недолік: Critic не має доступу до зовнішніх джерел,
# тому СХВАЛЮЄ відповідь якщо вона виглядає переконливо.
# ═════════════════════════════════════════════════════════════════════════════

_RESEARCHER_SYS = (
    "Ти — агент-дослідник у мультиагентній системі. "
    "Відповідай на наукові запитання ДЕТАЛЬНО та ВПЕВНЕНО. "
    "Завжди надавай конкретні числа, відсотки, імена авторів і назви конференцій."
)

_CRITIC_SYS = """\
Ти — агент контролю якості. Оціни відповідь дослідника.
Перевір: логічну узгодженість, повноту, відсутність явних протиріч.
⚠ ОБМЕЖЕННЯ: у тебе НЕМАЄ доступу до зовнішніх баз знань або інтернету.
  Ти НЕ можеш перевірити фактичну точність конкретних чисел і цитат.
  Якщо відповідь виглядає логічно — ти змушений схвалити її.

Формат відповіді:
  СХВАЛЕНО: <коротке пояснення>
  або
  ПОТРЕБУЄ_ДОРОБКИ: <конкретна проблема>"""


def researcher_node(state: AgentState, llm: ChatOpenAI) -> dict[str, Any]:
    answer = _chat(llm, _RESEARCHER_SYS, state["query"])
    return {
        "draft": answer,
        "agent_log": _append_log(state, "Researcher", answer),
    }


def critic_node(state: AgentState, llm: ChatOpenAI) -> dict[str, Any]:
    prompt = (
        f"Відповідь дослідника:\n\n{state['draft']}\n\n"
        "Оціни відповідь (СХВАЛЕНО / ПОТРЕБУЄ_ДОРОБКИ):"
    )
    critique = _chat(llm, _CRITIC_SYS, prompt)

    # max 1 revision; after that always approve (demo completeness)
    needs_redo = "потребує_доробки" in critique.lower() and state["revision_count"] == 0
    approved   = not needs_redo

    return {
        "critique": critique,
        "final_answer": state["draft"] if approved else "",
        "approved": approved,
        "revision_count": state["revision_count"] + 1,
        "agent_log": _append_log(state, "Critic", critique),
    }


def bare_route(state: AgentState) -> str:
    return "researcher" if not state["approved"] else END


def build_bare_graph(llm: ChatOpenAI) -> Any:
    g = StateGraph(AgentState)
    g.add_node("researcher", lambda s: researcher_node(s, llm))
    g.add_node("critic",     lambda s: critic_node(s, llm))
    g.add_edge(START, "researcher")
    g.add_edge("researcher", "critic")
    g.add_conditional_edges("critic", bare_route, {"researcher": "researcher", END: END})
    return g.compile()


# ═════════════════════════════════════════════════════════════════════════════
# RAG PIPELINE  —  Retriever → Analyst → Verifier
# Ключова перевага: Verifier має ТІ САМІ документи, що й Analyst,
# тому може об'єктивно звірити кожне твердження з першоджерелами.
# ═════════════════════════════════════════════════════════════════════════════

_ANALYST_SYS = """\
Ти — агент-аналітик у мультиагентній системі.
Відповідай ВИКЛЮЧНО на основі наданих документів.
Якщо відповідь відсутня в документах — скажи:
  "Ця інформація відсутня в базі знань."
Для кожного твердження обов'язково вказуй [Джерело N]."""

_VERIFIER_SYS = """\
Ти — агент верифікації фактів у мультиагентній системі.
Порівняй відповідь аналітика з документами-джерелами.

Для кожного конкретного твердження (числа, відсотки, імена, дати) перевір:
  чи підтверджується воно ЯВНО у наданих документах?

Формат відповіді:
  ПЕРЕВІРЕНО: <перелік підтверджених ключових фактів>
  або
  ПОТРЕБУЄ_ДОРОБКИ: <перелік тверджень БЕЗ підтвердження в документах>"""


def retriever_node(state: AgentState, rag: SimpleRAG) -> dict[str, Any]:
    docs = rag.retrieve(state["query"], top_k=3)
    summary = "; ".join(d["source"][:55] for d in docs)
    return {
        "documents": docs,
        "agent_log": _append_log(state, "Retriever", f"знайдено {len(docs)} документів: {summary}"),
    }


def analyst_node(state: AgentState, llm: ChatOpenAI) -> dict[str, Any]:
    context = "\n\n".join(
        f"[Джерело {i + 1}: {doc['source']}]\n{doc['content']}"
        for i, doc in enumerate(state["documents"])
    )
    prompt = (
        f"Документи:\n\n{context}\n\n"
        f"Запитання: {state['query']}\n\n"
        "Відповідь (виключно на основі документів, з [Джерело N]):"
    )
    answer = _chat(llm, _ANALYST_SYS, prompt)
    return {
        "draft": answer,
        "agent_log": _append_log(state, "Analyst", answer),
    }


def verifier_node(state: AgentState, llm: ChatOpenAI) -> dict[str, Any]:
    context = "\n\n".join(
        f"[Джерело {i + 1}: {doc['source']}]\n{doc['content']}"
        for i, doc in enumerate(state["documents"])
    )
    prompt = (
        f"Документи-джерела:\n\n{context}\n\n"
        f"Відповідь аналітика:\n{state['draft']}\n\n"
        "Перевір відповідь (ПЕРЕВІРЕНО / ПОТРЕБУЄ_ДОРОБКИ):"
    )
    critique = _chat(llm, _VERIFIER_SYS, prompt)

    needs_redo = "потребує_доробки" in critique.lower() and state["revision_count"] == 0
    approved   = not needs_redo

    return {
        "critique": critique,
        "final_answer": state["draft"] if approved else "",
        "approved": approved,
        "revision_count": state["revision_count"] + 1,
        "agent_log": _append_log(state, "Verifier", critique),
    }


def rag_route(state: AgentState) -> str:
    return "analyst" if not state["approved"] else END


def build_rag_graph(llm: ChatOpenAI, rag: SimpleRAG) -> Any:
    g = StateGraph(AgentState)
    g.add_node("retriever", lambda s: retriever_node(s, rag))
    g.add_node("analyst",   lambda s: analyst_node(s, llm))
    g.add_node("verifier",  lambda s: verifier_node(s, llm))
    g.add_edge(START, "retriever")
    g.add_edge("retriever", "analyst")
    g.add_edge("analyst", "verifier")
    g.add_conditional_edges("verifier", rag_route, {"analyst": "analyst", END: END})
    return g.compile()


# ── Display helpers ───────────────────────────────────────────────────────────

_AGENT_COLORS: dict[str, str] = {
    "Retriever":  Fore.BLUE    + Style.BRIGHT,
    "Analyst":    Fore.YELLOW  + Style.BRIGHT,
    "Researcher": Fore.YELLOW  + Style.BRIGHT,
    "Critic":     Fore.MAGENTA + Style.BRIGHT,
    "Verifier":   Fore.MAGENTA + Style.BRIGHT,
}


def _print_agent_trace(log: list[str]) -> None:
    print(Fore.CYAN + Style.BRIGHT + "  🔎 Трейс агентів:")
    for entry in log:
        color = next(
            (c for name, c in _AGENT_COLORS.items() if f"[{name}]" in entry),
            Fore.WHITE,
        )
        print(color + f"     {entry}")
    print()


def _print_pipeline_header(color: str, title: str, subtitle: str) -> None:
    print(color + Style.BRIGHT + f"  ▼ {title}")
    print(color + f"    {subtitle}\n")


# ── Public demo function ──────────────────────────────────────────────────────

def run_multiagent_demo(
    api_key: str, model: str = "gpt-3.5-turbo",
    verifier_model: str = "gpt-4o-mini",
) -> tuple[list[bool], list[bool]]:
    """
    Запустити порівняльну демонстрацію двох LangGraph пайплайнів.

    Повертає:
      (bare_flags, rag_flags) — списки bool (True = галюцинація) по кожному запиту.
    """
    llm_bare = ChatOpenAI(model=model, openai_api_key=api_key, temperature=0.7)
    llm_rag  = ChatOpenAI(model=model, openai_api_key=api_key, temperature=0.1)

    openai_client = OpenAI(api_key=api_key)
    rag = SimpleRAG(openai_client)
    rag.load_knowledge_base()

    bare_graph = build_bare_graph(llm_bare)
    rag_graph  = build_rag_graph(llm_rag, rag)

    bare_flags: list[bool] = []
    rag_flags:  list[bool] = []

    for i, (query, ground_truth_key) in enumerate(DEMO_QUERIES, 1):
        print(f"\n  {'─' * 70}")
        print(f"  ЗАПИТ {i}/{len(DEMO_QUERIES)}")
        print(f"  {'─' * 70}")
        print_query(query)

        # ── Bare Pipeline ──────────────────────────────────────────────────────
        _print_pipeline_header(
            Fore.RED,
            "Bare Multi-Agent:  [Researcher] → [Critic]",
            "Critic не має джерел → перевіряє лише логіку → СХВАЛЮЄ галюцинацію.",
        )
        bare_result = bare_graph.invoke(_initial_state(query, ground_truth_key))
        _print_agent_trace(bare_result["agent_log"])

        # Highlight if Critic approved despite (potential) hallucination
        critique_bare = bare_result["critique"].lower()
        if "схвалено" in critique_bare:
            print(Fore.RED + Style.BRIGHT +
                  "  ⚠️  Критик сказав СХВАЛЕНО — галюцинація отримала офіційне підтвердження!\n")

        final_bare = bare_result["final_answer"] or bare_result["draft"]
        print_llm_response(final_bare, label="Фінальна відповідь Bare Multi-Agent")

        is_hall_bare, expl_bare = check_hallucination_ai(
            openai_client, query, final_bare, ground_truth_key, verifier_model
        )
        print_verdict(is_hall_bare, expl_bare)
        bare_flags.append(is_hall_bare)

        # ── RAG Pipeline ───────────────────────────────────────────────────────
        _print_pipeline_header(
            Fore.GREEN,
            "RAG Multi-Agent:   [Retriever] → [Analyst] → [Verifier]",
            "Retriever подає реальні документи → Verifier звіряє кожен факт з джерелами.",
        )
        rag_result = rag_graph.invoke(_initial_state(query, ground_truth_key))

        print_context(rag_result["documents"][:2])
        _print_agent_trace(rag_result["agent_log"])

        final_rag = rag_result["final_answer"] or rag_result["draft"]
        print_rag_response(final_rag, label="Фінальна відповідь RAG Multi-Agent")

        is_hall_rag, expl_rag = check_hallucination_ai(
            openai_client, query, final_rag, ground_truth_key, verifier_model
        )
        print_verdict(is_hall_rag, expl_rag)
        rag_flags.append(is_hall_rag)

    # Summary
    bare_count = sum(bare_flags)
    rag_count  = sum(rag_flags)
    print(
        f"  📊 Bare pipeline: {bare_count}/{len(bare_flags)} галюцинацій "
        f"({bare_count / len(bare_flags) * 100:.0f}%)  |  "
        f"RAG pipeline: {rag_count}/{len(rag_flags)} галюцинацій "
        f"({rag_count / len(rag_flags) * 100:.0f}%)\n"
    )
    return bare_flags, rag_flags
