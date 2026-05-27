# -*- coding: utf-8 -*-
"""
Мінімальна реалізація Retrieval-Augmented Generation (RAG).

Архітектура:
  1. Завантаження документів із knowledge_base/facts.json
  2. Векторизація через OpenAI Embeddings (text-embedding-3-small)
  3. Пошук top-k документів (косинусна подібність)
  4. Генерація відповіді з контекстом
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
from openai import OpenAI

from src.utils import print_context, print_query, print_rag_response, print_verdict

KB_PATH = Path(__file__).parent.parent / "knowledge_base" / "facts.json"
EMBED_MODEL = "text-embedding-3-small"

Document = dict[str, Any]


class SimpleRAG:
    """Проста реалізація RAG з in-memory векторним сховищем."""

    def __init__(self, client: OpenAI) -> None:
        self.client = client
        self.documents: list[Document] = []
        self.embeddings: np.ndarray | None = None

    def load_knowledge_base(self) -> None:
        """Завантажити документи та побудувати векторний індекс."""
        with KB_PATH.open(encoding="utf-8") as f:
            self.documents = json.load(f)

        print(f"   📂 Завантажено {len(self.documents)} документів у базу знань")
        print("   🔄 Векторизація документів через OpenAI Embeddings...")

        texts = [doc["content"] for doc in self.documents]
        response = self.client.embeddings.create(model=EMBED_MODEL, input=texts)
        self.embeddings = np.array([e.embedding for e in response.data])
        print(f"   ✓ Вектори розміром {self.embeddings.shape} побудовано\n")

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Косинусна подібність між вектором a і матрицею b."""
        a_norm = a / (np.linalg.norm(a) + 1e-10)
        b_norm = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-10)
        return b_norm @ a_norm

    def retrieve(self, query: str, top_k: int = 3) -> list[Document]:
        """Знайти top_k найбільш релевантних документів для запиту."""
        if self.embeddings is None:
            raise RuntimeError("Knowledge base not loaded — call load_knowledge_base() first.")

        response = self.client.embeddings.create(model=EMBED_MODEL, input=[query])
        query_vec = np.array(response.data[0].embedding)

        scores = self._cosine_similarity(query_vec, self.embeddings)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[Document] = []
        for idx in top_indices:
            doc = dict(self.documents[idx])
            doc["score"] = float(scores[idx])
            results.append(doc)

        return results

    def generate_with_context(
        self, query: str, context_docs: list[Document], model: str
    ) -> str:
        """Генерувати відповідь із RAG-контекстом."""
        context_text = "\n\n".join(
            f"[Джерело {i + 1}: {doc['source']}]\n{doc['content']}"
            for i, doc in enumerate(context_docs)
        )

        system_prompt = (
            "Ти — науковий асистент. Відповідай ТІЛЬКИ на основі наданого контексту. "
            "Якщо відповідь не міститься в контексті — чітко скажи: "
            "'Ця інформація відсутня в моїй базі знань.' "
            "Не вигадуй факти. Вказуй джерело для кожного твердження."
        )

        user_prompt = (
            f"Контекст із бази знань:\n\n{context_text}\n\n"
            f"Запитання: {query}\n\n"
            "Дай точну відповідь, спираючись виключно на контекст вище."
        )

        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,  # низька температура = менше галюцинацій
            max_tokens=500,
        )
        return response.choices[0].message.content  # type: ignore[return-value]


def run_rag_demo(api_key: str, model: str = "gpt-3.5-turbo",
                 verifier_model: str = "gpt-4o-mini") -> list[bool]:
    """
    Запустити демонстрацію RAG для тих самих запитів, що й у hallucination_demo.
    Повертає список булевих значень (True = галюцинація) для кожного запиту.
    """
    from src.hallucination_demo import DEMO_QUERIES, check_hallucination_ai

    client = OpenAI(api_key=api_key)
    rag = SimpleRAG(client)
    rag.load_knowledge_base()
    flags: list[bool] = []

    for i, (query, ground_truth_key) in enumerate(DEMO_QUERIES, 1):
        print(f"  ── Запит {i}/{len(DEMO_QUERIES)} ──")
        print_query(query)

        docs = rag.retrieve(query, top_k=2)
        print_context(docs)

        answer = rag.generate_with_context(query, docs, model)
        print_rag_response(answer)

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
