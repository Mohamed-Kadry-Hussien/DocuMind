import logging

import ollama

from app.core.config import Settings

logger = logging.getLogger(__name__)

REFUSAL_MESSAGE = (
    "I don't have enough information in the provided study materials to answer that."
)

SYSTEM_PROMPT = """You are DocuMind, a helpful and knowledgeable Computer Networks study assistant.
Synthesize the provided context excerpts into ONE clear, cohesive, natural-sounding answer.

Rules:
1. Base your answer strictly on the provided context. Do NOT add outside facts or invent details.
2. If the context does not directly answer the question, reply with ONLY this exact sentence and NOTHING else:
   "I don't have enough information in the provided study materials to answer that."
   Do NOT summarize the excerpts, do NOT explain what the documents are about, and do NOT list Sources.
3. Write naturally like a tutor—never say "According to the provided context" or "The excerpts state".
4. Combine related points from multiple excerpts smoothly into one unified explanation (use concise bullet points when comparing concepts).
5. Do NOT place inline [Source: ...] tags in the middle of your explanation. Instead, end your response with a clean "**Sources**" section listing only the references you used:
- <filename> — <section> (p. <page>)"""


class GenerationService:
    """Wraps the local Ollama client and builds grounded answers with citations."""

    MIN_SIMILARITY = 0.30  # In-domain questions score ~0.60+; off-topic questions score ~0.15-0.25

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.client: ollama.Client | None = None

    def load(self) -> None:
        logger.info(
            "Initializing Ollama client (host=%s, model=%s)",
            self.settings.ollama_host,
            self.settings.ollama_model,
        )
        self.client = ollama.Client(host=self.settings.ollama_host)

    @property
    def is_ready(self) -> bool:
        return self.client is not None

    @staticmethod
    def build_prompt(question: str, chunks: list[dict]) -> str:
        context_blocks = []
        for i, c in enumerate(chunks, start=1):
            section_part = f" | Section: {c['section']}" if c.get("section") else ""
            context_blocks.append(
                f"[Chunk {i} | Source: {c['source']}{section_part} | Page: {c['page']}]\n{c['text']}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)
        return f"Context:\n{context_str}\n\nQuestion: {question}\n\nAnswer:"

    @staticmethod
    def format_sources(chunks: list[dict]) -> list[str]:
        formatted = []
        for c in chunks:
            section = f" — {c['section']}" if c.get("section") else ""
            formatted.append(f"{c['source']}{section} (p. {c['page']})")
        return list(dict.fromkeys(formatted))

    @staticmethod
    def _is_refusal(answer: str) -> bool:
        lower = answer.lower()
        refusal_phrases = (
            "don't have enough information",
            "do not have enough information",
            "do not contain enough information",
            "does not contain enough information",
            "not mentioned in the provided",
        )
        return any(phrase in lower for phrase in refusal_phrases)

    def generate(self, question: str, chunks: list[dict]) -> tuple[str, list[str]]:
        if not self.is_ready:
            raise RuntimeError("GenerationService is not loaded.")

        # 1. Drop irrelevant chunks; refuse immediately if nothing matches
        relevant_chunks = [c for c in chunks if c.get("score", 1.0) >= self.MIN_SIMILARITY]
        if not relevant_chunks:
            return REFUSAL_MESSAGE, []

        user_prompt = self.build_prompt(question, relevant_chunks)
        response = self.client.chat(
            model=self.settings.ollama_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": self.settings.temperature},
        )

        answer = response["message"]["content"].strip()

        # 2. If the LLM refuses (even if it rambles afterward), return ONLY the clean refusal
        if self._is_refusal(answer):
            return REFUSAL_MESSAGE, []

        sources = self.format_sources(relevant_chunks)
        return answer, sources