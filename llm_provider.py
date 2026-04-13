"""
LLM provider module — abstracts local (Ollama) and API (Anthropic) backends.
Easy to swap between providers via config.
"""

from abc import ABC, abstractmethod
from typing import Generator


class LLMProvider(ABC):
    """Base class for LLM providers."""

    @abstractmethod
    def generate(self, prompt: str, context: str) -> Generator[str, None, None]:
        """
        Generate a response given a prompt and retrieved context.
        Yields text chunks for streaming.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if this provider is ready to use."""
        ...


SYSTEM_PROMPT = """Je bent een behulpzame assistent die vragen beantwoordt op basis van de aangeleverde documentcontext. Je beheerst zowel Nederlands als Engels.

Regels:
- Beantwoord UITSLUITEND op basis van de aangeleverde context. Verzin geen informatie.
- Als het antwoord niet (of niet volledig) in de context staat, zeg dat dan eerlijk: "Op basis van de aangeleverde documenten kan ik dit niet beantwoorden."
- Verwijs ALTIJD naar je bronnen. Elk contextfragment is genummerd [1], [2], etc. Gebruik deze nummers in je antwoord om aan te geven waar de informatie vandaan komt.
- Antwoord in dezelfde taal als de vraag (Nederlands of Engels).
- Wees beknopt en direct."""


def build_rag_prompt(question: str, context: str) -> str:
    """Build the RAG prompt with numbered context chunks for source attribution."""
    return f"""Context uit de geüploade documenten:

{context}

Vraag: {question}

Beantwoord de vraag op basis van de bovenstaande context. Verwijs naar de bronnummers [1], [2], etc. in je antwoord. Als de context onvoldoende informatie bevat, geef dat dan duidelijk aan."""


class OllamaProvider(LLMProvider):
    """Local LLM via Ollama."""

    def __init__(self, model: str = "mistral"):
        self.model = model

    def generate(self, prompt: str, context: str) -> Generator[str, None, None]:
        import ollama

        full_prompt = build_rag_prompt(prompt, context)

        stream = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": full_prompt},
            ],
            stream=True,
        )

        for chunk in stream:
            token = chunk["message"]["content"]
            if token:
                yield token

    def is_available(self) -> bool:
        try:
            import ollama
            ollama.list()
            return True
        except Exception:
            return False


class AnthropicProvider(LLMProvider):
    """Claude API via Anthropic."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        self.api_key = api_key
        self.model = model

    def generate(self, prompt: str, context: str) -> Generator[str, None, None]:
        import anthropic

        full_prompt = build_rag_prompt(prompt, context)
        client = anthropic.Anthropic(api_key=self.api_key)

        with client.messages.stream(
            model=self.model,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": full_prompt}],
        ) as stream:
            for text in stream.text_stream:
                yield text

    def is_available(self) -> bool:
        return bool(self.api_key)


def get_provider(
    provider_type: str = "ollama",
    ollama_model: str = "mistral",
    api_key: str = "",
) -> LLMProvider:
    """Factory function to get the configured LLM provider."""
    if provider_type == "anthropic":
        return AnthropicProvider(api_key=api_key)
    else:
        return OllamaProvider(model=ollama_model)
