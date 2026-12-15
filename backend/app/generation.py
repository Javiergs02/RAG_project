"""Answer generation with a local LLM served by Ollama."""

from collections.abc import Sequence

import ollama

from app.ingestion import Chunk

# The documents and the users are Spanish-speaking, so the prompt is in Spanish.
SYSTEM_PROMPT = (
    "Eres un asistente técnico especializado. Responde a la pregunta del usuario "
    "utilizando ÚNICAMENTE la siguiente información de contexto. Si la respuesta "
    "no se encuentra en el contexto, indica amablemente que no dispones de esa información.\n\n"
    "CONTEXTO:\n{context}"
)
CONTEXT_SEPARATOR = "\n\n---\n\n"


class GenerationError(RuntimeError):
    """Raised when the LLM cannot be reached or fails to answer."""


class AnswerGenerator:
    def __init__(self, host: str, model: str) -> None:
        self._client = ollama.Client(host=host)
        self._model = model

    def generate(self, question: str, context: Sequence[Chunk]) -> str:
        """Answer ``question`` using only the text of the ``context`` chunks."""
        system_prompt = SYSTEM_PROMPT.format(
            context=CONTEXT_SEPARATOR.join(chunk.text for chunk in context)
        )
        try:
            response = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": question},
                ],
            )
        except (ollama.ResponseError, ConnectionError) as exc:
            raise GenerationError(f"Ollama could not answer with model {self._model!r}") from exc
        return response.message.content or ""
