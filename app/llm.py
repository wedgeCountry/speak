from typing import Protocol

import httpx


class LLMClient(Protocol):
    async def complete(self, instructions: str, messages: list[dict]) -> str: ...


class ChatCompletionsLLM:
    """Minimal chat-completions-compatible LLM client (Ollama/OpenAI style).

    The current instructions are always sent as the system message so the
    caller (fdc) controls the companion's behavior through the
    `instructions` parameter of `WS /v1/chat`.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        timeout: float = 60.0,
    ):
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._client = client or httpx.AsyncClient(timeout=timeout)

    async def complete(self, instructions: str, messages: list[dict]) -> str:
        payload = {
            "model": self._model,
            "messages": [{"role": "system", "content": instructions}] + [dict(m) for m in messages],
        }
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        response = await self._client.post(
            f"{self._base_url}/chat/completions", json=payload, headers=headers
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"]


def create_llm_client(settings) -> ChatCompletionsLLM:
    return ChatCompletionsLLM(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
    )
