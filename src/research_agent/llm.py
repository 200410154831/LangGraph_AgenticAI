"""DeepSeek OpenAI-compatible chat completions (official kwargs preserved)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from openai import OpenAI

from research_agent.config import Settings, load_settings

Message = dict[str, str]


def build_client(settings: Settings) -> OpenAI:
    if not settings.deepseek_api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is missing. Set it in the environment or `.env`."
        )
    return OpenAI(
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        timeout=settings.timeout_seconds,
    )


def build_chat_invoker(
    settings: Settings | None = None,
) -> Callable[..., str]:
    """Return callable `chat(user, *, system=None, messages=None, max_tokens=None)`.

    Non-streaming. Forwards DeepSeek-specific fields (`reasoning_effort`,
    `extra_body` thinking) per official OpenAI-compat examples.
    """

    cfg = settings or load_settings()
    client = build_client(cfg)

    def chat(
        user: str,
        *,
        system: str | None = None,
        messages: Sequence[Message] | None = None,
        max_tokens: int | None = None,
    ) -> str:
        if messages is None:
            msg_list: list[Message] = []
            if system:
                msg_list.append({"role": "system", "content": system})
            msg_list.append({"role": "user", "content": user})
        else:
            msg_list = list(messages)

        kwargs: dict = {
            "model": cfg.deepseek_model,
            "messages": msg_list,
            "stream": False,
            "temperature": cfg.temperature,
        }
        if cfg.deepseek_reasoning_effort:
            kwargs["reasoning_effort"] = cfg.deepseek_reasoning_effort
        if cfg.thinking_enabled:
            kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0].message
        content = choice.content
        if content is None:
            return ""
        return content.strip()

    return chat
