"""Fold mid-conversation system messages into the user turn, for Anthropic clients.

Claude Code puts extra `role: "system"` entries inside `messages` (Anthropic's
mid-conversation system turns). LiteLLM translates /v1/messages to chat completions
for vLLM and passes them through as system messages after the first user turn, and
Qwen's chat template refuses those ("System message must be at the beginning").
Claude Code 2.1.3xx sends them before it learns the server cannot take them; newer
versions retry with them folded, older ones fail. This does the same fold on the
gateway: each such message becomes a <system-reminder> text block appended to the
user message it follows (or a user message of its own). /v1/chat/completions is
untouched.
"""

from litellm.integrations.custom_logger import CustomLogger


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text"
    )


def _blocks(content) -> list:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    return list(content or [])


def fold(messages: list) -> list:
    out: list = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "system":
            out.append(m)
            continue
        block = {"type": "text", "text": f"<system-reminder>\n{_text(m.get('content'))}\n</system-reminder>"}
        if out and isinstance(out[-1], dict) and out[-1].get("role") == "user":
            out[-1] = {**out[-1], "content": _blocks(out[-1].get("content")) + [block]}
        else:
            out.append({"role": "user", "content": [block]})
    return out


class FoldMidConversationSystem(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        if call_type in ("anthropic_messages", "aanthropic_messages"):
            msgs = data.get("messages")
            if isinstance(msgs, list) and any(
                isinstance(m, dict) and m.get("role") == "system" for m in msgs
            ):
                data["messages"] = fold(msgs)
        return data


proxy_handler_instance = FoldMidConversationSystem()
