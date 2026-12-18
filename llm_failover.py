"""2-API LLM router with automatic Gemini <-> Groq failover, streaming, vision, and tool calling."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from google import genai
from google.genai import types as genai_types
from groq import Groq

from actions import TOOL_SPECS, ActionRegistry
from config import SYSTEM_PROMPT, ProviderName, Settings
from screen_capture import ScreenCaptureResult

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 3
# Don't split on numbered list markers like "1. " or "2. "; support Arabic "؟"
SENTENCE_SPLIT_RE = re.compile(r"(?<!\b\d)(?<=[.!?؟])\s+|\n+")


@dataclass
class LLMResponse:
    text: str
    provider: ProviderName
    model: str
    failed_over: bool = False
    tool_calls_executed: list[str] = field(default_factory=list)


class SentenceBuffer:
    """Accumulates streamed tokens and flushes complete, speakable sentences to TTS."""

    def __init__(self, on_sentence: Callable[[str], None] | None) -> None:
        self._on_sentence = on_sentence
        self._buf = ""

    def push(self, token: str) -> None:
        if not token:
            return
        self._buf += token
        if not self._on_sentence:
            return
        parts = SENTENCE_SPLIT_RE.split(self._buf)
        if len(parts) > 1:
            carry = ""
            for sentence in parts[:-1]:
                s = (carry + " " + sentence).strip() if carry else sentence.strip()
                if len(s) >= 12:
                    self._on_sentence(s)
                    carry = ""
                else:
                    carry = s
            self._buf = (carry + " " + parts[-1]).strip() if carry else parts[-1]

    def flush(self) -> None:
        if self._on_sentence and self._buf.strip():
            self._on_sentence(self._buf.strip())
        self._buf = ""


def _json_type_to_gemini_type(type_name: str) -> genai_types.Type:
    mapping = {
        "object": genai_types.Type.OBJECT,
        "string": genai_types.Type.STRING,
        "integer": genai_types.Type.INTEGER,
        "number": genai_types.Type.NUMBER,
        "boolean": genai_types.Type.BOOLEAN,
        "array": genai_types.Type.ARRAY,
    }
    return mapping.get(type_name.lower(), genai_types.Type.STRING)


def _build_gemini_tools() -> list[genai_types.Tool]:
    declarations: list[genai_types.FunctionDeclaration] = []
    for spec in TOOL_SPECS:
        params = spec["parameters"]
        properties: dict[str, genai_types.Schema] = {}
        for prop_name, prop_def in params.get("properties", {}).items():
            properties[prop_name] = genai_types.Schema(
                type=_json_type_to_gemini_type(prop_def["type"]),
                description=prop_def.get("description", ""),
            )
        schema = genai_types.Schema(
            type=genai_types.Type.OBJECT,
            properties=properties,
            required=params.get("required", []),
        )
        declarations.append(
            genai_types.FunctionDeclaration(
                name=spec["name"],
                description=spec["description"],
                parameters=schema,
            )
        )
    return [genai_types.Tool(function_declarations=declarations)]


def _build_groq_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": spec["name"],
                "description": spec["description"],
                "parameters": spec["parameters"],
            },
        }
        for spec in TOOL_SPECS
    ]


class FailoverLLMClient:
    """Manages conversation state, streaming, and seamless failover between Groq and Gemini."""

    def __init__(self, settings: Settings, actions: ActionRegistry) -> None:
        self.settings = settings
        self.actions = actions
        self.history: list[dict[str, str]] = []

        self._gemini_client: genai.Client | None = (
            genai.Client(
                api_key=settings.gemini_api_key,
                http_options=genai_types.HttpOptions(timeout=int(settings.llm_timeout_seconds * 1000)),
            )
            if settings.gemini_api_key
            else None
        )
        self._groq_client: Groq | None = (
            Groq(
                api_key=settings.groq_api_key,
                timeout=settings.llm_timeout_seconds,
                max_retries=1,
            )
            if settings.groq_api_key
            else None
        )

        self._gemini_tools = _build_gemini_tools()
        self._groq_tools = _build_groq_tools()

    def clear_history(self) -> None:
        self.history.clear()

    def _append_history(self, user_text: str, assistant_text: str) -> None:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})
        max_messages = self.settings.max_history_turns * 2
        if len(self.history) > max_messages:
            self.history = self.history[-max_messages:]

    def generate(
        self,
        user_text: str,
        screenshot: ScreenCaptureResult | None = None,
        on_sentence: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        providers = self.settings.provider_order()
        errors: list[str] = []

        for idx, provider in enumerate(providers):
            emitted_any = False

            def _guarded_sentence(s: str) -> None:
                nonlocal emitted_any
                emitted_any = True
                if on_sentence:
                    on_sentence(s)

            try:
                if provider == "gemini":
                    response = self._call_gemini_stream(user_text, screenshot, _guarded_sentence)
                else:
                    response = self._call_groq_stream(user_text, screenshot, _guarded_sentence)

                response.failed_over = idx > 0
                self._append_history(user_text, response.text)
                logger.info(
                    "LLM answered | provider=%s | model=%s | failover=%s | tools=%s",
                    response.provider,
                    response.model,
                    response.failed_over,
                    response.tool_calls_executed or "none",
                )
                return response

            except Exception as exc:
                err_summary = f"{provider} failed ({type(exc).__name__}: {exc})"
                errors.append(err_summary)
                if idx + 1 < len(providers) and not emitted_any:
                    logger.warning("%s -> failing over to %s", err_summary, providers[idx + 1])
                else:
                    logger.error("%s -> cannot failover", err_summary)
                    if emitted_any:
                        break

        raise RuntimeError("All configured LLM providers failed: " + " | ".join(errors))

    def _call_gemini_stream(
        self,
        user_text: str,
        screenshot: ScreenCaptureResult | None,
        on_sentence: Callable[[str], None] | None,
    ) -> LLMResponse:
        if self._gemini_client is None:
            raise RuntimeError("Gemini client is not initialized.")

        contents: list[genai_types.Content] = []
        for msg in self.history:
            role = "user" if msg["role"] == "user" else "model"
            contents.append(
                genai_types.Content(role=role, parts=[genai_types.Part.from_text(text=msg["content"])])
            )

        current_parts: list[genai_types.Part] = [genai_types.Part.from_text(text=user_text)]
        if screenshot is not None:
            current_parts.append(
                genai_types.Part.from_bytes(data=screenshot.jpeg_bytes, mime_type="image/jpeg")
            )
        contents.append(genai_types.Content(role="user", parts=current_parts))

        config = genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=self._gemini_tools,
            temperature=0.4,
            max_output_tokens=400,
            thinking_config=genai_types.ThinkingConfig(thinking_budget=0),
        )

        executed_tools: list[str] = []
        model_id = self.settings.gemini_model

        for _ in range(MAX_TOOL_ROUNDS + 1):
            sentence_buf = SentenceBuffer(on_sentence)
            full_text_parts: list[str] = []
            function_calls: list[Any] = []
            model_content_parts: list[genai_types.Part] = []

            stream = self._gemini_client.models.generate_content_stream(
                model=model_id,
                contents=contents,
                config=config,
            )

            for chunk in stream:
                chunk_fcs = getattr(chunk, "function_calls", None) or []
                if chunk_fcs:
                    function_calls.extend(chunk_fcs)
                    if chunk.candidates and chunk.candidates[0].content and chunk.candidates[0].content.parts:
                        model_content_parts.extend(chunk.candidates[0].content.parts)
                    continue

                piece = getattr(chunk, "text", None) or ""
                if piece:
                    full_text_parts.append(piece)
                    sentence_buf.push(piece)

            if not function_calls:
                sentence_buf.flush()
                text = "".join(full_text_parts).strip() or ("Done." if executed_tools else "Empty response.")
                return LLMResponse(
                    text=text,
                    provider="gemini",
                    model=model_id,
                    tool_calls_executed=executed_tools,
                )

            if model_content_parts:
                contents.append(genai_types.Content(role="model", parts=model_content_parts))

            tool_response_parts: list[genai_types.Part] = []
            for fc in function_calls:
                fc_name = fc.name or ""
                fc_args = dict(fc.args) if fc.args else {}
                tool_output = self.actions.execute(fc_name, fc_args)
                executed_tools.append(fc_name)
                tool_response_parts.append(
                    genai_types.Part.from_function_response(name=fc_name, response=tool_output)
                )
            contents.append(genai_types.Content(role="user", parts=tool_response_parts))

        return LLMResponse(
            text="I completed the requested actions.",
            provider="gemini",
            model=model_id,
            tool_calls_executed=executed_tools,
        )

    def _call_groq_stream(
        self,
        user_text: str,
        screenshot: ScreenCaptureResult | None,
        on_sentence: Callable[[str], None] | None,
    ) -> LLMResponse:
        if self._groq_client is None:
            raise RuntimeError("Groq client is not initialized.")

        model_id = (
            self.settings.groq_vision_model
            if screenshot is not None
            else self.settings.groq_text_model
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        for msg in self.history:
            messages.append({"role": msg["role"], "content": msg["content"]})

        if screenshot is not None:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{screenshot.base64_str}"},
                        },
                    ],
                }
            )
        else:
            messages.append({"role": "user", "content": user_text})

        executed_tools: list[str] = []
        use_tools = True

        for _ in range(MAX_TOOL_ROUNDS + 1):
            kwargs: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": 0.4,
                "max_tokens": 400,
                "stream": True,
            }
            if use_tools:
                kwargs["tools"] = self._groq_tools
                kwargs["tool_choice"] = "auto"

            try:
                stream = self._groq_client.chat.completions.create(**kwargs)
            except Exception as exc:
                if use_tools and screenshot is not None and "tool" in str(exc).lower():
                    logger.warning("Groq vision model rejected tool schema; retrying without tools.")
                    use_tools = False
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    stream = self._groq_client.chat.completions.create(**kwargs)
                else:
                    raise

            sentence_buf = SentenceBuffer(on_sentence)
            full_text_parts: list[str] = []
            tool_calls_map: dict[int, dict[str, str]] = {}

            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if getattr(delta, "content", None):
                    full_text_parts.append(delta.content)
                    sentence_buf.push(delta.content)

                if getattr(delta, "tool_calls", None):
                    for tc in delta.tool_calls:
                        entry = tool_calls_map.setdefault(
                            tc.index, {"id": "", "name": "", "arguments": ""}
                        )
                        if tc.id:
                            entry["id"] = tc.id
                        if tc.function and tc.function.name:
                            entry["name"] += tc.function.name
                        if tc.function and tc.function.arguments:
                            entry["arguments"] += tc.function.arguments

            if not tool_calls_map:
                sentence_buf.flush()
                text = "".join(full_text_parts).strip() or ("Done." if executed_tools else "Empty response.")
                return LLMResponse(
                    text=text,
                    provider="groq",
                    model=model_id,
                    tool_calls_executed=executed_tools,
                )

            serialized_calls = [
                {
                    "id": tc["id"] or f"call_{idx}",
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"},
                }
                for idx, tc in sorted(tool_calls_map.items())
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(full_text_parts),
                    "tool_calls": serialized_calls,
                }
            )

            for tc in serialized_calls:
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    fn_args = {}
                tool_output = self.actions.execute(fn_name, fn_args)
                executed_tools.append(fn_name)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": json.dumps(tool_output),
                    }
                )

        return LLMResponse(
            text="I completed the requested actions.",
            provider="groq",
            model=model_id,
            tool_calls_executed=executed_tools,
        )

    def transcribe_audio_with_gemini(self, wav_bytes: bytes) -> str:
        if self._gemini_client is None:
            raise RuntimeError("Gemini client is not configured for STT fallback.")

        resp = self._gemini_client.models.generate_content(
            model=self.settings.gemini_model,
            contents=[
                genai_types.Content(
                    role="user",
                    parts=[
                        genai_types.Part.from_text(
                            text=(
                                "Transcribe the spoken words accurately. "
                                "The speaker only speaks English or Arabic. "
                                "Output ONLY the transcript text with no commentary. "
                                "If there is no intelligible speech, output an empty string."
                            )
                        ),
                        genai_types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
                    ],
                )
            ],
            config=genai_types.GenerateContentConfig(temperature=0.0),
        )
        return (resp.text or "").strip()

    def list_available_models(self) -> dict[str, list[str]]:
        results: dict[str, list[str]] = {"gemini": [], "groq": []}
        if self._gemini_client is not None:
            try:
                results["gemini"] = sorted(
                    m.name.removeprefix("models/")
                    for m in self._gemini_client.models.list()
                    if getattr(m, "name", None)
                )
            except Exception as exc:
                results["gemini"] = [f"ERROR: {exc}"]

        if self._groq_client is not None:
            try:
                results["groq"] = sorted(
                    m.id for m in self._groq_client.models.list().data if getattr(m, "id", None)
                )
            except Exception as exc:
                results["groq"] = [f"ERROR: {exc}"]
        return results