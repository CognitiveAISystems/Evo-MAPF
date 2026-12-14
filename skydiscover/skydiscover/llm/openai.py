# Modified for Evo-MAPF.
"""OpenAI-compatible LLM backend (Chat Completions + Responses API)."""

import asyncio
import base64
import json
import logging
import os
import tempfile
import threading
import uuid as _uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import openai

from skydiscover.config import LLMModelConfig
from skydiscover.llm.base import LLMInterface, LLMResponse
from skydiscover.llm.responses_utils import (
    convert_messages_to_responses_input,
    extract_responses_output,
)

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None
try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - POSIX fallback
    _msvcrt = None

logger = logging.getLogger("skydiscover.llm")
_QUOTA_SIGNAL_LOCK = threading.Lock()


def _acquire_quota_signal_file_lock(lock_file) -> None:
    if _fcntl is not None:
        _fcntl.flock(lock_file, _fcntl.LOCK_EX)
        return
    if _msvcrt is not None:
        lock_file.seek(0, os.SEEK_END)
        if lock_file.tell() == 0:
            lock_file.write("0")
            lock_file.flush()
        lock_file.seek(0)
        _msvcrt.locking(lock_file.fileno(), _msvcrt.LK_LOCK, 1)


def _release_quota_signal_file_lock(lock_file) -> None:
    if _fcntl is not None:
        _fcntl.flock(lock_file, _fcntl.LOCK_UN)
        return
    if _msvcrt is not None:
        lock_file.seek(0)
        _msvcrt.locking(lock_file.fileno(), _msvcrt.LK_UNLCK, 1)


REASONING_MODEL_PREFIXES = (
    "o1-",
    "o1",
    "o3-",
    "o3",
    "o4-",
    "gpt-5-",
    "gpt-5",
    "gpt-oss-120b",
    "gpt-oss-20b",
)

GOOGLE_AI_STUDIO_DOMAIN = "generativelanguage.googleapis.com"

QUOTA_ERROR_TERMS = (
    "insufficient credits",
    "insufficient credit",
    "insufficient balance",
    "payment required",
    "billing",
    "out of credits",
    "no credits",
    "credit balance",
)

_OPENAI_API_PREFIXES = (
    "https://api.openai.com",
    "https://eu.api.openai.com",
    "https://apac.api.openai.com",
)


def is_openai_reasoning_model(model_name: str, api_base: str) -> bool:
    """Check if a model is an OpenAI reasoning model requiring special parameters."""
    api_base_lower = (api_base or "").lower()
    is_openai_api = (
        any(api_base_lower.startswith(p) for p in _OPENAI_API_PREFIXES)
        or ".openai.azure.com" in api_base_lower
    )
    return is_openai_api and model_name.lower().startswith(REASONING_MODEL_PREFIXES)


class OpenAILLM(LLMInterface):
    """LLM backend using OpenAI-compatible APIs (Chat Completions + Responses)."""

    def __init__(self, model_cfg: Optional[LLMModelConfig] = None):
        self.model = model_cfg.name
        self.temperature = model_cfg.temperature
        self.top_p = model_cfg.top_p
        self.max_tokens = model_cfg.max_tokens
        self.timeout = model_cfg.timeout
        self.retries = model_cfg.retries
        self.retry_delay = model_cfg.retry_delay
        self.quota_retry_enabled = bool(getattr(model_cfg, "quota_retry_enabled", False))
        quota_retry_retries = getattr(model_cfg, "quota_retry_retries", 0)
        quota_retry_delay = getattr(model_cfg, "quota_retry_delay", 21600)
        self.quota_retry_retries = 0 if quota_retry_retries is None else quota_retry_retries
        self.quota_retry_delay = 21600 if quota_retry_delay is None else quota_retry_delay
        self.quota_retry_signal_dir = getattr(model_cfg, "quota_retry_signal_dir", None)
        self.quota_retry_shutdown_event = None
        self.quota_retry_wait_elapsed_total = 0.0
        self.api_base = model_cfg.api_base
        self.api_key = model_cfg.api_key
        self.reasoning_effort = getattr(model_cfg, "reasoning_effort", None)

        max_retries = self.retries if self.retries is not None else 0
        is_azure = self.api_base and ".openai.azure.com" in self.api_base.lower()

        if is_azure:
            parsed_url = urlparse(self.api_base)
            azure_endpoint = f"{parsed_url.scheme}://{parsed_url.netloc}"
            query_params = parse_qs(parsed_url.query)
            api_version = query_params.get("api-version", ["2024-12-01-preview"])[0]

            self.client = openai.AzureOpenAI(
                azure_endpoint=azure_endpoint,
                api_key=self.api_key,
                api_version=api_version,
                timeout=self.timeout,
                max_retries=max_retries,
            )
        else:
            self.client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
                timeout=self.timeout,
                max_retries=max_retries,
            )

        if not hasattr(logger, "_initialized_models"):
            logger._initialized_models = set()
        if self.model not in logger._initialized_models:
            api_base_str = (self.api_base or "").lower()
            if is_azure:
                provider = "AzureOpenAI"
            elif GOOGLE_AI_STUDIO_DOMAIN in api_base_str:
                provider = "Gemini"
            elif "api.anthropic.com" in api_base_str:
                provider = "Anthropic"
            elif "api.deepseek.com" in api_base_str:
                provider = "DeepSeek"
            elif "api.mistral.ai" in api_base_str:
                provider = "Mistral"
            else:
                provider = "OpenAI"
            logger.info(f"{provider} LLM: {self.model}")
            logger._initialized_models.add(self.model)

    async def generate(
        self, system_message: str, messages: List[Dict[str, Any]], **kwargs
    ) -> LLMResponse:
        """Generate a response. Pass image_output=True for image generation."""
        if kwargs.get("image_output"):
            return await self._generate_with_image(system_message, messages, **kwargs)
        text = await self._generate_text(system_message, messages, **kwargs)
        return LLMResponse(text=text)

    # ------------------------------------------------------------------
    # Text generation (Chat Completions API)
    # ------------------------------------------------------------------

    async def _generate_text(
        self, system_message: str, messages: List[Dict[str, Any]], **kwargs
    ) -> str:
        system_content = system_message if system_message is not None else ""
        formatted_messages = [{"role": "system", "content": system_content}]
        formatted_messages.extend(messages)

        is_reasoning = is_openai_reasoning_model(self.model, self.api_base)

        if is_reasoning:
            params = {
                "model": self.model,
                "messages": formatted_messages,
                "max_completion_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if reasoning_effort is not None:
                params["reasoning_effort"] = reasoning_effort
            if "verbosity" in kwargs:
                params["verbosity"] = kwargs["verbosity"]
        else:
            params = {
                "model": self.model,
                "messages": formatted_messages,
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            }
            temperature = kwargs.get("temperature", self.temperature)
            if temperature is not None:
                params["temperature"] = temperature
            top_p = kwargs.get("top_p", self.top_p)
            if top_p is not None:
                params["top_p"] = top_p
            reasoning_effort = kwargs.get("reasoning_effort", self.reasoning_effort)
            if reasoning_effort is not None:
                params["reasoning_effort"] = reasoning_effort

        response_format = kwargs.get("response_format")
        if response_format is not None:
            params["response_format"] = response_format

        extra_body = dict(kwargs.get("extra_body") or {})
        provider = kwargs.get("provider")
        if provider is not None:
            extra_body["provider"] = provider
        if extra_body:
            params["extra_body"] = extra_body

        retries, retry_delay, timeout = self._resolve_retry_options(**kwargs)
        return await self._call_with_retries(
            lambda: self._call_api(params),
            retries=retries,
            retry_delay=retry_delay,
            timeout=timeout,
            operation="text",
            **self._quota_retry_kwargs(kwargs),
        )

    async def _call_api(self, params: Dict[str, Any]) -> str:
        loop = asyncio.get_running_loop()
        try:
            response = await loop.run_in_executor(
                None, lambda: self.client.chat.completions.create(**params)
            )
            return response.choices[0].message.content
        except (openai.BadRequestError, openai.APIStatusError) as exc:
            # Some Azure deployments only expose the Responses API.
            # Fall back transparently when Chat Completions is unsupported.
            if "unsupported" not in str(exc).lower() and "not found" not in str(exc).lower():
                raise
            logger.info("Chat Completions unsupported; falling back to Responses API")
            return await self._call_api_via_responses(params)

    async def _call_api_via_responses(self, params: Dict[str, Any]) -> str:
        """Translate a Chat-Completions-style *params* dict into a Responses API
        call and return the assistant text."""
        messages = params.get("messages", [])
        input_items = convert_messages_to_responses_input(
            [m for m in messages if m.get("role") != "system"]
        )
        system_msg = next((m["content"] for m in messages if m.get("role") == "system"), None)
        resp_params: Dict[str, Any] = {
            "model": params.get("model", self.model),
            "input": input_items,
        }
        if system_msg:
            resp_params["instructions"] = system_msg
        if params.get("max_tokens"):
            resp_params["max_output_tokens"] = params["max_tokens"]
        if params.get("max_completion_tokens"):
            resp_params["max_output_tokens"] = params["max_completion_tokens"]
        if params.get("temperature") is not None:
            resp_params["temperature"] = params["temperature"]
        if params.get("reasoning_effort") is not None:
            resp_params["reasoning"] = {"effort": params["reasoning_effort"]}
        if params.get("response_format") is not None:
            resp_params["text"] = {"format": self._responses_text_format(params["response_format"])}

        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(
            None, lambda: self.client.responses.create(**resp_params)
        )
        text, _, _ = extract_responses_output(response)
        return text or ""

    @staticmethod
    def _responses_text_format(response_format: Dict[str, Any]) -> Dict[str, Any]:
        if response_format.get("type") != "json_schema":
            return dict(response_format)
        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict):
            return dict(response_format)
        return {"type": "json_schema", **json_schema}

    def set_shutdown_event(self, shutdown_event) -> None:
        self.quota_retry_shutdown_event = shutdown_event

    @staticmethod
    def _quota_retry_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        return {
            key: kwargs[key]
            for key in (
                "quota_retry_enabled",
                "quota_retry_retries",
                "quota_retry_delay",
                "quota_retry_signal_dir",
            )
            if key in kwargs
        }

    def _resolve_retry_options(self, **kwargs) -> Tuple[int, int, int]:
        """Resolve retry/timeout options from kwargs, falling back to instance defaults."""
        retries = kwargs.get("retries", self.retries)
        if retries is None:
            retries = 0
        retry_delay = kwargs.get("retry_delay", self.retry_delay)
        if retry_delay is None:
            retry_delay = 2
        timeout = kwargs.get("timeout", self.timeout)
        if timeout is None:
            timeout = 300
        return retries, retry_delay, timeout

    def _resolve_quota_retry_options(self, **kwargs) -> Tuple[int, int, Optional[str]]:
        enabled = kwargs.get("quota_retry_enabled", self.quota_retry_enabled)
        if not enabled:
            return 0, 0, None
        retries = kwargs.get("quota_retry_retries", self.quota_retry_retries)
        delay = kwargs.get("quota_retry_delay", self.quota_retry_delay)
        signal_dir = kwargs.get("quota_retry_signal_dir", self.quota_retry_signal_dir)
        if retries is None:
            retries = 0
        if delay is None:
            delay = 21600
        return max(0, int(retries)), max(0, int(delay)), signal_dir

    async def _call_with_retries(
        self,
        call: Callable[[], Awaitable[Any]],
        *,
        retries: int,
        retry_delay: int,
        timeout: int,
        operation: str,
        non_retryable_error: Optional[Callable[[Exception], bool]] = None,
        total_timeout: Optional[float] = None,
        quota_wait_callback: Optional[Callable[[float], None]] = None,
        **kwargs,
    ) -> Any:
        quota_retries, quota_delay, quota_signal_dir = self._resolve_quota_retry_options(**kwargs)
        quota_retry_active = quota_retries > 0
        quota_attempt = 0
        quota_wait_started = False
        quota_call_id = _uuid.uuid4().hex
        loop = asyncio.get_running_loop()

        def initial_step_deadline() -> Optional[float]:
            if total_timeout is None or total_timeout <= 0:
                return None
            return loop.time() + total_timeout

        async def sleep_before_normal_retry() -> None:
            if step_deadline is None:
                await asyncio.sleep(retry_delay)
                return
            remaining = step_deadline - loop.time()
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.sleep(min(retry_delay, remaining))
            if loop.time() >= step_deadline:
                raise asyncio.TimeoutError

        step_deadline = initial_step_deadline()

        while True:
            try:
                for attempt in range(retries + 1):
                    try:
                        attempt_timeout = timeout
                        if step_deadline is not None:
                            remaining = step_deadline - loop.time()
                            if remaining <= 0:
                                raise asyncio.TimeoutError
                            attempt_timeout = min(timeout, remaining)
                        result = await asyncio.wait_for(call(), timeout=attempt_timeout)
                        if quota_wait_started:
                            self._write_quota_signal(
                                "recovered",
                                None,
                                quota_attempt=quota_attempt,
                                quota_retries=quota_retries,
                                sleep_seconds=0,
                                signal_dir=quota_signal_dir,
                                operation=operation,
                                call_id=quota_call_id,
                            )
                        return result
                    except asyncio.TimeoutError:
                        if attempt < retries:
                            logger.warning(
                                f"{operation.capitalize()} timeout attempt {attempt + 1}/{retries + 1}, retrying..."
                            )
                            await sleep_before_normal_retry()
                        else:
                            raise
                    except Exception as exc:
                        if non_retryable_error is not None and non_retryable_error(exc):
                            raise
                        if quota_retry_active and self._is_quota_error(exc):
                            raise
                        if attempt < retries:
                            logger.warning(
                                f"{operation.capitalize()} error attempt {attempt + 1}/{retries + 1}: {exc}, retrying..."
                            )
                            await sleep_before_normal_retry()
                        else:
                            raise
            except asyncio.CancelledError as exc:
                if quota_wait_started:
                    self._write_quota_signal(
                        "failed",
                        exc,
                        quota_attempt=quota_attempt,
                        quota_retries=quota_retries,
                        sleep_seconds=0,
                        signal_dir=quota_signal_dir,
                        operation=operation,
                        call_id=quota_call_id,
                    )
                raise
            except Exception as exc:
                quota_error = self._is_quota_error(exc)
                if not quota_retry_active or not quota_error or quota_attempt >= quota_retries:
                    if quota_wait_started:
                        setattr(exc, "_skydiscover_quota_wait_started", True)
                        if quota_retry_active and quota_error and quota_attempt >= quota_retries:
                            setattr(exc, "_skydiscover_quota_retry_exhausted", True)
                        self._write_quota_signal(
                            "failed",
                            exc,
                            quota_attempt=quota_attempt,
                            quota_retries=quota_retries,
                            sleep_seconds=0,
                            signal_dir=quota_signal_dir,
                            operation=operation,
                            call_id=quota_call_id,
                        )
                    raise
                quota_attempt += 1
                quota_wait_started = True
                self._write_quota_signal(
                    "waiting",
                    exc,
                    quota_attempt=quota_attempt,
                    quota_retries=quota_retries,
                    sleep_seconds=quota_delay,
                    signal_dir=quota_signal_dir,
                    operation=operation,
                    call_id=quota_call_id,
                )
                logger.warning(
                    "LLM quota/credits error for %s during %s call; waiting %s seconds before retry %s/%s: %s",
                    self.model,
                    operation,
                    quota_delay,
                    quota_attempt,
                    quota_retries,
                    exc,
                )
                wait_started_at = loop.time()
                wait_elapsed = 0.0
                try:
                    await self._sleep_for_quota_retry(quota_delay)
                except asyncio.CancelledError as sleep_exc:
                    self._write_quota_signal(
                        "failed",
                        sleep_exc,
                        quota_attempt=quota_attempt,
                        quota_retries=quota_retries,
                        sleep_seconds=0,
                        signal_dir=quota_signal_dir,
                        operation=operation,
                        call_id=quota_call_id,
                    )
                    raise
                except Exception as sleep_exc:
                    setattr(sleep_exc, "_skydiscover_quota_retry_interrupted", True)
                    self._write_quota_signal(
                        "failed",
                        sleep_exc,
                        quota_attempt=quota_attempt,
                        quota_retries=quota_retries,
                        sleep_seconds=0,
                        signal_dir=quota_signal_dir,
                        operation=operation,
                        call_id=quota_call_id,
                    )
                    raise
                finally:
                    wait_elapsed = max(0.0, loop.time() - wait_started_at)
                    self.quota_retry_wait_elapsed_total += wait_elapsed
                    if quota_wait_callback is not None:
                        quota_wait_callback(wait_elapsed)
                if step_deadline is not None:
                    step_deadline += wait_elapsed

    async def _sleep_for_quota_retry(self, delay_seconds: int) -> None:
        remaining = max(0, delay_seconds)
        while remaining > 0:
            if self.quota_retry_shutdown_event is not None and self.quota_retry_shutdown_event.is_set():
                raise RuntimeError("Quota retry interrupted by shutdown")
            sleep_seconds = min(1, remaining)
            await asyncio.sleep(sleep_seconds)
            remaining -= sleep_seconds
        if self.quota_retry_shutdown_event is not None and self.quota_retry_shutdown_event.is_set():
            raise RuntimeError("Quota retry interrupted by shutdown")

    def _is_quota_error(self, exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code == 402:
            return True
        text = str(exc).lower()
        if not text:
            return False
        return any(term in text for term in QUOTA_ERROR_TERMS)

    def _quota_signal_base_dir(self, explicit_dir: Optional[str]) -> Optional[str]:
        base_dir = (
            explicit_dir
            or os.environ.get("LC_MAPF_MONITOR_LOGS_DIR")
            or os.environ.get("SKYDISCOVER_OUTPUT_DIR")
        )
        if not base_dir:
            return None
        return os.path.join(base_dir, "llm_quota_wait")

    def _write_quota_signal(
        self,
        event: str,
        exc: Optional[BaseException],
        *,
        quota_attempt: int,
        quota_retries: int,
        sleep_seconds: int,
        signal_dir: Optional[str],
        operation: str,
        call_id: str,
    ) -> None:
        base_dir = self._quota_signal_base_dir(signal_dir)
        if not base_dir:
            return
        try:
            os.makedirs(base_dir, exist_ok=True)
            active_dir = os.path.join(base_dir, "active")
            os.makedirs(active_dir, exist_ok=True)
            now = datetime.now(timezone.utc)
            payload = {
                "event": event,
                "timestamp_utc": now.isoformat(),
                "call_id": call_id,
                "model": self.model,
                "api_base": self.api_base,
                "operation": operation,
                "quota_attempt": quota_attempt,
                "quota_retries": quota_retries,
                "sleep_seconds": sleep_seconds,
            }
            if sleep_seconds:
                payload["next_retry_at_utc"] = (now + timedelta(seconds=sleep_seconds)).isoformat()
            if exc is not None:
                payload.update(
                    {
                        "error_type": type(exc).__name__,
                        "status_code": getattr(exc, "status_code", None),
                        "message": str(exc)[:1000],
                    }
                )

            lock_path = os.path.join(base_dir, ".active.lock")
            with _QUOTA_SIGNAL_LOCK, open(lock_path, "a+", encoding="utf-8") as lock_file:
                _acquire_quota_signal_file_lock(lock_file)
                try:
                    event_path = os.path.join(
                        base_dir,
                        f"{now.strftime('%Y%m%dT%H%M%S%fZ')}_{event}_{quota_attempt}_{call_id}.json",
                    )
                    with open(event_path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, indent=2, sort_keys=True)

                    active_path = os.path.join(active_dir, f"{call_id}.json")
                    if event == "waiting":
                        tmp_active_path = f"{active_path}.{_uuid.uuid4().hex}.tmp"
                        with open(tmp_active_path, "w", encoding="utf-8") as f:
                            json.dump(payload, f, indent=2, sort_keys=True)
                        os.replace(tmp_active_path, active_path)
                    elif event in {"recovered", "failed"} and os.path.exists(active_path):
                        os.remove(active_path)
                    self._refresh_quota_active_index(base_dir, active_dir)
                finally:
                    _release_quota_signal_file_lock(lock_file)
        except Exception as signal_exc:
            logger.warning("Failed to write LLM quota retry signal: %s", signal_exc)

    def _refresh_quota_active_index(self, base_dir: str, active_dir: str) -> None:
        active_path = os.path.join(base_dir, "active.json")
        active_payloads = []
        for name in sorted(os.listdir(active_dir)):
            if not name.endswith(".json"):
                continue
            try:
                with open(os.path.join(active_dir, name), "r", encoding="utf-8") as f:
                    active_payloads.append(json.load(f))
            except (OSError, json.JSONDecodeError):
                continue
        if not active_payloads:
            if os.path.exists(active_path):
                os.remove(active_path)
            return
        payload = {
            "event": "active_quota_waits",
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "active_count": len(active_payloads),
            "active": active_payloads,
        }
        tmp_path = f"{active_path}.{_uuid.uuid4().hex}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp_path, active_path)

    # ------------------------------------------------------------------
    # Image generation (OpenAI Responses API)
    # ------------------------------------------------------------------

    async def _generate_with_image(
        self,
        system_message: str,
        messages: List[Dict[str, Any]],
        **kwargs,
    ) -> LLMResponse:
        output_dir = kwargs.get("output_dir", tempfile.gettempdir())
        program_id = kwargs.get("program_id", "")

        input_items = convert_messages_to_responses_input(messages)

        params: Dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "tools": [
                {
                    "type": "image_generation",
                    "quality": kwargs.get("image_quality", "medium"),
                    "size": kwargs.get("image_size", "1024x1024"),
                    "output_format": "png",
                }
            ],
        }
        if system_message:
            params["instructions"] = system_message
        is_reasoning = self.model.lower().startswith(REASONING_MODEL_PREFIXES)
        if not is_reasoning and self.temperature is not None:
            params["temperature"] = kwargs.get("temperature", self.temperature)
        if self.max_tokens is not None:
            params["max_output_tokens"] = kwargs.get("max_tokens", self.max_tokens)

        retries, retry_delay, timeout = self._resolve_retry_options(**kwargs)

        async def generate_image_response() -> LLMResponse:
            response = await self._call_responses_api(params)
            text, image_b64, _ = extract_responses_output(response)

            image_path = None
            if image_b64:
                os.makedirs(output_dir, exist_ok=True)
                fname = f"{program_id or _uuid.uuid4().hex[:12]}.png"
                image_path = os.path.join(output_dir, fname)
                with open(image_path, "wb") as f:
                    f.write(base64.b64decode(image_b64))
                logger.info(f"Image saved: {image_path}")

            return LLMResponse(text=text, image_path=image_path)

        return await self._call_with_retries(
            generate_image_response,
            retries=retries,
            retry_delay=retry_delay,
            timeout=timeout,
            operation="image",
            **self._quota_retry_kwargs(kwargs),
        )

    async def _call_responses_api(self, params: Dict[str, Any]):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: self.client.responses.create(**params))
