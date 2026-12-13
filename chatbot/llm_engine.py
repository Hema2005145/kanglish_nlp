"""
chatbot/llm_engine.py
---------------------
Configurable multilingual LLM inference engine for KanglishAI.

Supports genuinely free-tier external LLM APIs (recommended for 8 GB RAM laptops)
plus optional local Ollama fallback:
1. Google Gemini API (Google AI Studio free tier) - Primary default
2. Groq API (Free developer tier, fast LPU inference)
3. OpenRouter API (:free model tier)
4. Ollama (Optional local fallback; gemma3:4b / qwen2.5:3b, never gemma3:1b as primary)

API keys are loaded securely from environment variables, .env, or Streamlit secrets.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
LOGGER = logging.getLogger(__name__)

# Load .env if present (without overriding existing OS environment variables)
def _load_dotenv_if_present() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "python-dotenv is required to load the project .env file. Run: pip install -r requirements.txt"
        ) from exc
    load_dotenv(dotenv_path=env_path, override=False)


_load_dotenv_if_present()

PROVIDER_CONFIGS: Dict[str, Dict[str, object]] = {
    "gemini": {
        "display_name": "Google Gemini API (Free Tier)",
        "env_key": "GEMINI_API_KEY",
        "default_model": "gemini-3.5-flash-lite",
        "models": ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.1-flash-lite"],
        "requires_key": True,
        "docs_url": "https://aistudio.google.com/apikey",
    },
    "groq": {
        "display_name": "Groq API (Free Tier)",
        "env_key": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        "requires_key": True,
        "docs_url": "https://console.groq.com/keys",
    },
    "openrouter": {
        "display_name": "OpenRouter API (Free Tier)",
        "env_key": "OPENROUTER_API_KEY",
        "default_model": "openrouter/free",
        "models": ["openrouter/free", "google/gemma-3-12b-it:free"],
        "requires_key": True,
        "docs_url": "https://openrouter.ai/keys",
    },
    "ollama": {
        "display_name": "Local Ollama (Optional Fallback)",
        "env_key": "",
        "default_model": "gemma3:4b",
        "models": ["gemma3:4b", "qwen2.5:3b"],
        "requires_key": False,
        "docs_url": "https://ollama.com/download",
    },
}

DEFAULT_PROVIDER: str = os.environ.get("KANGLISHAI_PROVIDER", "gemini").strip().lower()
if DEFAULT_PROVIDER not in PROVIDER_CONFIGS:
    DEFAULT_PROVIDER = "gemini"

OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
PRIMARY_MODEL: str = os.environ.get(
    "KANGLISHAI_MODEL", str(PROVIDER_CONFIGS[DEFAULT_PROVIDER]["default_model"])
)
FALLBACK_MODELS: List[str] = ["qwen2.5:3b"]
ALL_RECOMMENDED_MODELS: List[str] = ["gemma3:4b", "qwen2.5:3b"]


@dataclass
class ProviderStatus:
    """Diagnostic status of the selected LLM API provider or local Ollama service."""

    provider: str
    display_name: str
    is_ready: bool
    active_model: Optional[str]
    available_models: List[str]
    status_message: str
    setup_instructions: str


# Backward-compatible dataclass alias
@dataclass
class OllamaStatus:
    """Diagnostic status of the local Ollama installation, service, and models."""

    is_installed: bool
    is_running: bool
    available_models: List[str]
    active_model: Optional[str]
    is_ready: bool
    status_message: str
    setup_instructions: str


def _get_secret(env_name: str) -> str:
    """Read API key securely from environment variables or Streamlit secrets."""
    if not env_name:
        return ""
    val = os.environ.get(env_name, "").strip()
    if val:
        return val
    try:
        import streamlit as st

        if env_name in st.secrets:
            return str(st.secrets[env_name]).strip()
    except Exception:
        pass
    return ""


def is_ollama_installed() -> bool:
    """Check whether the Ollama CLI binary is installed on this system."""
    if shutil.which("ollama") is not None:
        return True
    standard_windows_paths = [
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe",
        Path("C:/Program Files/Ollama/ollama.exe"),
    ]
    return any(p.is_file() for p in standard_windows_paths if str(p))


def check_ollama_service(host: str = OLLAMA_HOST, timeout: float = 1.0) -> tuple[bool, List[str]]:
    """Check whether local Ollama HTTP service is running and return pulled models."""
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout) as resp:
            if resp.status != 200:
                return False, []
            payload = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
            return True, models
    except Exception:
        return False, []


def _match_model_name(requested: str, available: List[str]) -> Optional[str]:
    if requested in available:
        return requested
    for m in available:
        if m.startswith(requested):
            return m
    return None


def get_ollama_status(preferred_model: str = "gemma3:4b") -> OllamaStatus:
    """Inspect optional local Ollama installation, service state, and available models."""
    installed = is_ollama_installed()
    running, available = check_ollama_service()

    if not installed and not running:
        return OllamaStatus(
            is_installed=False,
            is_running=False,
            available_models=[],
            active_model=None,
            is_ready=False,
            status_message="Ollama is not installed on this machine.",
            setup_instructions=(
                "1. Download and install Ollama for Windows from https://ollama.com/download\n"
                "2. Pull a multilingual model: `ollama pull gemma3:4b` or `ollama pull qwen2.5:3b`\n"
                "3. Or switch to a free-tier external API (Gemini / Groq / OpenRouter) in the sidebar."
            ),
        )

    if not running:
        return OllamaStatus(
            is_installed=installed,
            is_running=False,
            available_models=[],
            active_model=None,
            is_ready=False,
            status_message="Ollama is installed, but the Ollama background service is not running.",
            setup_instructions="Start Ollama or run `ollama serve` in a terminal.",
        )

    active = _match_model_name(preferred_model, available)
    if active is None:
        for candidate in ALL_RECOMMENDED_MODELS:
            matched = _match_model_name(candidate, available)
            if matched is not None:
                active = matched
                break
    if active is None and available:
        active = available[0]

    if active is None:
        return OllamaStatus(
            is_installed=True,
            is_running=True,
            available_models=[],
            active_model=None,
            is_ready=False,
            status_message="Ollama service is running, but no local models are downloaded yet.",
            setup_instructions="Run `ollama pull gemma3:4b` or `ollama pull qwen2.5:3b`.",
        )

    return OllamaStatus(
        is_installed=True,
        is_running=True,
        available_models=available,
        active_model=active,
        is_ready=True,
        status_message=f"Ollama ready ({active})",
        setup_instructions="",
    )


def get_provider_status(
    provider: Optional[str] = None,
    preferred_model: Optional[str] = None,
) -> ProviderStatus:
    """Inspect readiness of the configured external API provider or local Ollama."""
    prov = (provider or DEFAULT_PROVIDER).strip().lower()
    if prov not in PROVIDER_CONFIGS:
        prov = "gemini"

    cfg = PROVIDER_CONFIGS[prov]
    display_name = str(cfg["display_name"])
    models = list(cfg["models"])  # type: ignore[arg-type]
    model_choice = preferred_model or str(cfg["default_model"])

    if prov == "ollama":
        oll = get_ollama_status(preferred_model=model_choice)
        return ProviderStatus(
            provider="ollama",
            display_name=display_name,
            is_ready=oll.is_ready,
            active_model=oll.active_model,
            available_models=oll.available_models or models,
            status_message=oll.status_message,
            setup_instructions=oll.setup_instructions,
        )

    env_key = str(cfg["env_key"])
    api_key = _get_secret(env_key)
    if not api_key:
        return ProviderStatus(
            provider=prov,
            display_name=display_name,
            is_ready=False,
            active_model=model_choice,
            available_models=models,
            status_message=f"Missing `{env_key}` for {display_name}.",
            setup_instructions=(
                f"1. Create a free API key at {cfg['docs_url']}\n"
                f"2. Set `{env_key}` in your `.env` file, Windows environment variables, or `.streamlit/secrets.toml`.\n"
                "3. Restart or refresh the Streamlit app."
            ),
        )

    return ProviderStatus(
        provider=prov,
        display_name=display_name,
        is_ready=True,
        active_model=model_choice,
        available_models=models,
        status_message=f"{display_name} configured ({model_choice})",
        setup_instructions="",
    )


def _post_json(url: str, payload: dict, headers: Dict[str, str], timeout: float = 30.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    last_error: Optional[BaseException] = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="ignore")
            except Exception:
                pass
            if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                last_error = exc
                time.sleep(0.5 * (2 ** attempt))
                continue
            if exc.code in (401, 403):
                raise RuntimeError(
                    f"Authentication failed (HTTP {exc.code}). Please verify your API key."
                ) from exc
            if exc.code == 429:
                raise RuntimeError(
                    "API rate limit exceeded (HTTP 429). Please wait a moment and try again."
                ) from exc
            if exc.code == 404:
                raise RuntimeError(
                    f"Requested model or endpoint was not found (HTTP 404). Details: {body[:200]}"
                ) from exc
            raise RuntimeError(f"API HTTP error {exc.code}: {body[:250]}") from exc
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise RuntimeError(
                f"Network error reaching LLM API: {exc.reason}. Check your internet connection."
            ) from exc
        except TimeoutError as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
                continue
            raise RuntimeError("The LLM API request timed out. Please try again.") from exc
    if last_error is not None:
        raise RuntimeError("The LLM API request failed after retries.") from last_error
    raise RuntimeError("The LLM API request failed unexpectedly.")


def _call_gemini_api(
    api_key: str,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
) -> str:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "The Google Gen AI SDK is missing. Run: pip install -r requirements.txt"
        ) from exc

    client = genai.Client(api_key=api_key)
    contents = [
        types.Content(
            role="model" if msg["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=msg["content"])],
        )
        for msg in messages
    ]
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
    except Exception as exc:
        # SDK exception text is deliberately not forwarded: providers may echo request data.
        kind = type(exc).__name__.lower()
        status = f"{getattr(exc, 'code', '')} {getattr(exc, 'status', '')}".lower()
        LOGGER.debug("Gemini request failed (type=%s, status=%s)", type(exc).__name__, status or "unknown")
        if any(term in kind + status for term in ("unauthorized", "forbidden", "permission", "401", "403", "unauthenticated")):
            message = "Gemini authentication or permission failed. Verify that GEMINI_API_KEY is valid and enabled for the Gemini API."
        elif any(term in kind + status for term in ("resourceexhausted", "quota", "429")):
            message = "Gemini API quota or rate limit was reached. Please wait and try again."
        elif "notfound" in kind or "404" in status:
            message = f"Gemini model '{model}' was not found or is unavailable to this key. Check KANGLISHAI_MODEL."
        elif any(term in kind for term in ("timeout", "connection", "connect", "transport")):
            message = "Could not reach Gemini. Check the network connection and try again."
        else:
            message = f"Gemini request failed ({type(exc).__name__}). Check the API key, model access, and network, then try again."
        raise RuntimeError(message) from exc
    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise RuntimeError("Gemini API returned an empty response.")
    return text


def _call_openai_compatible_api(
    url: str,
    api_key: str,
    model: str,
    system_prompt: str,
    messages: List[Dict[str, str]],
    temperature: float,
    extra_headers: Optional[Dict[str, str]] = None,
) -> str:
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if extra_headers:
        headers.update(extra_headers)
    payload = {
        "model": model,
        "messages": full_messages,
        "temperature": temperature,
    }
    resp = _post_json(url, payload, headers=headers)
    choices = resp.get("choices", [])
    if not choices:
        raise RuntimeError("LLM API returned no completion choices.")
    text = choices[0].get("message", {}).get("content", "").strip()
    if not text:
        raise RuntimeError("LLM API returned an empty response.")
    return text


def generate_chat_reply(
    system_prompt: str,
    history: List[Dict[str, str]],
    user_message: str,
    provider: Optional[str] = None,
    preferred_model: Optional[str] = None,
    extra_messages: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.4,
) -> tuple[str, str]:
    """
    Generate a conversational response using the configured external API provider
    (Gemini, Groq, OpenRouter) or optional local Ollama fallback.
    Returns (reply_text, model_label).
    """
    prov = (provider or DEFAULT_PROVIDER).strip().lower()
    if prov not in PROVIDER_CONFIGS:
        prov = "gemini"

    if prov == "ollama":
        return generate_ollama_reply(
            system_prompt=system_prompt,
            history=history,
            user_message=user_message,
            preferred_model=preferred_model or "gemma3:4b",
            extra_messages=extra_messages,
            temperature=temperature,
        )

    status = get_provider_status(provider=prov, preferred_model=preferred_model)
    if not status.is_ready or not status.active_model:
        raise RuntimeError(f"{status.status_message}\n\n{status.setup_instructions}")

    env_key = str(PROVIDER_CONFIGS[prov]["env_key"])
    api_key = _get_secret(env_key)
    model = status.active_model

    convo_messages: List[Dict[str, str]] = []
    for msg in history[-10:]:
        role = msg.get("role", "user")
        if role in ("user", "assistant") and msg.get("content"):
            convo_messages.append({"role": role, "content": msg["content"]})
    convo_messages.append({"role": "user", "content": user_message})
    if extra_messages:
        for em in extra_messages:
            if em.get("role") in ("user", "assistant") and em.get("content"):
                convo_messages.append({"role": em["role"], "content": em["content"]})

    if prov == "gemini":
        reply = _call_gemini_api(api_key, model, system_prompt, convo_messages, temperature)
        return reply, f"gemini/{model}"
    if prov == "groq":
        reply = _call_openai_compatible_api(
            "https://api.groq.com/openai/v1/chat/completions",
            api_key,
            model,
            system_prompt,
            convo_messages,
            temperature,
        )
        return reply, f"groq/{model}"

    # openrouter
    reply = _call_openai_compatible_api(
        "https://openrouter.ai/api/v1/chat/completions",
        api_key,
        model,
        system_prompt,
        convo_messages,
        temperature,
        extra_headers={"X-Title": "KanglishAI"},
    )
    return reply, f"openrouter/{model}"


def generate_ollama_reply(
    system_prompt: str,
    history: List[Dict[str, str]],
    user_message: str,
    preferred_model: str = "gemma3:4b",
    extra_messages: Optional[List[Dict[str, str]]] = None,
    temperature: float = 0.4,
) -> tuple[str, str]:
    """
    Generate a conversational response using the optional local Ollama service.
    Returns (reply_text, model_used).
    """
    status = get_ollama_status(preferred_model=preferred_model)
    if not status.is_ready or not status.active_model:
        raise RuntimeError(f"{status.status_message}\n\n{status.setup_instructions}")

    import ollama

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    for msg in history[-10:]:
        role = msg.get("role", "user")
        if role in ("user", "assistant"):
            messages.append({"role": role, "content": msg.get("content", "")})
    messages.append({"role": "user", "content": user_message})
    if extra_messages:
        for em in extra_messages:
            if em.get("role") in ("user", "assistant", "system") and em.get("content"):
                messages.append({"role": em["role"], "content": em["content"]})

    try:
        client = ollama.Client(host=OLLAMA_HOST)
        response = client.chat(
            model=status.active_model,
            messages=messages,
            options={"temperature": temperature},
        )
        if isinstance(response, dict):
            content = response.get("message", {}).get("content", "")
        else:
            content = getattr(getattr(response, "message", None), "content", "") or ""
        content = content.strip()
        if not content:
            raise RuntimeError("The local Ollama model returned an empty response.")
        return content, status.active_model
    except Exception as exc:
        raise RuntimeError(
            f"Could not generate response from Ollama ({status.active_model}): {exc}"
        ) from exc
