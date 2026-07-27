from __future__ import annotations

from dataclasses import dataclass
import os
import re


def _bool_env(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    value = int(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _float_env(name: str, default: float, minimum: float, maximum: float) -> float:
    value = float(os.getenv(name, str(default)))
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass(frozen=True)
class Settings:
    environment: str
    model: str
    temperature: float
    max_output_tokens: int
    provider_retries: int
    repair_attempts: int
    request_timeout_seconds: float
    max_concurrent_requests: int
    requests_per_minute: int
    max_request_bytes: int
    max_total_input_chars: int
    cache_entries: int
    cache_ttl_seconds: int
    api_keys: dict[str, str]
    allowed_hosts: tuple[str, ...]
    expose_docs: bool

    @classmethod
    def from_env(cls) -> "Settings":
        bedrock_model = os.getenv("NL2PC_BEDROCK_MODEL_ID", "").strip()
        settings = cls(
            environment=os.getenv("NL2PC_ENVIRONMENT", "production"),
            model=f"bedrock/{bedrock_model}" if bedrock_model else "",
            temperature=_float_env("NL2PC_TEMPERATURE", 0.0, 0.0, 2.0),
            max_output_tokens=_int_env("NL2PC_MAX_OUTPUT_TOKENS", 4_096, 256, 32_768),
            provider_retries=_int_env("NL2PC_PROVIDER_RETRIES", 1, 0, 5),
            repair_attempts=_int_env("NL2PC_REPAIR_ATTEMPTS", 1, 0, 2),
            request_timeout_seconds=_float_env("NL2PC_REQUEST_TIMEOUT_SECONDS", 45.0, 1.0, 300.0),
            max_concurrent_requests=_int_env("NL2PC_MAX_CONCURRENT_REQUESTS", 2, 1, 64),
            requests_per_minute=_int_env("NL2PC_REQUESTS_PER_MINUTE", 30, 1, 10_000),
            max_request_bytes=_int_env("NL2PC_MAX_REQUEST_BYTES", 262_144, 1_024, 10_485_760),
            max_total_input_chars=_int_env("NL2PC_MAX_TOTAL_INPUT_CHARS", 100_000, 1_000, 1_000_000),
            cache_entries=_int_env("NL2PC_CACHE_ENTRIES", 512, 0, 100_000),
            cache_ttl_seconds=_int_env("NL2PC_CACHE_TTL_SECONDS", 86_400, 0, 2_592_000),
            api_keys=_parse_api_keys(os.getenv("NL2PC_API_KEYS", "")),
            allowed_hosts=tuple(
                item.strip()
                for item in os.getenv("NL2PC_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",")
                if item.strip()
            ),
            expose_docs=_bool_env("NL2PC_EXPOSE_DOCS", False),
        )
        settings.validate()
        return settings

    @classmethod
    def for_test(cls, **overrides) -> "Settings":
        values = {
            "environment": "test",
            "model": "test-model",
            "temperature": 0.0,
            "max_output_tokens": 1_024,
            "provider_retries": 0,
            "repair_attempts": 1,
            "request_timeout_seconds": 5.0,
            "max_concurrent_requests": 2,
            "requests_per_minute": 1_000,
            "max_request_bytes": 262_144,
            "max_total_input_chars": 100_000,
            "cache_entries": 32,
            "cache_ttl_seconds": 60,
            "api_keys": {},
            "allowed_hosts": ("testserver", "localhost", "127.0.0.1"),
            "expose_docs": True,
        }
        values.update(overrides)
        return cls(**values)

    def validate(self) -> None:
        if not self.allowed_hosts:
            raise ValueError("NL2PC_ALLOWED_HOSTS cannot be empty")
        if self.environment != "test":
            if not self.model:
                raise ValueError("NL2PC_BEDROCK_MODEL_ID is required")
            if not self.api_keys:
                raise ValueError("NL2PC_API_KEYS must contain at least one owner:secret entry")


def _parse_api_keys(value: str) -> dict[str, str]:
    result = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        owner, separator, secret = item.partition(":")
        if not separator or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", owner):
            raise ValueError("API keys must use owner-id:secret format")
        if len(secret) < 32:
            raise ValueError("API key secrets must contain at least 32 characters")
        result[owner] = secret
    return result
