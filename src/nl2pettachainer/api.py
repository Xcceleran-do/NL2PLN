from __future__ import annotations

from collections import defaultdict, deque
import asyncio
import logging
import secrets
import time
import uuid

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .backends import BackendError, DspyBackend, TranslationBackend
from .config import Settings
from .contract import ContractError, validate_query, validate_statement
from .models import TranslateRequest, TranslateResponse, ValidateRequest, ValidateResponse
from .service import InputLimitError, TranslationService


logger = logging.getLogger(__name__)
bearer = HTTPBearer(auto_error=False)


class RateLimiter:
    def __init__(self, requests_per_minute: int):
        self.limit = requests_per_minute
        self._requests: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()

    async def allow(self, owner: str) -> bool:
        now = time.monotonic()
        async with self._lock:
            requests = self._requests[owner]
            while requests and now - requests[0] >= 60.0:
                requests.popleft()
            if len(requests) >= self.limit:
                return False
            requests.append(now)
            return True


def create_app(
    settings: Settings | None = None,
    backend: TranslationBackend | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    backend = backend or DspyBackend(
        model=settings.model,
        temperature=settings.temperature,
        max_tokens=settings.max_output_tokens,
        retries=settings.provider_retries,
    )
    service = TranslationService(
        backend,
        max_total_input_chars=settings.max_total_input_chars,
        repair_attempts=settings.repair_attempts,
        cache_entries=settings.cache_entries,
        cache_ttl_seconds=settings.cache_ttl_seconds,
    )
    docs_url = "/docs" if settings.expose_docs else None
    app = FastAPI(
        title="NL2PeTTaChainer",
        version="0.2.0",
        docs_url=docs_url,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.expose_docs else None,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(settings.allowed_hosts))
    semaphore = asyncio.Semaphore(settings.max_concurrent_requests)
    rate_limiter = RateLimiter(settings.requests_per_minute)

    def error_response(request: Request, code: str, message: str, status: int) -> JSONResponse:
        return JSONResponse(
            status_code=status,
            content={
                "error": {
                    "code": code,
                    "message": message,
                    "request_id": getattr(request.state, "request_id", "unknown"),
                }
            },
        )

    @app.middleware("http")
    async def request_controls(request: Request, call_next):
        request.state.request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        content_length = request.headers.get("content-length")
        if request.method in {"POST", "PUT", "PATCH"} and content_length is None:
            return error_response(request, "length_required", "Content-Length is required.", 411)
        if content_length:
            try:
                if int(content_length) > settings.max_request_bytes:
                    return error_response(request, "request_too_large", "Request body is too large.", 413)
            except ValueError:
                return error_response(request, "invalid_content_length", "Content-Length is invalid.", 400)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(request: Request, _exc: RequestValidationError):
        return error_response(request, "invalid_request", "Request payload does not match the API schema.", 422)

    @app.exception_handler(ContractError)
    async def contract_error(request: Request, exc: ContractError):
        return error_response(request, "invalid_pln", str(exc), 422)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        logger.exception("Unhandled NL2PeTTaChainer error", exc_info=exc)
        return error_response(request, "internal_error", "The translation service failed unexpectedly.", 500)

    async def authenticate(
        request: Request,
        credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    ) -> str:
        if settings.environment == "test" and not settings.api_keys:
            owner = "test"
        else:
            if credentials is None or credentials.scheme.lower() != "bearer":
                raise AuthenticationError
            owner = next(
                (
                    owner_id
                    for owner_id, secret in settings.api_keys.items()
                    if secrets.compare_digest(credentials.credentials, secret)
                ),
                None,
            )
            if owner is None:
                raise AuthenticationError
        if not await rate_limiter.allow(owner):
            raise RateLimitError
        request.state.owner = owner
        return owner

    @app.exception_handler(AuthenticationError)
    async def authentication_error(request: Request, _exc: AuthenticationError):
        return error_response(request, "invalid_bearer_token", "Bearer token is missing or invalid.", 401)

    @app.exception_handler(RateLimitError)
    async def rate_limit_error(request: Request, _exc: RateLimitError):
        return error_response(request, "rate_limit_exceeded", "Request rate limit exceeded.", 429)

    @app.get("/health")
    async def health():
        return {"status": "healthy", "service": "nl2pettachainer"}

    @app.get("/ready")
    async def ready():
        is_ready = service.ready()
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={"status": "ready" if is_ready else "not_ready", "model": backend.name},
        )

    @app.post("/v1/translate", response_model=TranslateResponse)
    async def translate(
        body: TranslateRequest,
        request: Request,
        _owner: str = Depends(authenticate),
    ):
        try:
            async with semaphore:
                return await asyncio.wait_for(
                    asyncio.to_thread(service.translate, body),
                    timeout=settings.request_timeout_seconds,
                )
        except asyncio.TimeoutError:
            return error_response(request, "translation_timeout", "Translation did not finish in time.", 504)
        except InputLimitError as exc:
            return error_response(request, "input_too_large", str(exc), 413)
        except BackendError:
            return error_response(request, "model_failure", "The configured model failed to translate the request.", 502)
        except ContractError as exc:
            return error_response(request, "invalid_translation", str(exc), 422)
        except ValueError as exc:
            return error_response(request, "invalid_request", str(exc), 400)

    @app.post("/v1/validate", response_model=ValidateResponse)
    async def validate(
        body: ValidateRequest,
        _owner: str = Depends(authenticate),
    ):
        source = validate_statement(body.source) if body.kind == "statement" else validate_query(body.source)
        return ValidateResponse(valid=True, kind=body.kind, canonical_source=source)

    return app


class AuthenticationError(Exception):
    pass


class RateLimitError(Exception):
    pass


def create_default_app() -> FastAPI:
    return create_app()
