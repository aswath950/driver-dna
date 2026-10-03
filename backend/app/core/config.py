from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    ENV: str = "local"
    LOG_LEVEL: str = "INFO"

    DATABASE_URL: str = "postgresql+asyncpg://dna:dna@localhost:5432/driver_dna"
    DATABASE_URL_SYNC: str = "postgresql+psycopg://dna:dna@localhost:5432/driver_dna"

    OPENAI_API_KEY: str = ""
    OPENF1_BASE_URL: str = "https://api.openf1.org/v1"

    CORS_ORIGINS: str = "http://localhost:3000"
    COOKIE_SECRET: str = "dev-secret-change-me"
    # /ai/* guards (app/core/ratelimit.py). RATE_LIMIT_PER_MIN is requests per
    # client IP per minute; AI_DAILY_BUDGET_USD caps the last-24h OpenAI spend
    # recorded in llm_audit. A value <= 0 disables either guard.
    RATE_LIMIT_PER_MIN: int = 10
    AI_DAILY_BUDGET_USD: float = 2.0
    # Header the reverse proxy sets to the real client IP, e.g. "X-Real-IP" on
    # Railway. Empty = use the socket peer (correct only without a proxy).
    TRUSTED_PROXY_IP_HEADER: str = ""

    # Pipeline jobs (hydrate / fetch-telemetry / train) spawn subprocesses, so
    # they are off unless an admin token is configured. Callers send it as the
    # X-Admin-Token header.
    PIPELINE_ADMIN_TOKEN: str = ""
    PIPELINE_JOB_TIMEOUT_S: int = 3600
    # Lock file that keeps it to one job at a time across uvicorn workers in a
    # container. Empty -> <tempdir>/driver-dna-pipeline.lock.
    PIPELINE_LOCK_PATH: str = ""

    API_TITLE: str = "Driver DNA API"
    API_VERSION: str = "1.0.0"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.CORS_ORIGINS.split(",") if o.strip()]


settings = Settings()
