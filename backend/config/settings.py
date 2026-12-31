from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).parent.parent / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "ML Assistant API"
    app_version: str = "0.1.0"
    debug: bool = Field(default=False, alias="DEBUG")
    host: str = Field(default="127.0.0.1", alias="HOST")
    port: int = Field(default=8000, alias="PORT")

    # Database (defaults to SQLite so the platform runs fully offline/locally for testing
    # without Postgres or any cloud dependency; set DATABASE_URL to a Postgres DSN to use one).
    database_url: str = Field(
        default="sqlite+aiosqlite:///./automl_app.db",
        alias="DATABASE_URL",
    )
    database_pool_size: int = Field(default=10, alias="DATABASE_POOL_SIZE")
    database_max_overflow: int = Field(default=20, alias="DATABASE_MAX_OVERFLOW")

    # Security
    secret_key: str = Field(default="dev-secret-key-change-in-production", alias="SECRET_KEY")
    algorithm: str = "HS256"
    access_token_expire_minutes: int = Field(default=30, alias="ACCESS_TOKEN_EXPIRE_MINUTES")

    # CORS
    cors_origins: list[str] = Field(
        default=["http://localhost:3000", "http://localhost:8080"],
        alias="CORS_ORIGINS",
    )

    # File storage
    upload_dir: str = Field(default="./uploads", alias="UPLOAD_DIR")
    max_file_size_mb: int = Field(default=100, alias="MAX_FILE_SIZE_MB")

    # ML
    experiment_timeout_seconds: int = Field(default=300, alias="EXPERIMENT_TIMEOUT_SECONDS")
    max_concurrent_experiments: int = Field(default=3, alias="MAX_CONCURRENT_EXPERIMENTS")

    # Redis (only used by the optional Celery path; the AutoML engine runs locally)
    redis_host: str = Field(default="localhost", alias="REDIS_HOST")
    redis_port: int = Field(default=6379, alias="REDIS_PORT")

    # ===== Interactive AutoML & Multi-Agent Engine =====
    # Working/artifact directories
    automl_output_dir: str = Field(default="./automl_outputs", alias="AUTOML_OUTPUT_DIR")
    upload_dir: str = Field(default="./uploads", alias="UPLOAD_DIR")

    # Central Single-Source-Of-Truth dataset store (DuckDB preferred, SQLite fallback)
    central_store_path: str = Field(
        default="./automl_outputs/central_store.duckdb", alias="CENTRAL_STORE_PATH"
    )
    central_store_in_memory: bool = Field(default=False, alias="CENTRAL_STORE_IN_MEMORY")

    # MLflow (local file tracking by default -> no cloud)
    mlflow_tracking_uri: str = Field(default="./mlruns", alias="MLFLOW_TRACKING_URI")
    mlflow_experiment_name: str = Field(
        default="interactive_automl", alias="MLFLOW_EXPERIMENT_NAME"
    )

    # Free cloud inference or local inference. Model IDs stay operator-configured because
    # each provider's current free-tier catalog and quota can change.
    llm_provider: str = Field(default="local", alias="LLM_PROVIDER")
    llm_fallback_provider: str = Field(default="none", alias="LLM_FALLBACK_PROVIDER")
    cloudflare_account_id: str = Field(default="", alias="CLOUDFLARE_ACCOUNT_ID")
    cloudflare_api_token: str = Field(default="", alias="CLOUDFLARE_API_TOKEN")
    cloudflare_model: str = Field(default="", alias="CLOUDFLARE_MODEL")
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="", alias="GROQ_MODEL")
    nvidia_api_key: str = Field(default="", alias="NVIDIA_API_KEY")
    nvidia_model: str = Field(default="", alias="NVIDIA_MODEL")
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11436",
        validation_alias=AliasChoices("LOCAL_LLM_BASE_URL", "OLLAMA_BASE_URL"),
    )
    ollama_model: str = Field(
        default="llama3.2:3b",
        validation_alias=AliasChoices("LOCAL_LLM_MODEL", "OLLAMA_MODEL"),
    )
    llm_timeout_seconds: float = Field(default=25.0, alias="LLM_TIMEOUT")
    llm_max_retries: int = Field(default=1, alias="LLM_MAX_RETRIES")
    llm_retry_max_wait_seconds: float = Field(default=2.0, alias="LLM_RETRY_MAX_WAIT_SECONDS")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")
    llm_max_output_tokens: int = Field(default=512, alias="LLM_MAX_TOKENS")
    llm_structured_max_tokens: int = Field(default=2048, alias="LLM_STRUCTURED_MAX_TOKENS", ge=256, le=8192)
    llm_streaming: bool = Field(default=True, alias="LLM_STREAMING")
    llm_max_input_chars: int = Field(default=8_000, alias="LLM_MAX_INPUT_CHARS")
    llm_rate_limit_requests: int = Field(default=12, alias="LLM_RATE_LIMIT_REQUESTS")
    llm_rate_limit_window_seconds: int = Field(default=60, alias="LLM_RATE_LIMIT_WINDOW_SECONDS")
    llm_rate_limit_daily: int = Field(default=100, alias="LLM_RATE_LIMIT_DAILY")

    @field_validator("llm_provider")
    @classmethod
    def normalize_llm_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"cloudflare", "groq", "ollama", "local"}:
            raise ValueError("LLM_PROVIDER must be cloudflare, groq, ollama, or local")
        return value

    @field_validator("llm_fallback_provider")
    @classmethod
    def normalize_llm_fallback_provider(cls, value: str) -> str:
        value = value.strip().lower()
        if value not in {"cloudflare", "groq", "ollama", "local", "none"}:
            raise ValueError("LLM_FALLBACK_PROVIDER must be cloudflare, groq, ollama, local, or none")
        return value

    @field_validator("llm_timeout_seconds")
    @classmethod
    def valid_llm_timeout(cls, value: float) -> float:
        if value <= 0 or value > 180:
            raise ValueError("LLM_TIMEOUT must be between 0 and 180 seconds")
        return value

    @field_validator("llm_max_retries")
    @classmethod
    def valid_llm_retries(cls, value: int) -> int:
        if value < 0 or value > 3:
            raise ValueError("LLM_MAX_RETRIES must be between 0 and 3")
        return value

    @field_validator("llm_retry_max_wait_seconds")
    @classmethod
    def valid_llm_retry_wait(cls, value: float) -> float:
        if value < 0 or value > 10:
            raise ValueError("LLM_RETRY_MAX_WAIT_SECONDS must be between 0 and 10 seconds")
        return value

    @field_validator("llm_max_output_tokens")
    @classmethod
    def valid_llm_output_tokens(cls, value: int) -> int:
        if value < 1 or value > 8192:
            raise ValueError("LLM_MAX_TOKENS must be between 1 and 8192")
        return value

    @field_validator("llm_temperature")
    @classmethod
    def valid_llm_temperature(cls, value: float) -> float:
        if value < 0 or value > 2:
            raise ValueError("LLM_TEMPERATURE must be between 0 and 2")
        return value

    @field_validator("llm_max_input_chars")
    @classmethod
    def valid_llm_input_limit(cls, value: int) -> int:
        if value < 1 or value > 50_000:
            raise ValueError("LLM_MAX_INPUT_CHARS must be between 1 and 50000")
        return value

    @field_validator(
        "llm_rate_limit_requests", "llm_rate_limit_window_seconds", "llm_rate_limit_daily"
    )
    @classmethod
    def valid_llm_rate_limit(cls, value: int) -> int:
        if value < 1:
            raise ValueError("LLM rate-limit values must be at least 1")
        return value

    # Paper research & knowledge retrieval (HTTP-based, no MCP daemon required)
    semantic_scholar_api_key: str = Field(default="", alias="SEMANTIC_SCHOLAR_API_KEY")
    arxiv_mcp_server_url: str = Field(
        default="http://localhost:8000/mcp/arxiv", alias="ARXIV_MCP_SERVER_URL"
    )
    research_request_timeout: int = Field(default=12, alias="RESEARCH_REQUEST_TIMEOUT")
    enable_offline_paper_bank: bool = Field(default=True, alias="ENABLE_OFFLINE_PAPER_BANK")

    # AutoML run control
    automl_max_iterations: int = Field(default=12, alias="AUTOML_MAX_ITERATIONS")
    automl_default_max_rows: int = Field(default=50_000, alias="AUTOML_DEFAULT_MAX_ROWS")
    automl_default_metric: str = Field(default="accuracy", alias="AUTOML_DEFAULT_METRIC")
    automl_default_target_value: float = Field(default=0.85, alias="AUTOML_DEFAULT_TARGET_VALUE")
    automl_metric_direction: str = Field(default="maximize", alias="AUTOML_METRIC_DIRECTION")
    automl_feature_engineering_every_n: int = Field(
        default=2, alias="AUTOML_FEATURE_ENGINEERING_EVERY_N"
    )
    automl_test_size: float = Field(default=0.2, alias="AUTOML_TEST_SIZE")
    automl_model_time_budget: int = Field(default=45, alias="AUTOML_MODEL_TIME_BUDGET")

    # Intelligent Mode: Use AI reasoning instead of rule-based logic
    intelligent_mode: bool = Field(default=False, alias="INTELLIGENT_MODE")

    # Kaggle connector (optional; only used when credentials supplied)
    kaggle_username: str = Field(default="", alias="KAGGLE_USERNAME")
    kaggle_key: str = Field(default="", alias="KAGGLE_KEY")
    huggingface_token: str = Field(default="", alias="HUGGINGFACE_TOKEN")

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(default="json", alias="LOG_FORMAT")


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
