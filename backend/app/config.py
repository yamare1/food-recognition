from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables (or a .env file)."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "mysql+pymysql://food:food@127.0.0.1:3306/food"

    # Which image classifier to use:
    #   "efficientnet" - EfficientNet-B0 fine-tuned on Food-101 (weights at MODEL_PATH)
    #   "hf"           - a Food-101 checkpoint from the Hugging Face Hub (HF_MODEL_ID)
    #   "stub"         - deterministic fake classifier, for tests and local UI work only
    classifier: str = "efficientnet"
    model_path: str = "weights/efficientnet_b0_food101.pth"
    hf_model_id: str = "nateraw/food"

    # Optional: if set, /api/ask answers with an LLM grounded in the nutrition facts.
    openai_api_key: str | None = None
    openai_model: str = "gpt-4o-mini"

    cors_origins: str = "http://localhost:5173"
    max_upload_mb: int = 8

    @field_validator("database_url")
    @classmethod
    def use_pymysql_driver(cls, url: str) -> str:
        # Hosts like Railway hand out plain mysql:// URLs; SQLAlchemy needs the driver named.
        return "mysql+pymysql://" + url.removeprefix("mysql://") if url.startswith("mysql://") else url

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
