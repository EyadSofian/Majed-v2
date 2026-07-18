from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All config comes from env vars (.env locally, Railway variables in prod).

    Demo-friendly: only OPENAI_API_KEY is really needed. Pinecone / Odoo /
    Postgres are optional — when absent the app runs in DEMO mode (built-in
    catalog + in-memory memory) so it boots on Railway with a single key.
    """
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---- LLM (OpenAI) ----
    openai_api_key: str = ""               # empty -> app boots, chat runs in MOCK mode
    agent_model: str = "gpt-4o-mini"       # set to a model YOUR OpenAI key can access
    router_model: str = "gpt-4o-mini"      # cheap intent/format/summaries
    embed_model: str = "text-embedding-3-large"   # 3072 dims
    embed_dim: int = 3072

    # ---- Pinecone (optional hot read layer) ----
    pinecone_api_key: str = ""             # empty -> demo catalog fallback
    pinecone_index: str = "engosoft-courses"
    pinecone_namespace: str = "prod"

    # ---- Odoo 17 (optional source of truth) ----
    odoo_url: str = "https://engosoft.com"
    odoo_db: str = "EngoSoft"
    odoo_uid: int = 15577
    odoo_api_key: str = ""                  # empty -> live-price/checkout/lead use demo values
    odoo_course_model: str = "product.template"    # product.template vs slide.channel
    sales_advisor_id: int = 2                       # Majid (Odoo CRM)

    # ---- Checkout (Odoo eCommerce) ----
    shop_base: str = "https://engosoft.com"

    # ---- Chatwoot (optional HITL handoff) ----
    chatwoot_url: str = "https://chat.engosoft.com"
    chatwoot_account_id: int = 1
    chatwoot_inbox_id: int = 1
    chatwoot_api_token: str = ""

    # ---- State / memory ----
    database_url: str = ""                  # empty -> in-memory (MemorySaver); set on Railway to persist
    jwt_secret: str = "change-me"
    guest_rate_per_min: int = 20            # fixes Fahym's open-endpoint gap

    # ---- Server / demo ----
    port: int = 8080                        # Railway overrides via $PORT
    cors_origins: str = "*"                 # comma-separated list, or "*" for the demo
    mock_llm: bool = False                  # force scripted replies (no OpenAI call)
    bot_name: str = "ماجد"

    # ---- derived helpers ----
    @property
    def has_pinecone(self) -> bool:
        return bool(self.pinecone_api_key)

    @property
    def has_odoo(self) -> bool:
        return bool(self.odoo_api_key)

    @property
    def use_mock(self) -> bool:
        """Scripted demo replies when explicitly asked, or when no OpenAI key."""
        return self.mock_llm or not self.openai_api_key

    @property
    def cors_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
