from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    anthropic_api_key: str = ""
    platform_name: str = "FinanceIntel"
    from_email: str = "intel@yourplatform.com"
    sec_user_agent: str = "FinanceIntel research@yourplatform.com"

    # Email
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""

    # Scheduler
    enable_scheduler: bool = False
    scan_hour: int = 6
    newsletter_hour: int = 7

    # External data
    fred_api_key: str = ""

    # Tiers
    free_tier_limit: int = 3

    class Config:
        env_file = ".env"


settings = Settings()
