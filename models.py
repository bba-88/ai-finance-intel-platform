import json
from datetime import datetime
from enum import Enum as PyEnum
from sqlalchemy import (
    Column, Integer, String, Float, Boolean, Text,
    DateTime, ForeignKey, Enum,
)
from sqlalchemy.orm import relationship
from database import Base


class SignalDirection(str, PyEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class SubscriberTier(str, PyEnum):
    FREE = "free"
    PRO = "pro"
    ENTERPRISE = "enterprise"


class DataSource(str, PyEnum):
    SEC_8K = "sec_8k"
    SEC_10K = "sec_10k"
    SEC_10Q = "sec_10q"
    SEC_FORM4 = "sec_form4"
    REDDIT = "reddit"
    RSS = "rss"
    EARNINGS = "earnings"
    MACRO = "macro"


# ── Companies ─────────────────────────────────────────────────────────────────

class Company(Base):
    __tablename__ = "companies"

    id = Column(Integer, primary_key=True, index=True)
    ticker = Column(String(10), unique=True, index=True, nullable=False)
    name = Column(String(200), nullable=False)
    cik = Column(String(20), unique=True, nullable=False)
    sector = Column(String(100), default="")
    active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    events = relationship("FilingEvent", back_populates="company", lazy="selectin")
    signals = relationship("Signal", back_populates="company", lazy="selectin")


# ── Raw ingested data ─────────────────────────────────────────────────────────

class FilingEvent(Base):
    __tablename__ = "filing_events"

    id = Column(Integer, primary_key=True, index=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    source = Column(Enum(DataSource), nullable=False)
    title = Column(String(500), default="")
    url = Column(String(1000), default="")
    raw_content = Column(Text, default="")
    filed_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    processed = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    company = relationship("Company", back_populates="events")
    signal = relationship("Signal", back_populates="event", uselist=False)


# ── Claude-generated signals ──────────────────────────────────────────────────

class Signal(Base):
    __tablename__ = "signals"

    id = Column(Integer, primary_key=True, index=True)
    company_id = Column(Integer, ForeignKey("companies.id"), nullable=False)
    event_id = Column(Integer, ForeignKey("filing_events.id"), nullable=True)
    direction = Column(Enum(SignalDirection), nullable=False)
    confidence = Column(Integer, default=50)   # 0-100
    summary = Column(Text, default="")
    key_insights = Column(Text, default="[]")  # JSON list[str]
    risk_factors = Column(Text, default="[]")  # JSON list[str]
    catalysts = Column(Text, default="[]")     # JSON list[str]
    source_label = Column(String(50), default="")
    claude_model = Column(String(50), default="")
    cost_usd = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)

    company = relationship("Company", back_populates="signals")
    event = relationship("FilingEvent", back_populates="signal")

    def insights_list(self) -> list[str]:
        try:
            return json.loads(self.key_insights)
        except Exception:
            return []

    def risks_list(self) -> list[str]:
        try:
            return json.loads(self.risk_factors)
        except Exception:
            return []

    def catalysts_list(self) -> list[str]:
        try:
            return json.loads(self.catalysts)
        except Exception:
            return []


# ── Generated newsletters ─────────────────────────────────────────────────────

class Newsletter(Base):
    __tablename__ = "newsletters"

    id = Column(Integer, primary_key=True, index=True)
    date = Column(String(20), nullable=False)  # YYYY-MM-DD
    title = Column(String(300), default="")
    content_free = Column(Text, default="")
    content_pro = Column(Text, default="")
    signal_count = Column(Integer, default=0)
    cost_usd = Column(Float, default=0.0)
    sent_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


# ── Subscribers ───────────────────────────────────────────────────────────────

class Subscriber(Base):
    __tablename__ = "subscribers"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String(300), unique=True, index=True, nullable=False)
    first_name = Column(String(100), default="")
    tier = Column(Enum(SubscriberTier), default=SubscriberTier.FREE)
    api_key = Column(String(64), unique=True, nullable=True)
    active = Column(Boolean, default=True)
    newsletters_received = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)


# ── Audit log ─────────────────────────────────────────────────────────────────

class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    action = Column(String(100), nullable=False)
    details = Column(Text, default="")
    cost_usd = Column(Float, default=0.0)
    duration_ms = Column(Integer, default=0)
    created_at = Column(DateTime, default=datetime.utcnow)
