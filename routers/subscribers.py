"""
Subscriber management — signup, tier management, API key generation.
"""
import secrets
import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

import models
from database import get_db

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/subscribers", tags=["subscribers"])


class SubscriberCreate(BaseModel):
    email: str
    first_name: str = ""
    tier: str = "free"

    @field_validator("email")
    @classmethod
    def normalise_email(cls, v: str) -> str:
        v = v.strip().lower()
        if "@" not in v:
            raise ValueError("Invalid email")
        return v

    @field_validator("tier")
    @classmethod
    def validate_tier(cls, v: str) -> str:
        valid = {"free", "pro", "enterprise"}
        if v not in valid:
            raise ValueError(f"Tier must be one of {valid}")
        return v


class SubscriberOut(BaseModel):
    id: int
    email: str
    first_name: str
    tier: str
    api_key: str | None
    newsletters_received: int
    created_at: datetime

    class Config:
        from_attributes = True


# ── CRUD ──────────────────────────────────────────────────────────────────────

@router.get("/", response_model=list[SubscriberOut])
async def list_subscribers(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(models.Subscriber).where(models.Subscriber.active == True)
    )
    subs = result.scalars().all()
    return [_to_out(s) for s in subs]


@router.post("/", response_model=SubscriberOut, status_code=201)
async def create_subscriber(
    data: SubscriberCreate, db: AsyncSession = Depends(get_db)
):
    existing = await db.execute(
        select(models.Subscriber).where(models.Subscriber.email == data.email)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Email already registered")

    api_key = None
    if data.tier in ("pro", "enterprise"):
        api_key = secrets.token_urlsafe(32)

    sub = models.Subscriber(
        email=data.email,
        first_name=data.first_name,
        tier=models.SubscriberTier(data.tier),
        api_key=api_key,
    )
    db.add(sub)
    await db.commit()
    await db.refresh(sub)
    return _to_out(sub)


@router.patch("/{subscriber_id}/upgrade")
async def upgrade_tier(
    subscriber_id: int,
    tier: str,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(models.Subscriber).where(models.Subscriber.id == subscriber_id)
    )
    sub = result.scalar_one_or_none()
    if not sub:
        raise HTTPException(status_code=404, detail="Subscriber not found")

    sub.tier = models.SubscriberTier(tier)
    if tier in ("pro", "enterprise") and not sub.api_key:
        sub.api_key = secrets.token_urlsafe(32)
    await db.commit()
    return {"message": f"Upgraded to {tier}", "api_key": sub.api_key}


@router.delete("/{subscriber_id}")
async def deactivate_subscriber(
    subscriber_id: int, db: AsyncSession = Depends(get_db)
):
    result = await db.execute(
        select(models.Subscriber).where(models.Subscriber.id == subscriber_id)
    )
    sub = result.scalar_one_or_none()
    if not sub:
        raise HTTPException(status_code=404, detail="Subscriber not found")
    sub.active = False
    await db.commit()
    return {"message": "Subscriber deactivated"}


# ── Companies management ──────────────────────────────────────────────────────

companies_router = APIRouter(prefix="/companies", tags=["companies"])


class CompanyCreate(BaseModel):
    ticker: str
    name: str
    cik: str
    sector: str = ""

    @field_validator("ticker")
    @classmethod
    def upper_ticker(cls, v: str) -> str:
        return v.strip().upper()

    @field_validator("cik")
    @classmethod
    def strip_cik(cls, v: str) -> str:
        return v.strip().lstrip("0") or v.strip()


@companies_router.get("/")
async def list_companies(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(models.Company).where(models.Company.active == True)
    )
    companies = result.scalars().all()
    return [
        {
            "id": c.id,
            "ticker": c.ticker,
            "name": c.name,
            "cik": c.cik,
            "sector": c.sector,
        }
        for c in companies
    ]


@companies_router.post("/", status_code=201)
async def add_company(data: CompanyCreate, db: AsyncSession = Depends(get_db)):
    existing = await db.execute(
        select(models.Company).where(models.Company.ticker == data.ticker)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Company already tracked")

    company = models.Company(
        ticker=data.ticker,
        name=data.name,
        cik=data.cik,
        sector=data.sector,
    )
    db.add(company)
    await db.commit()
    await db.refresh(company)
    return {"id": company.id, "ticker": company.ticker, "name": company.name}


@companies_router.delete("/{company_id}")
async def remove_company(company_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(models.Company).where(models.Company.id == company_id)
    )
    company = result.scalar_one_or_none()
    if not company:
        raise HTTPException(status_code=404, detail="Company not found")
    company.active = False
    await db.commit()
    return {"message": "Company removed from tracking"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_out(s: models.Subscriber) -> SubscriberOut:
    return SubscriberOut(
        id=s.id,
        email=s.email,
        first_name=s.first_name or "",
        tier=s.tier.value if hasattr(s.tier, "value") else s.tier,
        api_key=s.api_key,
        newsletters_received=s.newsletters_received or 0,
        created_at=s.created_at,
    )
