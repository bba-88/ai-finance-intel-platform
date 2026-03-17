"""
Newsletter endpoints — generate, list, preview.
"""
import json
import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

import models
from database import get_db, AsyncSessionLocal
from agents.newsletter_gen import get_newsletter_generator
from agents.data_ingestion import FREDMacroFetcher

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/newsletter", tags=["newsletter"])


class NewsletterOut(BaseModel):
    id: int
    date: str
    title: str
    signal_count: int
    cost_usd: float
    sent_at: datetime | None
    created_at: datetime

    class Config:
        from_attributes = True


class NewsletterDetail(NewsletterOut):
    content_free: str
    content_pro: str


# ── List newsletters ──────────────────────────────────────────────────────────

@router.get("/", response_model=list[NewsletterOut])
async def list_newsletters(
    limit: int = 20,
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(models.Newsletter).order_by(desc(models.Newsletter.created_at)).limit(limit)
    )
    return result.scalars().all()


@router.get("/{newsletter_id}", response_model=NewsletterDetail)
async def get_newsletter(newsletter_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(models.Newsletter).where(models.Newsletter.id == newsletter_id)
    )
    nl = result.scalar_one_or_none()
    if not nl:
        raise HTTPException(status_code=404, detail="Newsletter not found")
    return nl


@router.get("/latest/preview")
async def latest_preview(
    tier: str = "free",
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(models.Newsletter).order_by(desc(models.Newsletter.created_at)).limit(1)
    )
    nl = result.scalar_one_or_none()
    if not nl:
        raise HTTPException(status_code=404, detail="No newsletters generated yet")

    content = nl.content_pro if tier == "pro" else nl.content_free
    return {
        "id": nl.id,
        "date": nl.date,
        "title": nl.title,
        "tier": tier,
        "content": content,
        "signal_count": nl.signal_count,
    }


# ── Generate ──────────────────────────────────────────────────────────────────

@router.post("/generate")
async def generate_newsletter(background_tasks: BackgroundTasks):
    """Trigger newsletter generation in the background."""
    background_tasks.add_task(_generate_background)
    return {"message": "Newsletter generation started"}


async def _generate_background() -> None:
    async with AsyncSessionLocal() as db:
        # Pull today's signals (last 24h)
        result = await db.execute(
            select(models.Signal, models.Company.ticker)
            .join(models.Company)
            .order_by(desc(models.Signal.created_at))
            .limit(20)
        )
        rows = result.all()

        signals_data = [
            {
                "ticker": ticker,
                "direction": sig.direction.value if hasattr(sig.direction, "value") else str(sig.direction),
                "confidence": sig.confidence,
                "summary": sig.summary,
                "key_insights": sig.insights_list(),
                "risk_factors": sig.risks_list(),
            }
            for sig, ticker in rows
        ]

        # Fetch live macro context from FRED
        macro_context: dict[str, str] = {}
        try:
            macro_context = await FREDMacroFetcher().fetch_macro_context()
            logger.info("FRED macro context fetched: %d indicators", len(macro_context))
        except Exception as exc:
            logger.warning("FRED fetch failed, proceeding without macro context: %s", exc)

        generator = get_newsletter_generator()
        nl_result = await generator.generate(signals_data, macro_context=macro_context)

        newsletter = models.Newsletter(
            date=nl_result.date,
            title=nl_result.title,
            content_free=nl_result.content_free,
            content_pro=nl_result.content_pro,
            signal_count=nl_result.signal_count,
            cost_usd=nl_result.cost_usd,
        )
        db.add(newsletter)
        db.add(models.AuditLog(
            action="newsletter_generated",
            details=f"date={nl_result.date} signals={nl_result.signal_count}",
            cost_usd=nl_result.cost_usd,
        ))
        await db.commit()
        logger.info("Newsletter generated: %s (cost: $%.4f)", nl_result.title, nl_result.cost_usd)
