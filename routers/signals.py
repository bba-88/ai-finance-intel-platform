"""
Signal endpoints — CRUD + bulk scan trigger.
"""
import json
import asyncio
import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

import models
from database import get_db, AsyncSessionLocal
from agents.data_ingestion import DataIngestionPipeline
from agents.analyzer import get_analyzer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/signals", tags=["signals"])


class SignalOut(BaseModel):
    id: int
    ticker: str
    direction: str
    confidence: int
    summary: str
    key_insights: list[str]
    risk_factors: list[str]
    catalysts: list[str]
    source_label: str
    cost_usd: float
    created_at: datetime

    class Config:
        from_attributes = True


# ── List signals ──────────────────────────────────────────────────────────────

@router.get("/", response_model=list[SignalOut])
async def list_signals(
    limit: int = 50,
    ticker: str | None = None,
    direction: str | None = None,
    db: AsyncSession = Depends(get_db),
):
    q = (
        select(models.Signal, models.Company.ticker)
        .join(models.Company)
        .order_by(desc(models.Signal.created_at))
        .limit(limit)
    )
    if ticker:
        q = q.where(models.Company.ticker == ticker.upper())
    if direction:
        q = q.where(models.Signal.direction == direction)

    result = await db.execute(q)
    rows = result.all()
    return [_to_out(sig, t) for sig, t in rows]


@router.get("/{signal_id}", response_model=SignalOut)
async def get_signal(signal_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(models.Signal, models.Company.ticker)
        .join(models.Company)
        .where(models.Signal.id == signal_id)
    )
    row = result.one_or_none()
    if not row:
        raise HTTPException(status_code=404, detail="Signal not found")
    sig, ticker = row
    return _to_out(sig, ticker)


# ── Trigger scan ──────────────────────────────────────────────────────────────

@router.post("/scan")
async def trigger_scan(
    background_tasks: BackgroundTasks,
    days_back: int = 7,
):
    """Start a full data scan + analysis pipeline in the background."""
    background_tasks.add_task(_run_scan_background, days_back)
    return {"message": "Scan started", "days_back": days_back}


async def _run_scan_background(days_back: int) -> None:
    async with AsyncSessionLocal() as db:
        # Load active companies
        result = await db.execute(
            select(models.Company).where(models.Company.active == True)
        )
        companies = result.scalars().all()
        if not companies:
            logger.warning("No companies in DB — seed companies first")
            return

        company_list = [{"ticker": c.ticker, "cik": c.cik} for c in companies]
        company_map = {c.ticker: c.id for c in companies}

        # Ingest raw events
        pipeline = DataIngestionPipeline()
        events = await pipeline.run(company_list, days_back=days_back)

        if not events:
            logger.info("Scan found no new events")
            return

        analyzer = get_analyzer()
        new_signals = 0

        for event in events:
            # Check duplicate (same company + same day from same source)
            company_id = company_map.get(event.ticker)
            if not company_id:
                continue

            # Store raw event
            filing = models.FilingEvent(
                company_id=company_id,
                source=models.DataSource(event.source),
                title=event.title[:499],
                url=event.url[:999],
                raw_content=event.content[:10000],
                filed_at=event.filed_at,
                processed=False,
            )
            db.add(filing)
            await db.flush()

            # Analyze with Claude
            result_dict = await analyzer.analyze(event)

            signal = models.Signal(
                company_id=company_id,
                event_id=filing.id,
                direction=models.SignalDirection(result_dict["direction"]),
                confidence=result_dict["confidence"],
                summary=result_dict["summary"],
                key_insights=json.dumps(result_dict.get("key_insights", [])),
                risk_factors=json.dumps(result_dict.get("risk_factors", [])),
                catalysts=json.dumps(result_dict.get("catalysts", [])),
                source_label=event.source,
                claude_model=result_dict.get("claude_model", ""),
                cost_usd=result_dict.get("cost_usd", 0.0),
            )
            db.add(signal)
            filing.processed = True
            new_signals += 1

            # Log audit
            db.add(models.AuditLog(
                action="signal_generated",
                details=f"{event.ticker} | {event.source} | {result_dict['direction']}",
                cost_usd=result_dict.get("cost_usd", 0.0),
                duration_ms=result_dict.get("duration_ms", 0),
            ))

        await db.commit()
        logger.info("Scan complete: %d events → %d signals", len(events), new_signals)


# ── Stats ─────────────────────────────────────────────────────────────────────

@router.get("/stats/summary")
async def stats_summary(db: AsyncSession = Depends(get_db)):
    total_result = await db.execute(select(models.Signal))
    signals = total_result.scalars().all()

    bullish = sum(1 for s in signals if s.direction == models.SignalDirection.BULLISH)
    bearish = sum(1 for s in signals if s.direction == models.SignalDirection.BEARISH)
    neutral = len(signals) - bullish - bearish
    total_cost = sum(s.cost_usd or 0 for s in signals)

    companies_result = await db.execute(
        select(models.Company).where(models.Company.active == True)
    )
    companies = companies_result.scalars().all()

    newsletter_result = await db.execute(select(models.Newsletter))
    newsletters = newsletter_result.scalars().all()

    subs_result = await db.execute(
        select(models.Subscriber).where(models.Subscriber.active == True)
    )
    subscribers = subs_result.scalars().all()

    return {
        "total_signals": len(signals),
        "bullish": bullish,
        "bearish": bearish,
        "neutral": neutral,
        "companies_tracked": len(companies),
        "newsletters_generated": len(newsletters),
        "active_subscribers": len(subscribers),
        "total_cost_usd": round(total_cost, 4),
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_out(sig: models.Signal, ticker: str) -> SignalOut:
    return SignalOut(
        id=sig.id,
        ticker=ticker,
        direction=sig.direction.value if hasattr(sig.direction, "value") else sig.direction,
        confidence=sig.confidence,
        summary=sig.summary,
        key_insights=sig.insights_list(),
        risk_factors=sig.risks_list(),
        catalysts=sig.catalysts_list() if hasattr(sig, "catalysts_list") else [],
        source_label=sig.source_label or "",
        cost_usd=sig.cost_usd or 0.0,
        created_at=sig.created_at,
    )
