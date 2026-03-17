"""
Signal endpoints — CRUD + bulk scan trigger.
"""
import json
import asyncio
import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from pydantic import BaseModel
from sqlalchemy import select, desc, delete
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
    source_url: str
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
        select(models.Signal, models.Company.ticker, models.FilingEvent.url)
        .join(models.Company)
        .outerjoin(models.FilingEvent, models.Signal.event_id == models.FilingEvent.id)
        .order_by(desc(models.Signal.created_at))
        .limit(limit)
    )
    if ticker:
        q = q.where(models.Company.ticker == ticker.upper())
    if direction:
        q = q.where(models.Signal.direction == direction)

    result = await db.execute(q)
    rows = result.all()
    return [_to_out(sig, t, url or "") for sig, t, url in rows]


@router.get("/{signal_id}", response_model=SignalOut)
async def get_signal(signal_id: int, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(models.Signal, models.Company.ticker, models.FilingEvent.url)
        .join(models.Company)
        .outerjoin(models.FilingEvent, models.Signal.event_id == models.FilingEvent.id)
        .where(models.Signal.id == signal_id)
    )
    row = result.one_or_none()
    if not row:
        raise HTTPException(status_code=404, detail="Signal not found")
    sig, ticker, url = row
    return _to_out(sig, ticker, url or "")


# ── Trigger scan ──────────────────────────────────────────────────────────────

@router.post("/scan")
async def trigger_scan(
    background_tasks: BackgroundTasks,
    days_back: int = 7,
):
    """Start a full data scan + analysis pipeline in the background."""
    background_tasks.add_task(_run_scan_background, days_back)
    return {"message": "Scan started — already-analyzed filings will be served from cache", "days_back": days_back}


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

        # Load successfully analyzed URLs — skip these on re-scan (already cached)
        success_result = await db.execute(
            select(models.FilingEvent.url)
            .join(models.Signal, models.Signal.event_id == models.FilingEvent.id)
            .where(models.Signal.confidence > 0)
        )
        seen_urls: set[str] = {row[0] for row in success_result.all()}

        # Load error signal records — these get wiped and re-analyzed on next scan
        error_result = await db.execute(
            select(models.FilingEvent.id, models.FilingEvent.url, models.Signal.id)
            .join(models.Signal, models.Signal.event_id == models.FilingEvent.id)
            .where(models.Signal.confidence == 0)
        )
        # url -> (filing_id, signal_id)
        error_filings: dict[str, tuple[int, int]] = {
            url: (fid, sid) for fid, url, sid in error_result.all()
        }

        analyzer = get_analyzer()
        new_signals = 0
        skipped = 0

        for event in events:
            company_id = company_map.get(event.ticker)
            if not company_id:
                continue

            # Skip if this URL was already successfully analyzed
            url_key = event.url[:999]
            if url_key in seen_urls:
                skipped += 1
                continue
            seen_urls.add(url_key)  # prevent duplicates within the same scan batch

            # If a previous run left an error signal for this URL, delete it before re-analyzing
            if url_key in error_filings:
                old_filing_id, old_signal_id = error_filings[url_key]
                await db.execute(delete(models.Signal).where(models.Signal.id == old_signal_id))
                await db.execute(delete(models.FilingEvent).where(models.FilingEvent.id == old_filing_id))
                await db.flush()
                logger.info("Cleared error signal for %s — will re-analyze", event.ticker)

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
        logger.info(
            "Scan complete: %d events → %d new signals, %d skipped (cached)",
            len(events), new_signals, skipped,
        )


# ── By-ticker bundle ──────────────────────────────────────────────────────────

@router.get("/by-ticker")
async def signals_by_ticker(db: AsyncSession = Depends(get_db)):
    """
    Returns signals grouped by ticker.
    Each group includes the latest direction, composite confidence,
    signal count per source, and all individual signals.
    """
    result = await db.execute(
        select(models.Signal, models.Company.ticker, models.FilingEvent.url)
        .join(models.Company)
        .outerjoin(models.FilingEvent, models.Signal.event_id == models.FilingEvent.id)
        .order_by(desc(models.Signal.created_at))
    )
    rows = result.all()

    # Group by ticker
    groups: dict[str, dict] = {}
    for sig, ticker, url in rows:
        if ticker not in groups:
            groups[ticker] = {
                "ticker": ticker,
                "signals": [],
                "source_counts": {},
                "bullish": 0,
                "bearish": 0,
                "neutral": 0,
            }
        g = groups[ticker]
        direction = sig.direction.value if hasattr(sig.direction, "value") else sig.direction
        g["signals"].append(_to_out(sig, ticker, url or ""))
        g[direction] = g.get(direction, 0) + 1
        src = sig.source_label or "unknown"
        g["source_counts"][src] = g["source_counts"].get(src, 0) + 1

    # Compute composite direction and confidence for each ticker
    bundled = []
    for g in groups.values():
        total = g["bullish"] + g["bearish"] + g["neutral"]
        if g["bullish"] >= g["bearish"] and g["bullish"] >= g["neutral"]:
            composite_dir = "bullish"
        elif g["bearish"] >= g["bullish"] and g["bearish"] >= g["neutral"]:
            composite_dir = "bearish"
        else:
            composite_dir = "neutral"

        avg_conf = (
            sum(s.confidence for s in g["signals"]) // total if total else 0
        )
        bundled.append({
            "ticker": g["ticker"],
            "composite_direction": composite_dir,
            "avg_confidence": avg_conf,
            "signal_count": total,
            "bullish_count": g["bullish"],
            "bearish_count": g["bearish"],
            "neutral_count": g["neutral"],
            "source_counts": g["source_counts"],
            "signals": [s.model_dump() for s in g["signals"]],
        })

    bundled.sort(key=lambda x: x["avg_confidence"], reverse=True)
    return bundled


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

def _to_out(sig: models.Signal, ticker: str, source_url: str) -> SignalOut:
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
        source_url=source_url,
        cost_usd=sig.cost_usd or 0.0,
        created_at=sig.created_at,
    )
