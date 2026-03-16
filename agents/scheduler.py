"""
APScheduler-based background scheduler.
Runs the scan + newsletter pipeline on a configurable daily schedule.
"""
import logging
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from config import settings

logger = logging.getLogger(__name__)
_scheduler: AsyncIOScheduler | None = None


def get_scheduler() -> AsyncIOScheduler:
    global _scheduler
    if _scheduler is None:
        _scheduler = AsyncIOScheduler(timezone="UTC")
    return _scheduler


def start_scheduler(scan_fn, newsletter_fn) -> None:
    """
    scan_fn      : async callable — runs daily data scan
    newsletter_fn: async callable — generates daily newsletter
    """
    if not settings.enable_scheduler:
        logger.info("Scheduler disabled (ENABLE_SCHEDULER=false)")
        return

    scheduler = get_scheduler()

    scheduler.add_job(
        scan_fn,
        CronTrigger(hour=settings.scan_hour, minute=0, timezone="UTC"),
        id="daily_scan",
        replace_existing=True,
    )
    scheduler.add_job(
        newsletter_fn,
        CronTrigger(hour=settings.newsletter_hour, minute=0, timezone="UTC"),
        id="daily_newsletter",
        replace_existing=True,
    )

    scheduler.start()
    logger.info(
        "Scheduler started: scan @ %d:00 UTC, newsletter @ %d:00 UTC",
        settings.scan_hour,
        settings.newsletter_hour,
    )


def stop_scheduler() -> None:
    if _scheduler and _scheduler.running:
        _scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped")
