"""
FinanceIntel — AI-powered financial intelligence platform.
Entry point: uvicorn main:app --reload --port 8001
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from config import settings
from database import create_tables, AsyncSessionLocal
from models import Company
from sqlalchemy import select

from routers.signals import router as signals_router, _run_scan_background
from routers.newsletter import router as newsletter_router, _generate_background
from routers.subscribers import router as subscribers_router, companies_router
from agents.scheduler import start_scheduler, stop_scheduler

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ── Seeded companies ───────────────────────────────────────────────────────────

SEED_COMPANIES = [
    {"ticker": "AAPL",  "name": "Apple Inc.",                "cik": "320193",   "sector": "Technology"},
    {"ticker": "MSFT",  "name": "Microsoft Corporation",     "cik": "789019",   "sector": "Technology"},
    {"ticker": "NVDA",  "name": "NVIDIA Corporation",        "cik": "1045810",  "sector": "Technology"},
    {"ticker": "TSLA",  "name": "Tesla Inc.",                "cik": "1318605",  "sector": "Consumer"},
    {"ticker": "AMZN",  "name": "Amazon.com Inc.",           "cik": "1018724",  "sector": "Consumer"},
    {"ticker": "META",  "name": "Meta Platforms Inc.",       "cik": "1326801",  "sector": "Technology"},
    {"ticker": "GOOGL", "name": "Alphabet Inc.",             "cik": "1652044",  "sector": "Technology"},
    {"ticker": "JPM",   "name": "JPMorgan Chase & Co.",      "cik": "19617",    "sector": "Financial"},
    {"ticker": "GS",    "name": "Goldman Sachs Group Inc.",  "cik": "886982",   "sector": "Financial"},
    {"ticker": "NFLX",  "name": "Netflix Inc.",              "cik": "1065280",  "sector": "Technology"},
]


async def _seed_companies() -> None:
    async with AsyncSessionLocal() as db:
        result = await db.execute(select(Company))
        existing = result.scalars().all()
        if existing:
            return  # already seeded

        for c in SEED_COMPANIES:
            db.add(Company(
                ticker=c["ticker"],
                name=c["name"],
                cik=c["cik"],
                sector=c["sector"],
            ))
        await db.commit()
        logger.info("Seeded %d companies", len(SEED_COMPANIES))


# ── App lifecycle ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    await create_tables()
    await _seed_companies()
    start_scheduler(_run_scan_background, _generate_background)
    logger.info("FinanceIntel started — %s", settings.platform_name)
    yield
    stop_scheduler()


app = FastAPI(
    title="FinanceIntel API",
    description="AI-powered financial intelligence platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────────────────────────────

app.include_router(signals_router,     prefix="/api")
app.include_router(newsletter_router,  prefix="/api")
app.include_router(subscribers_router, prefix="/api")
app.include_router(companies_router,   prefix="/api")

# ── Static files ───────────────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "platform": settings.platform_name}
