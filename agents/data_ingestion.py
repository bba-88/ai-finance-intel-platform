"""
Data ingestion agents:
  - SEC8KIngester   : fetches recent 8-K filings from EDGAR for tracked companies
  - Form4Ingester   : fetches Form 4 insider transactions from EDGAR
  - RedditIngester  : pulls posts from r/investing and r/wallstreetbets
  - RSSIngester     : fetches financial news via Yahoo Finance RSS
  - FREDMacroFetcher: fetches macro indicators from FRED (St. Louis Fed)
"""
import re
import json
import asyncio
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

import httpx
import feedparser
from bs4 import BeautifulSoup

from config import settings

logger = logging.getLogger(__name__)

EDGAR_BASE = "https://data.sec.gov"
EDGAR_ARCHIVE = "https://www.sec.gov/Archives/edgar/data"
EDGAR_SEARCH = "https://efts.sec.gov/LATEST/search-index"

HEADERS = {
    "User-Agent": settings.sec_user_agent,
    "Accept-Encoding": "gzip, deflate",
}

REDDIT_HEADERS = {
    "User-Agent": "FinanceIntel/1.0 (research bot)",
}


@dataclass
class RawEvent:
    ticker: str
    cik: str
    source: str
    title: str
    url: str
    content: str
    filed_at: datetime
    metadata: dict = field(default_factory=dict)


# ── SEC EDGAR ─────────────────────────────────────────────────────────────────

class SEC8KIngester:
    """Fetches and parses recent 8-K filings from SEC EDGAR."""

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None

    async def _client_(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(headers=HEADERS, timeout=30)
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def fetch_recent_8k(
        self, ticker: str, cik: str, days_back: int = 7
    ) -> list[RawEvent]:
        """Return up to 5 recent 8-K events for a company."""
        client = await self._client_()
        cik_padded = cik.zfill(10)
        url = f"{EDGAR_BASE}/submissions/CIK{cik_padded}.json"

        try:
            resp = await client.get(url)
            resp.raise_for_status()
        except Exception as exc:
            logger.warning("EDGAR fetch failed for %s: %s", ticker, exc)
            return []

        data = resp.json()
        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        accessions = filings.get("accessionNumber", [])
        dates = filings.get("filingDate", [])
        primary_docs = filings.get("primaryDocument", [])
        descriptions = filings.get("primaryDocDescription", [])

        cutoff = datetime.utcnow() - timedelta(days=days_back)
        events: list[RawEvent] = []

        for form, accession, date_str, doc, desc in zip(
            forms, accessions, dates, primary_docs, descriptions
        ):
            if form != "8-K":
                continue
            try:
                filed_at = datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                continue
            if filed_at < cutoff:
                break  # results are newest-first

            # Throttle EDGAR requests
            await asyncio.sleep(0.12)  # ~8 req/sec

            content = await self._fetch_filing_text(
                client, cik, accession, doc
            )
            if not content:
                continue

            acc_dashes = accession.replace("-", "")
            filing_url = (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{int(cik)}/{acc_dashes}/{doc}"
            )

            events.append(
                RawEvent(
                    ticker=ticker,
                    cik=cik,
                    source="sec_8k",
                    title=f"{ticker} 8-K: {desc or 'Current Report'}",
                    url=filing_url,
                    content=content[:6000],  # cap at 6k chars for Claude
                    filed_at=filed_at,
                    metadata={"accession": accession, "form": form},
                )
            )

            if len(events) >= 5:
                break

        return events

    async def _fetch_filing_text(
        self,
        client: httpx.AsyncClient,
        cik: str,
        accession: str,
        doc: str,
    ) -> str:
        acc_dashes = accession.replace("-", "")
        url = f"{EDGAR_ARCHIVE}/{int(cik)}/{acc_dashes}/{doc}"
        try:
            resp = await client.get(url, timeout=20)
            resp.raise_for_status()
            ct = resp.headers.get("content-type", "")
            if "html" in ct:
                soup = BeautifulSoup(resp.text, "lxml")
                return soup.get_text(separator="\n", strip=True)[:6000]
            return resp.text[:6000]
        except Exception as exc:
            logger.debug("Filing text fetch failed %s: %s", url, exc)
            return ""


# ── SEC Form 4 (Insider Transactions) ────────────────────────────────────────

class Form4Ingester:
    """Fetches Form 4 insider transaction filings from SEC EDGAR."""

    def __init__(self) -> None:
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(headers=HEADERS, timeout=30)
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def fetch_recent_form4(
        self, ticker: str, cik: str, days_back: int = 7
    ) -> list[RawEvent]:
        """Return up to 5 recent Form 4 insider transactions for a company."""
        client = await self._get_client()
        cik_padded = cik.zfill(10)
        url = f"{EDGAR_BASE}/submissions/CIK{cik_padded}.json"

        try:
            resp = await client.get(url)
            resp.raise_for_status()
        except Exception as exc:
            logger.warning("EDGAR Form4 fetch failed for %s: %s", ticker, exc)
            return []

        data = resp.json()
        filings = data.get("filings", {}).get("recent", {})
        forms = filings.get("form", [])
        accessions = filings.get("accessionNumber", [])
        dates = filings.get("filingDate", [])
        primary_docs = filings.get("primaryDocument", [])

        cutoff = datetime.utcnow() - timedelta(days=days_back)
        events: list[RawEvent] = []

        for form, accession, date_str, doc in zip(forms, accessions, dates, primary_docs):
            if form != "4":
                continue
            try:
                filed_at = datetime.strptime(date_str, "%Y-%m-%d")
            except ValueError:
                continue
            if filed_at < cutoff:
                break

            await asyncio.sleep(0.12)

            content, summary = await self._parse_form4(client, cik, accession, doc)
            if not content:
                continue

            acc_dashes = accession.replace("-", "")
            filing_url = (
                f"https://www.sec.gov/Archives/edgar/data/"
                f"{int(cik)}/{acc_dashes}/{doc}"
            )

            events.append(
                RawEvent(
                    ticker=ticker,
                    cik=cik,
                    source="sec_form4",
                    title=f"{ticker} Form 4: {summary}",
                    url=filing_url,
                    content=content,
                    filed_at=filed_at,
                    metadata={"accession": accession, "form": "4"},
                )
            )

            if len(events) >= 5:
                break

        return events

    async def _parse_form4(
        self,
        client: httpx.AsyncClient,
        cik: str,
        accession: str,
        doc: str,
    ) -> tuple[str, str]:
        """Parse Form 4 XML; return (content_text, short_summary)."""
        acc_dashes = accession.replace("-", "")
        url = f"{EDGAR_ARCHIVE}/{int(cik)}/{acc_dashes}/{doc}"
        try:
            resp = await client.get(url, timeout=20)
            resp.raise_for_status()
        except Exception as exc:
            logger.debug("Form4 fetch failed %s: %s", url, exc)
            return "", ""

        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError:
            # Fall back to plain text
            text = resp.text[:3000]
            return text, "Insider Transaction"

        ns = {"": ""}  # Form 4 XML typically has no namespace

        def txt(tag: str) -> str:
            el = root.find(f".//{tag}")
            return el.text.strip() if el is not None and el.text else ""

        issuer = txt("issuerName") or txt("issuerTradingSymbol")
        reporter_name = txt("rptOwnerName")
        is_officer = txt("isOfficer") == "1"
        is_director = txt("isDirector") == "1"
        officer_title = txt("officerTitle")

        role = officer_title if officer_title else ("Officer" if is_officer else ("Director" if is_director else "Insider"))

        transactions: list[str] = []
        for tx in root.findall(".//nonDerivativeTransaction"):
            sec_title = (tx.find("securityTitle/value") or tx.find("securityTitle"))
            tx_date_el = (tx.find("transactionDate/value") or tx.find("transactionDate"))
            tx_code_el = (tx.find("transactionCoding/transactionCode") or tx.find("transactionCode"))
            shares_el = (tx.find("transactionAmounts/transactionShares/value") or tx.find("transactionShares/value"))
            price_el = (tx.find("transactionAmounts/transactionPricePerShare/value") or tx.find("transactionPricePerShare/value"))
            owned_el = (tx.find("postTransactionAmounts/sharesOwnedFollowingTransaction/value") or tx.find("sharesOwnedFollowingTransaction/value"))

            sec_name = sec_title.text.strip() if sec_title is not None and sec_title.text else "Common Stock"
            tx_date = tx_date_el.text.strip() if tx_date_el is not None and tx_date_el.text else ""
            tx_code = tx_code_el.text.strip() if tx_code_el is not None and tx_code_el.text else ""
            shares = shares_el.text.strip() if shares_el is not None and shares_el.text else "?"
            price = price_el.text.strip() if price_el is not None and price_el.text else "?"
            owned = owned_el.text.strip() if owned_el is not None and owned_el.text else "?"

            action = {"P": "Purchase", "S": "Sale", "A": "Award", "D": "Disposition", "M": "Option Exercise"}.get(tx_code, tx_code)
            try:
                total_val = f"${float(shares.replace(',','')) * float(price.replace(',','')):.0f}"
            except (ValueError, AttributeError):
                total_val = "N/A"

            transactions.append(
                f"{action} {shares} shares of {sec_name} @ ${price} on {tx_date} "
                f"(total ~{total_val}); post-transaction ownership: {owned} shares"
            )

        if not transactions:
            return "", ""

        content = (
            f"Issuer: {issuer}\n"
            f"Reporting Person: {reporter_name} ({role})\n\n"
            f"Transactions:\n" + "\n".join(f"  - {t}" for t in transactions)
        )
        summary = f"{reporter_name} ({role}) — {transactions[0][:80]}"
        return content, summary


# ── FRED Macro Fetcher ────────────────────────────────────────────────────────

FRED_SERIES = {
    "DGS10": "10-Year Treasury Yield (%)",
    "DGS2": "2-Year Treasury Yield (%)",
    "T10Y2Y": "10Y-2Y Yield Spread (bps)",
    "BAMLH0A0HYM2EY": "HY Credit Spread (bps)",
    "VIXCLS": "VIX Index",
    "CPIAUCSL": "CPI YoY % (latest)",
    "FEDFUNDS": "Fed Funds Rate (%)",
    "SP500": "S&P 500 Level",
}


class FREDMacroFetcher:
    """Fetches macro indicators from FRED (St. Louis Fed). No key required for most series."""

    FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

    async def fetch_macro_context(self) -> dict[str, str]:
        """
        Returns a dict of {label: value_str} for the latest available data point
        across all FRED_SERIES. Falls back to empty string on any fetch failure.
        Works without an API key using a fallback endpoint; uses key if configured.
        """
        results: dict[str, str] = {}

        async with httpx.AsyncClient(timeout=15) as client:
            tasks = {
                series_id: self._fetch_series(client, series_id)
                for series_id in FRED_SERIES
            }
            fetched = await asyncio.gather(*tasks.values(), return_exceptions=True)

        for series_id, value in zip(tasks.keys(), fetched):
            label = FRED_SERIES[series_id]
            if isinstance(value, Exception) or not value:
                results[label] = "N/A"
            else:
                results[label] = value

        return results

    async def _fetch_series(self, client: httpx.AsyncClient, series_id: str) -> str:
        params: dict = {
            "series_id": series_id,
            "sort_order": "desc",
            "limit": 1,
            "file_type": "json",
        }
        if settings.fred_api_key:
            params["api_key"] = settings.fred_api_key
        else:
            # Public endpoint — works for most series without key
            params["api_key"] = "demo"

        try:
            resp = await client.get(self.FRED_BASE, params=params)
            resp.raise_for_status()
            obs = resp.json().get("observations", [])
            if obs and obs[0].get("value") not in (".", None, ""):
                return obs[0]["value"]
        except Exception as exc:
            logger.debug("FRED fetch failed %s: %s", series_id, exc)
        return ""

    def format_for_prompt(self, macro: dict[str, str]) -> str:
        """Format macro data as a compact block for injection into prompts."""
        lines = ["## Live Macro Context (FRED, latest available data)"]
        for label, value in macro.items():
            if value and value != "N/A":
                lines.append(f"- {label}: {value}")
        return "\n".join(lines)


# ── Reddit ────────────────────────────────────────────────────────────────────

class RedditIngester:
    """Pulls posts from financial subreddits and detects ticker mentions."""

    SUBREDDITS = ["investing", "wallstreetbets", "stocks"]

    async def fetch_sentiment(
        self, tickers: list[str], limit: int = 25
    ) -> list[RawEvent]:
        """Return posts mentioning any of the given tickers."""
        events: list[RawEvent] = []
        ticker_set = {t.upper() for t in tickers}

        async with httpx.AsyncClient(
            headers=REDDIT_HEADERS, timeout=20, follow_redirects=True
        ) as client:
            for sub in self.SUBREDDITS:
                url = f"https://www.reddit.com/r/{sub}/hot.json?limit={limit}"
                try:
                    resp = await client.get(url)
                    if resp.status_code != 200:
                        continue
                    posts = resp.json()["data"]["children"]
                except Exception as exc:
                    logger.warning("Reddit fetch failed r/%s: %s", sub, exc)
                    continue

                for post in posts:
                    p = post["data"]
                    text = f"{p.get('title', '')} {p.get('selftext', '')}"
                    mentioned = self._find_tickers(text, ticker_set)
                    if not mentioned:
                        continue

                    ticker = next(iter(mentioned))
                    events.append(
                        RawEvent(
                            ticker=ticker,
                            cik="",
                            source="reddit",
                            title=p.get("title", "")[:200],
                            url=f"https://reddit.com{p.get('permalink', '')}",
                            content=text[:2000],
                            filed_at=datetime.utcfromtimestamp(
                                p.get("created_utc", 0)
                            ),
                            metadata={
                                "score": p.get("score", 0),
                                "num_comments": p.get("num_comments", 0),
                                "subreddit": sub,
                            },
                        )
                    )

        return events

    @staticmethod
    def _find_tickers(text: str, ticker_set: set[str]) -> set[str]:
        words = re.findall(r"\b[A-Z]{2,5}\b", text)
        return {w for w in words if w in ticker_set}


# ── RSS / Yahoo Finance ───────────────────────────────────────────────────────

class RSSIngester:
    """Fetches news via Yahoo Finance RSS feeds."""

    async def fetch_news(
        self, tickers: list[str], max_per_ticker: int = 3
    ) -> list[RawEvent]:
        events: list[RawEvent] = []

        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            for ticker in tickers:
                url = (
                    f"https://feeds.finance.yahoo.com/rss/2.0/headline"
                    f"?s={ticker}&region=US&lang=en-US"
                )
                try:
                    resp = await client.get(url)
                    feed = feedparser.parse(resp.text)
                except Exception as exc:
                    logger.warning("RSS fetch failed %s: %s", ticker, exc)
                    continue

                for entry in feed.entries[:max_per_ticker]:
                    filed_at = datetime.utcnow()
                    if hasattr(entry, "published_parsed") and entry.published_parsed:
                        filed_at = datetime(*entry.published_parsed[:6])

                    summary = getattr(entry, "summary", "") or ""
                    # strip HTML
                    clean = BeautifulSoup(summary, "lxml").get_text(" ", strip=True)

                    events.append(
                        RawEvent(
                            ticker=ticker,
                            cik="",
                            source="rss",
                            title=getattr(entry, "title", "")[:200],
                            url=getattr(entry, "link", ""),
                            content=clean[:2000],
                            filed_at=filed_at,
                        )
                    )

        return events


# ── Convenience facade ────────────────────────────────────────────────────────

class DataIngestionPipeline:
    """Orchestrates all ingesters and deduplicates results."""

    def __init__(self) -> None:
        self.sec = SEC8KIngester()
        self.form4 = Form4Ingester()
        self.reddit = RedditIngester()
        self.rss = RSSIngester()

    async def run(
        self,
        companies: list[dict],  # [{"ticker": "AAPL", "cik": "320193"}, ...]
        days_back: int = 7,
        include_reddit: bool = True,
        include_rss: bool = True,
        include_form4: bool = True,
    ) -> list[RawEvent]:
        tickers = [c["ticker"] for c in companies]

        tasks = [
            self.sec.fetch_recent_8k(c["ticker"], c["cik"], days_back)
            for c in companies
        ]
        if include_form4:
            tasks.extend(
                self.form4.fetch_recent_form4(c["ticker"], c["cik"], days_back)
                for c in companies
            )
        if include_reddit:
            tasks.append(self.reddit.fetch_sentiment(tickers))
        if include_rss:
            tasks.append(self.rss.fetch_news(tickers))

        results = await asyncio.gather(*tasks, return_exceptions=True)

        events: list[RawEvent] = []
        seen_urls: set[str] = set()

        for result in results:
            if isinstance(result, Exception):
                logger.warning("Ingestion task failed: %s", result)
                continue
            for event in result:
                if event.url and event.url in seen_urls:
                    continue
                seen_urls.add(event.url)
                events.append(event)

        await self.sec.close()
        await self.form4.close()
        return sorted(events, key=lambda e: e.filed_at, reverse=True)
