"""
Claude-powered analysis agent.
Takes a raw FilingEvent and produces a structured Signal.
Uses claude-opus-4-6 with adaptive thinking for deep analysis.
"""
import json
import time
import logging
from datetime import datetime

import anthropic

from config import settings
from agents.data_ingestion import RawEvent

logger = logging.getLogger(__name__)

ANALYSIS_SYSTEM = """You are a senior equity research analyst at a top-tier investment bank.

Your job: read financial filings, news, and social signals then produce a concise, actionable investment signal.

Always respond with valid JSON matching this exact schema:
{
  "direction": "bullish" | "bearish" | "neutral",
  "confidence": <integer 0-100>,
  "summary": "<2-3 sentence plain-English summary of the key finding>",
  "key_insights": ["<insight 1>", "<insight 2>", "<insight 3>"],
  "risk_factors": ["<risk 1>", "<risk 2>"],
  "catalysts": ["<catalyst 1>", "<catalyst 2>"]
}

Rules:
- confidence > 70 only if the evidence is unambiguous
- Be specific: include numbers, dates, names when present in the source
- risk_factors and catalysts must each have at least 1 item
- Do not include any text outside the JSON block
"""


class FilingAnalyzer:
    """Analyzes raw events using Claude and returns structured signal data."""

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY not set — cannot run analyzer")
        self.client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key
        )

    async def analyze(self, event: RawEvent) -> dict:
        """
        Returns a dict matching the signal schema, plus cost_usd and model.
        Falls back to a neutral mock signal on any Claude error.
        """
        prompt = self._build_prompt(event)
        t0 = time.monotonic()

        try:
            response = await self.client.messages.create(
                model="claude-opus-4-6",
                max_tokens=1024,
                thinking={"type": "adaptive"},
                system=ANALYSIS_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
            )

            elapsed_ms = int((time.monotonic() - t0) * 1000)

            # Extract JSON from the response
            text = next(
                (b.text for b in response.content if b.type == "text"), ""
            )
            signal = self._parse_signal(text)

            # Compute cost (Opus 4.6: $5/1M input, $25/1M output)
            usage = response.usage
            cost = (
                usage.input_tokens * 5e-6 +
                usage.output_tokens * 25e-6
            )

            return {
                **signal,
                "claude_model": "claude-opus-4-6",
                "cost_usd": round(cost, 6),
                "duration_ms": elapsed_ms,
            }

        except Exception as exc:
            logger.warning("Analyzer failed for %s: %s", event.ticker, exc)
            return self._fallback_signal(event, str(exc))

    def _build_prompt(self, event: RawEvent) -> str:
        source_label = {
            "sec_8k": "SEC 8-K Filing",
            "reddit": "Reddit Social Sentiment",
            "rss": "Financial News",
        }.get(event.source, event.source.upper())

        return (
            f"Ticker: {event.ticker}\n"
            f"Source: {source_label}\n"
            f"Title: {event.title}\n"
            f"Date: {event.filed_at.strftime('%Y-%m-%d')}\n\n"
            f"--- Content ---\n{event.content}\n"
            f"--- End Content ---\n\n"
            "Provide your investment signal analysis as JSON."
        )

    @staticmethod
    def _parse_signal(text: str) -> dict:
        # Strip markdown code fences if present
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        try:
            data = json.loads(text)
            return {
                "direction": data.get("direction", "neutral"),
                "confidence": int(data.get("confidence", 50)),
                "summary": data.get("summary", ""),
                "key_insights": data.get("key_insights", []),
                "risk_factors": data.get("risk_factors", []),
                "catalysts": data.get("catalysts", []),
            }
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Signal parse failed: %s | raw: %.100s", exc, text)
            return {
                "direction": "neutral",
                "confidence": 30,
                "summary": "Analysis parsing failed — review raw content.",
                "key_insights": [],
                "risk_factors": [],
                "catalysts": [],
            }

    @staticmethod
    def _fallback_signal(event: RawEvent, error: str) -> dict:
        return {
            "direction": "neutral",
            "confidence": 0,
            "summary": f"Analysis unavailable: {error}",
            "key_insights": [],
            "risk_factors": ["Analysis service unavailable"],
            "catalysts": [],
            "claude_model": "mock",
            "cost_usd": 0.0,
            "duration_ms": 0,
        }


# ── Mock analyzer for demo without API key ────────────────────────────────────

MOCK_SIGNALS = [
    {
        "direction": "bullish",
        "confidence": 82,
        "summary": "Strong earnings beat with revenue up 15% YoY and expanded operating margins. Management raised full-year guidance, signaling continued momentum.",
        "key_insights": [
            "Revenue beat consensus by 4.2%, EPS beat by $0.08",
            "Services segment grew 23% YoY — now 28% of total revenue",
            "Free cash flow of $28B; buyback program expanded by $90B",
        ],
        "risk_factors": [
            "Macro headwinds in Greater China (-6% YoY)",
            "Regulatory pressure on App Store fees in EU",
        ],
        "catalysts": [
            "Vision Pro launch driving accessories attach rate",
            "AI features rollout in iOS expected to drive upgrade cycle",
        ],
        "claude_model": "mock",
        "cost_usd": 0.0,
        "duration_ms": 0,
    },
    {
        "direction": "bearish",
        "confidence": 71,
        "summary": "Guidance cut signals demand softening. Gross margins compressed 180bps QoQ amid elevated inventory levels and pricing pressure.",
        "key_insights": [
            "Q3 guidance came in 8% below Street consensus",
            "Inventory levels rose 32% YoY, well above historical norms",
            "Average selling price down 12% as competition intensifies",
        ],
        "risk_factors": [
            "Inventory correction likely to persist 2-3 quarters",
            "Key customer concentration risk — top 3 customers = 41% revenue",
        ],
        "catalysts": [
            "AI infrastructure spend could absorb excess GPU inventory",
            "New product refresh in Q4 may clear channel",
        ],
        "claude_model": "mock",
        "cost_usd": 0.0,
        "duration_ms": 0,
    },
    {
        "direction": "neutral",
        "confidence": 55,
        "summary": "In-line results with no major surprises. Management maintained guidance and highlighted ongoing cost restructuring as a near-term margin lever.",
        "key_insights": [
            "Revenue in-line at $22.1B vs $22.0B consensus",
            "Headcount reduction of 1,800 to generate $350M in annualized savings",
            "New enterprise contract wins totaling $2.4B TCV",
        ],
        "risk_factors": [
            "Restructuring charges of $420M to impact near-term EPS",
            "Cloud migration cycle maturing — growth deceleration risk",
        ],
        "catalysts": [
            "Copilot AI integration showing early enterprise traction",
            "Data center capacity expansion positions for AI workloads",
        ],
        "claude_model": "mock",
        "cost_usd": 0.0,
        "duration_ms": 0,
    },
]


class MockFilingAnalyzer:
    """Cycles through pre-baked signals for demo purposes."""

    _counter = 0

    async def analyze(self, event: RawEvent) -> dict:
        import random
        sig = MOCK_SIGNALS[self._counter % len(MOCK_SIGNALS)]
        MockFilingAnalyzer._counter += 1
        return {**sig, "source_label": event.source}


def get_analyzer() -> FilingAnalyzer | MockFilingAnalyzer:
    if settings.anthropic_api_key:
        return FilingAnalyzer()
    logger.info("No ANTHROPIC_API_KEY — using MockFilingAnalyzer")
    return MockFilingAnalyzer()
