"""
Newsletter generation agent.
Uses claude-opus-4-6 with adaptive thinking + streaming to write
two-tier newsletters (free preview and full pro version).
"""
import logging
from datetime import datetime
from dataclasses import dataclass

import anthropic

from config import settings

logger = logging.getLogger(__name__)

FREE_SYSTEM = """You are a financial newsletter writer for a retail investor audience.
Write an engaging, clear daily market briefing.
Use plain English. Keep it under 400 words.
Format with clear sections using ## headings.
End with a single actionable takeaway."""

PRO_SYSTEM = """You are a senior financial analyst writing a premium institutional newsletter.
Provide deep analysis with specific numbers, comparisons, and forward-looking catalysts.
Format professionally with ## sections.
Include a risk/reward matrix and specific price action levels to watch.
Target length: 800-1000 words. This is a paid product — deliver exceptional depth."""


@dataclass
class NewsletterResult:
    title: str
    content_free: str
    content_pro: str
    signal_count: int
    cost_usd: float
    date: str


class NewsletterGenerator:

    def __init__(self) -> None:
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY required for newsletter generation")
        self.client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key
        )

    async def generate(self, signals: list[dict]) -> NewsletterResult:
        """
        signals: list of Signal dicts from DB
        Returns NewsletterResult with free + pro content.
        """
        today = datetime.utcnow().strftime("%B %d, %Y")
        date_key = datetime.utcnow().strftime("%Y-%m-%d")
        signal_count = len(signals)

        signals_text = self._format_signals(signals)
        total_cost = 0.0

        # Generate free tier (brief)
        free_content, free_cost = await self._call_claude(
            system=FREE_SYSTEM,
            user=f"Today is {today}. Write a free-tier market briefing based on these signals:\n\n{signals_text}",
            max_tokens=700,
        )
        total_cost += free_cost

        # Generate pro tier (deep)
        pro_content, pro_cost = await self._call_claude(
            system=PRO_SYSTEM,
            user=(
                f"Today is {today}. Write a premium institutional newsletter "
                f"for professional investors. Full analysis:\n\n{signals_text}"
            ),
            max_tokens=1800,
        )
        total_cost += pro_cost

        # Extract title from free content
        title = self._extract_title(free_content, today)

        return NewsletterResult(
            title=title,
            content_free=free_content,
            content_pro=pro_content,
            signal_count=signal_count,
            cost_usd=round(total_cost, 6),
            date=date_key,
        )

    async def _call_claude(
        self, system: str, user: str, max_tokens: int
    ) -> tuple[str, float]:
        """Calls Claude with streaming; returns (text, cost_usd)."""
        try:
            async with self.client.messages.stream(
                model="claude-opus-4-6",
                max_tokens=max_tokens,
                thinking={"type": "adaptive"},
                system=system,
                messages=[{"role": "user", "content": user}],
            ) as stream:
                final = await stream.get_final_message()

            text = next(
                (b.text for b in final.content if b.type == "text"), ""
            )
            usage = final.usage
            cost = (
                usage.input_tokens * 5e-6 +
                usage.output_tokens * 25e-6
            )
            return text, cost

        except Exception as exc:
            logger.warning("Newsletter Claude call failed: %s", exc)
            return f"Newsletter generation failed: {exc}", 0.0

    @staticmethod
    def _format_signals(signals: list[dict]) -> str:
        lines: list[str] = []
        for s in signals:
            icon = {"bullish": "📈", "bearish": "📉", "neutral": "➡️"}.get(
                s.get("direction", "neutral"), "➡️"
            )
            lines.append(
                f"{icon} {s.get('ticker', '?')} — "
                f"{s.get('direction', 'neutral').upper()} "
                f"(confidence: {s.get('confidence', 0)}%)\n"
                f"  Summary: {s.get('summary', '')}\n"
                f"  Key insights: {'; '.join(s.get('key_insights', []))}\n"
                f"  Risks: {'; '.join(s.get('risk_factors', []))}\n"
            )
        return "\n".join(lines) if lines else "No signals available today."

    @staticmethod
    def _extract_title(content: str, today: str) -> str:
        for line in content.splitlines():
            line = line.strip().lstrip("#").strip()
            if len(line) > 10:
                return line[:120]
        return f"Market Intelligence Briefing — {today}"


# ── Mock for demo ─────────────────────────────────────────────────────────────

MOCK_FREE = """## Market Briefing — {date}

**3 signals to watch today**

The market is showing mixed signals as tech earnings season heats up.

### 📈 AAPL — Bullish (82% confidence)
Apple's latest 8-K reveals a strong earnings beat with services revenue hitting new highs. The $90B buyback expansion signals management confidence.

### 📉 TSLA — Bearish (71% confidence)
Guidance cut and rising inventory levels point to near-term headwinds. Watch the $180 support level closely.

### ➡️ MSFT — Neutral (55% confidence)
In-line results with restructuring charges weighing on near-term EPS. AI Copilot integration showing early promise.

---
**Today's Takeaway:** Stay selective in tech. Quality compounders with AI exposure outperform; avoid names with inventory risk.
"""

MOCK_PRO = """## Premium Intelligence Report — {date}

*For professional investors. Not investment advice.*

---

### Executive Summary

Today's scan surfaced 3 high-conviction signals across mega-cap tech. Net sentiment is cautiously bullish with selective bearish exposure warranted in EV/auto.

---

### 📈 AAPL — **BUY** | Confidence: 82%

**The Setup:** Apple's 8-K confirms a Q1 earnings beat of $0.08 vs consensus with revenue upside of 4.2%. Services — now 28% of total revenue — grew 23% YoY, far exceeding hardware growth.

**Why it matters:** Services carry ~70% gross margins vs ~35% for hardware. Every 1pp mix shift adds ~$1.5B to gross profit annually.

**Key Numbers to Watch:**
- Support: $172 | Resistance: $195
- P/E: 28x NTM — premium justified by FCF conversion (>95%)
- Next catalyst: WWDC AI announcements (June)

**Risk/Reward:** 3:1 favorable. Target $200 over 12 months.

---

### 📉 TSLA — **SELL/UNDERWEIGHT** | Confidence: 71%

**The Setup:** Q3 guidance came in 8% below Street consensus. Inventory up 32% YoY. Average selling price declining 12% as competition from BYD, Hyundai, and legacy OEMs intensifies.

**The structural issue:** TSLA's competitive moat is narrowing. 10 new EV models launching globally in next 12 months.

**Key Numbers to Watch:**
- Support: $168 | Resistance: $210
- P/E: 64x NTM — elevated vs growth deceleration
- Inventory days: 42 (vs 28 historical average)

**Risk/Reward:** 1:2.5 unfavorable near-term. Avoid until inventory normalizes.

---

### ➡️ MSFT — **HOLD** | Confidence: 55%

**The Setup:** In-line quarter with no negative surprises. Restructuring of 1,800 roles generates $350M annualized savings but creates $420M one-time charge.

**The AI angle:** Copilot showing 18% attach rate in enterprise pilots. If this scales to the 350M+ Office installed base, the incremental ARR opportunity exceeds $10B.

**Key Numbers to Watch:**
- Support: $380 | Resistance: $420
- Azure growth: 28% YoY — watch for re-acceleration in H2
- Copilot seat count: currently 1.5M, target 5M by FY end

**Risk/Reward:** Balanced. Hold with a 12-month target of $425.

---

### Portfolio Positioning

| Ticker | Direction | Confidence | Suggested Weight |
|--------|-----------|------------|-----------------|
| AAPL   | Bullish   | 82%        | Overweight      |
| MSFT   | Neutral   | 55%        | Market Weight   |
| TSLA   | Bearish   | 71%        | Underweight     |

---
*Signals generated by FinanceIntel AI. For informational purposes only.*
"""


class MockNewsletterGenerator:
    async def generate(self, signals: list[dict]) -> NewsletterResult:
        today = datetime.utcnow().strftime("%B %d, %Y")
        date_key = datetime.utcnow().strftime("%Y-%m-%d")
        return NewsletterResult(
            title=f"Market Intelligence Briefing — {today}",
            content_free=MOCK_FREE.format(date=today),
            content_pro=MOCK_PRO.format(date=today),
            signal_count=len(signals) or 3,
            cost_usd=0.0,
            date=date_key,
        )


def get_newsletter_generator() -> NewsletterGenerator | MockNewsletterGenerator:
    if settings.anthropic_api_key:
        return NewsletterGenerator()
    logger.info("No ANTHROPIC_API_KEY — using MockNewsletterGenerator")
    return MockNewsletterGenerator()
