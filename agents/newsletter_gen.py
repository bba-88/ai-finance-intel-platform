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

FREE_SYSTEM = """You are writing the FREE tier of a financial intelligence briefing for retail investors.

Rules:
- Cover ONLY the single highest-conviction signal from today's scan
- Write 150-200 words maximum — this is a teaser, not the full report
- State the ticker, direction, and a 2-sentence plain-English reason why
- End with: "Upgrade to Pro for price targets, trade setups, options flow, and full signal coverage across all {N} tickers scanned today."
- NO price targets, NO trade recommendations, NO specific entry/exit levels — those are Pro-only
- Format: ## heading, short paragraph, upgrade CTA"""

PRO_SYSTEM = """You are a senior portfolio manager at a top-tier hedge fund writing a daily intelligence brief for your analysts and PMs.

Your audience allocates $50M–$500M positions. They need to act, not just understand. Every section must be decision-ready.

Structure your report with these exact sections:

## Executive Summary
2-3 sentences: net market posture, highest-conviction calls, key risk to watch today.

## Signal Scorecard
A markdown table: Ticker | Direction | Confidence | Suggested Positioning | 30d Price Target | Key Risk

## Deep Dives
For each BULLISH or BEARISH signal (skip neutrals unless confidence >70):

### [TICKER] — [BULLISH/BEARISH] | [X]% Confidence

**Thesis in one line:** [single sentence]

**The Numbers:** Key financials from the filing — revenue, margins, EPS, guidance delta vs. consensus. Cite Item numbers for 8-Ks.

**Trade Setup:**
- Entry range: $X.XX – $X.XX
- Stop-loss: $X.XX (basis: [support level / % drawdown])
- 30-day target: $X.XX | 90-day target: $X.XX
- Risk/Reward: [X:1]

**Options Considerations:** Recommend a specific structure (e.g., "buy the $X/$Y call spread expiring [date], IV rank at [X]% makes debit spreads favorable over outright calls"). If options aren't warranted, say why.

**Peer Context:** How does this filing compare to 1-2 direct competitors? Is this idiosyncratic or sector-wide?

**Catalyst Calendar:**
- [Date/Timeframe]: [Event] — expected impact

## Portfolio Positioning
Explicit overweight/market-weight/underweight/avoid recommendations with suggested position sizing as % of portfolio (e.g., 2-3% overweight AAPL vs. benchmark).

## Macro Overlay
1 paragraph: how today's signals fit into the current macro regime (rates, credit spreads, sector rotation). Name specific macro indicators that corroborate or contradict the signals.

## Key Risks to Monitor
Bullet list of 3-5 tail risks with specific triggers (e.g., "AAPL: DOJ ruling on Google TAC agreement — adverse ruling = ~$1.50 EPS headwind, watch court docket week of [date]").

Rules:
- Every price target must have a stated methodology (e.g., "25x NTM EPS of $X.XX", "DCF at 10% WACC")
- Never write "may", "could", "might" — state the thesis and its basis directly
- If data is insufficient for a price target, say "Insufficient data — monitor [specific metric] in next filing"
- This is a paid institutional product. Depth and precision are non-negotiable."""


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

    async def generate(
        self, signals: list[dict], macro_context: dict[str, str] | None = None
    ) -> NewsletterResult:
        """
        signals: list of Signal dicts from DB
        macro_context: optional dict of {label: value} from FREDMacroFetcher
        Returns NewsletterResult with free + pro content.
        """
        today = datetime.utcnow().strftime("%B %d, %Y")
        date_key = datetime.utcnow().strftime("%Y-%m-%d")
        signal_count = len(signals)

        signals_text = self._format_signals(signals)
        macro_block = self._format_macro(macro_context) if macro_context else ""
        total_cost = 0.0

        # Generate free tier (teaser — top signal only, hard upgrade CTA)
        free_content, free_cost = await self._call_claude(
            system=FREE_SYSTEM.replace("{N}", str(signal_count)),
            user=f"Today is {today}. Write the free-tier teaser. {signal_count} signals were scanned today. Here they are:\n\n{signals_text}",
            max_tokens=400,
        )
        total_cost += free_cost

        # Generate pro tier (full institutional report with live macro context)
        pro_user = (
            f"Today is {today}. Write the full institutional intelligence brief. "
            f"{signal_count} signals scanned across tracked companies:\n\n{signals_text}"
        )
        if macro_block:
            pro_user += f"\n\n{macro_block}"

        pro_content, pro_cost = await self._call_claude(
            system=PRO_SYSTEM,
            user=pro_user,
            max_tokens=3000,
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
    def _format_macro(macro: dict[str, str]) -> str:
        lines = ["## Live Macro Context (FRED — latest available data)"]
        for label, value in macro.items():
            if value and value not in ("N/A", ""):
                lines.append(f"- {label}: {value}")
        return "\n".join(lines) if len(lines) > 1 else ""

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

MOCK_FREE = """## FinanceIntel Daily Signal — {date}

**Today's scan covered 10 companies. Here's your free signal.**

### 📈 AAPL — Bullish (84% confidence)

Apple's Q2 FY2025 8-K shows a revenue beat and Services segment growth accelerating — positive read-through for the stock near-term.

---

*That's your free signal for today.*

**Upgrade to Pro for price targets, trade setups, options flow, and full signal coverage across all 10 tickers scanned today** — including bearish calls on 2 names our AI flagged as high-risk, and a sector rotation overlay from today's macro data.

**Pro: $99/mo** — used by analysts at family offices, RIAs, and independent funds.
"""

MOCK_PRO = """## FinanceIntel Institutional Brief — {date}

*Decision-ready intelligence for professional allocators. Not investment advice.*

---

## Executive Summary

Net posture: **Cautiously Bullish** with selective short exposure. Today's scan of 10 mega-cap names surfaced 2 high-conviction longs (AAPL, NVDA), 1 high-conviction short (TSLA), and 7 neutrals. The AAPL beat is idiosyncratic and not a sector read-through — MSFT and GOOGL earnings risk remains elevated. Add TSLA short on any bounce above $210.

---

## Signal Scorecard

| Ticker | Direction | Confidence | Positioning | 30d Target | Key Risk |
|--------|-----------|------------|-------------|------------|----------|
| AAPL | Bullish | 84% | Overweight +2% | $198 | DOJ TAC ruling |
| NVDA | Bearish | 78% | Underweight -1.5% | $82 | Blackwell ramp offset |
| TSLA | Bearish | 71% | Short / Avoid | $158 | Short squeeze risk |
| MSFT | Neutral | 52% | Market Weight | $415 | Capex D&A headwind |
| AMZN | Neutral | 48% | Market Weight | — | Insufficient data |

---

## Deep Dives

### AAPL — BULLISH | 84% Confidence

**Thesis:** Services mix shift driving structural margin expansion; beat-and-raise quarter with buyback acceleration provides near-term price support.

**The Numbers:** Q2 FY2025 revenue $94.9B (+5.1% YoY), beat consensus $94.3B. Services gross margin 74.6% (+140bps QoQ). FCF $29.1B. Buyback $24B at avg $165.32. FY2025 guidance raised: revenue $390–395B (prev. $385–392B).

**Trade Setup:**
- Entry range: $171 – $175 (current consolidation zone)
- Stop-loss: $163.50 (below Jan swing low, -5.5% from entry midpoint)
- 30-day target: $187 | 90-day target: $198
- Risk/Reward: 2.8:1

**Options Considerations:** IV rank ~28% (low-moderate) — outright calls are reasonably priced. Buy the Aug $180/$195 call spread at ~$4.20 debit. Defined risk, captures the move to $195 resistance. Avoid naked calls given DOJ binary risk.

**Peer Context:** GOOGL and META report next week — AAPL's beat is Services-driven (idiosyncratic), not a read-through for ad revenue. MSFT Azure deceleration is NOT confirmed by AAPL data. Treat as single-name, not sector long.

**Catalyst Calendar:**
- WWDC (early June): Apple Intelligence features for iOS 18.5 — upgrade cycle catalyst
- DOJ ruling (within 90 days): Google TAC agreement — adverse = ~$1.50 EPS headwind

---

### NVDA — BEARISH | 78% Confidence

**Thesis:** Q3 revenue guide 8% below consensus signals Data Center demand pause; multi-quarter inventory correction underway at hyperscaler channel.

**The Numbers:** Q3 guidance midpoint $25.5B vs. consensus $27.4B (-7.0%). Gross margin guided 52–54% (vs. 56.1% last quarter, -300bps QoQ). Inventory $10.1B (127 DOI vs. 98 a year ago).

**Trade Setup:**
- Entry range: $97 – $102 (short on bounce, not at current levels)
- Stop-loss: $112 (above the $108 breakdown level with buffer)
- 30-day target: $86 | 90-day target: $76
- Risk/Reward: 2.2:1 (from $99 entry)

**Options Considerations:** IV rank ~62% (elevated) — buy puts outright is expensive. Use a put spread: buy the Aug $95 put, sell the Aug $75 put (~$5.80 debit). Caps profit but reduces IV crush risk on any positive guidance revision.

**Peer Context:** AMD MI300 gaining Azure design wins simultaneously — this is NOT idiosyncratic NVDA weakness, it's hyperscaler capex digestion. Both names face the same headwind. Avoid the sector, don't rotate into AMD as a hedge.

**Catalyst Calendar:**
- Blackwell GB200 volume ramp (Q4 FY2025): Could reverse thesis — monitor hyperscaler purchase order commentary in AWS/Azure Q3 earnings
- BIS export control review (ongoing): Any tightening = additional $1–2/share EPS headwind

---

### TSLA — BEARISH | 71% Confidence

**Thesis:** Structural margin compression + competitive share loss in premium EV segment; inventory overhang requires 2–3 quarters to clear.

**Trade Setup:**
- Entry range: $205 – $215 (short on bounce to 50d MA)
- Stop-loss: $228 (above 200d MA — if reclaimed, thesis is wrong)
- 30-day target: $178 | 90-day target: $158
- Risk/Reward: 2.5:1

**Options Considerations:** IV rank ~71% (high) — do NOT buy puts outright. Sell a call spread instead: sell the Aug $220/$235 call spread for ~$5.20 credit. Profits if TSLA stays below $220, max loss capped at $9.80.

**Catalyst Calendar:**
- Q3 delivery numbers (early October): Consensus 470k units — miss = accelerant to downside
- Robotaxi event (rumored Q3): Binary event — any positive surprise could trigger short squeeze above $230

---

## Portfolio Positioning

| Ticker | Recommendation | Delta vs. Benchmark | Rationale |
|--------|----------------|---------------------|-----------|
| AAPL | Overweight | +2.0% | Beat-and-raise, buyback support, low IV options |
| NVDA | Underweight | -1.5% | Inventory cycle, margin compression, elevated IV |
| TSLA | Avoid / Short | -1.0% to flat | Structural headwinds, no near-term catalyst |
| MSFT | Market Weight | 0% | Balanced risk/reward, watch Azure in Q3 |
| All others | Market Weight | 0% | Insufficient signal strength to deviate |

---

## Macro Overlay

Today's signals are consistent with a **late-cycle, AI-capex digestion** regime. The AAPL beat is consumer-spending resilience (services are recurring, not discretionary). The NVDA guide-down confirms hyperscalers are pausing hardware spend — watch 10yr yields: if they stay above 4.4%, discount rates pressure high-multiple AI names further. Credit spreads (HYG) are widening modestly — not alarming yet, but monitor for acceleration. Sector rotation: trim Semis/Hardware, rotate into Software (recurring revenue, asset-light, benefits from lower AI infrastructure costs).

---

## Key Risks to Monitor

* **AAPL DOJ ruling** (within 90 days): Adverse TAC ruling = ~$1.50 EPS headwind, ~7% downside to current price target. Watch court docket.
* **NVDA Blackwell demand surprise**: If GB200 NVL72 orders accelerate ahead of schedule, Data Center revenue could inflect positive in Q4 — monitor hyperscaler capex commentary in Q3 earnings season.
* **TSLA short squeeze**: Any Robotaxi event or FSD regulatory approval triggers covering. Keep position size ≤1% of portfolio; use defined-risk options structure.
* **Macro: Fed re-acceleration of hikes**: If CPI surprises above 3.5% in July print, discount rate expansion compresses multiples across the board — reduce equity beta.
* **Geopolitical: China tech restrictions**: AAPL China revenue (15.8% of total) and NVDA H20 restrictions are correlated tail risks — hedge with single-stock put on FXI as a macro overlay.

---
*Generated by FinanceIntel AI — {date}. For informational purposes only. Not investment advice.*
"""


class MockNewsletterGenerator:
    async def generate(
        self, signals: list[dict], macro_context: dict[str, str] | None = None
    ) -> NewsletterResult:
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
