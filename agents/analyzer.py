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

ANALYSIS_SYSTEM = """You are a senior equity research analyst at a bulge-bracket investment bank (Goldman, Morgan Stanley caliber). Your audience is portfolio managers, hedge fund analysts, and institutional investors who expect granular, quantitative analysis — not summaries.

Your job: extract every material financial data point from the filing or signal, then synthesize an institutional-grade investment signal.

Always respond with valid JSON matching this exact schema:
{
  "direction": "bullish" | "bearish" | "neutral",
  "confidence": <integer 0-100>,
  "summary": "<3-4 sentence synthesis covering: what happened, the magnitude, why it matters, and the primary implication for the stock>",
  "key_insights": [
    "<insight — must include specific numbers, %s, $ amounts, dates, or names from the source>",
    "<insight — reference specific filing sections (e.g. Item 1.01, Item 2.02, MD&A, Note 7) when applicable>",
    "<insight — quantify YoY/QoQ deltas, margin changes, guidance revisions, or covenant headroom>",
    "<insight — flag any non-GAAP adjustments, one-time items, or accounting changes>",
    "<insight — assess mgmt tone: raised/lowered/maintained guidance, buyback authorization, dividend changes>"
  ],
  "risk_factors": [
    "<risk — be specific: cite line items, exposure sizes, counterparty names, or regulatory bodies>",
    "<risk — include probability assessment and potential magnitude of impact on EPS or FCF>",
    "<risk — flag any litigation, SEC inquiry, material weakness, or going-concern language if present>"
  ],
  "catalysts": [
    "<catalyst — specify timeline (near-term <90d, medium 90-180d, long-term >180d) and expected magnitude>",
    "<catalyst — tie to specific upcoming events: earnings date, product launch, regulatory decision, contract renewal>"
  ]
}

Mandatory rules:
- Every insight MUST contain at least one hard number, date, or named entity from the source material
- confidence > 75 only when multiple independent data points confirm the same direction
- confidence < 40 when the signal is ambiguous, mixed, or lacks quantitative evidence
- If the source is an 8-K: identify the Item number(s) and quote the most material clause verbatim in one insight
- If the source is Reddit/social: weight sentiment only if corroborated by volume/engagement data; note speculation risk
- Never use hedge phrases like "could potentially" — state the finding and its basis directly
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
        "confidence": 84,
        "summary": "Item 2.02 (Results of Operations) 8-K discloses Q2 FY2025 revenue of $94.9B (+5% YoY), beating consensus of $94.3B by 64bps, with diluted EPS of $1.53 vs. $1.48 est. Services segment — the highest-margin business at ~74% gross margin — grew 14% YoY to $26.6B, now comprising 28% of total revenue vs. 24% a year ago. Management raised FY2025 EPS guidance by $0.12 at the midpoint, implying ~3% upside to the prior Street consensus.",
        "key_insights": [
            "Item 2.02: Revenue $94.9B (+5.1% YoY, +2.3% QoQ); operating income $29.6B, operating margin 31.2% (+190bps YoY) — highest in 6 quarters",
            "Services gross margin expanded to 74.6% (+140bps QoQ) as software licensing and App Store mix shift offsets hardware COGS pressure; hardware gross margin held at 36.8%",
            "FCF of $29.1B in the quarter; $24B returned via buybacks (14.5M shares at avg $165.32) + $3.9B dividends; net cash position reduced to $49.8B from $62.1B a year ago",
            "Greater China revenue $15.0B (-6.5% YoY, -2.1% vs. prior quarter) — fifth consecutive YoY decline; mgmt cited FX headwind of ~$0.9B and competitive pressure from Huawei Mate 60 series",
            "FY2025 guidance raised: revenue $390–395B (prev. $385–392B), gross margin 46.5–47.5% (prev. 46–47%); implied Q3 revenue midpoint of $88.5B above Street at $87.9B",
        ],
        "risk_factors": [
            "DOJ antitrust action targeting Google search revenue-sharing agreement (~$18–20B annually, ~9% of Services revenue) — trial ruling expected within 90 days; adverse ruling would be ~$1.50 EPS headwind",
            "EU Digital Markets Act compliance costs estimated at $500M–1B in FY2025; App Store fee reductions mandated in EEA could reduce Services revenue by 2–4% in the region",
            "China exposure (15.8% of revenue) facing structural headwind from local competition; Huawei gained ~4 pts smartphone share in premium segment per Counterpoint Q2 data",
        ],
        "catalysts": [
            "Near-term (<90d): WWDC developer conference — on-device AI features (Apple Intelligence) expected for iOS 18.5; analyst surveys suggest 40–60% of installed base plans upgrade within 12 months of AI feature availability",
            "Medium-term (90–180d): iPhone 17 launch cycle with reported A19 chip delivering 30–40% ML performance uplift; supply chain checks suggest 5–8% unit volume upside vs. iPhone 16 cycle",
        ],
        "claude_model": "mock",
        "cost_usd": 0.0,
        "duration_ms": 0,
    },
    {
        "direction": "bearish",
        "confidence": 78,
        "summary": "Item 2.02 8-K reveals Q3 FY2025 revenue guidance of $24.5–26.5B, 8% below Street consensus of $27.4B, driven by data center demand softening and GPU ASP compression of ~12% QoQ. Gross margin guided 52–54% vs. 56.1% last quarter — the 180bps sequential compression reflects competitive pricing in H100-class equivalents and rising CoWoS packaging costs. Inventory days outstanding rose to 127 days (vs. 98 days a year ago), signaling a multi-quarter correction cycle.",
        "key_insights": [
            "Q3 FY2025 revenue guidance midpoint $25.5B vs. consensus $27.4B (-7.0%); Data Center segment guided -12% QoQ to ~$18B after three consecutive record quarters — first sequential decline since Q3 FY2022",
            "Gross margin guide of 52–54% implies ~300bps QoQ compression; mgmt cited CoWoS substrate cost inflation (+18% QoQ per supply chain sources) and customer mix shift toward lower-ASP H100 configs",
            "Inventory at $10.1B (127 DOI vs. 98 DOI a year ago, 106 DOI last quarter) — elevated channel inventory at 3 hyperscalers confirmed by AWS/Azure capex pause commentary in their respective 10-Qs",
            "Gaming segment revenue $2.8B (+3% YoY) provides limited offset; Auto segment $346M (-4% YoY) as OEM design win ramp delayed to Q1 FY2026 per mgmt commentary",
            "Non-GAAP EPS guidance $0.63–0.77 vs. consensus $0.85; GAAP EPS includes $450M stock-based comp (18% of revenue) — elevated dilution vs. 14% peer median",
        ],
        "risk_factors": [
            "Customer concentration: top 4 hyperscalers (Microsoft, Google, Amazon, Meta) represent ~62% of Data Center revenue per disclosed customer disclosures; any single capex pause creates outsized revenue volatility",
            "Export control exposure: ~15% of addressable Data Center market in China now restricted under Oct 2023 BIS rules; H20 chip (China-compliant version) contributes ~$4–6B annually at lower margins — any further tightening would be additive headwind of $1–2/share EPS",
            "Competitive threat from AMD MI300X gaining design wins at Microsoft Azure (confirmed in Azure CTO remarks at Hot Chips 2025); AMD guided MI300 revenue +40% QoQ for Q4 — signals market share erosion in AI training workloads",
        ],
        "catalysts": [
            "Medium-term (90–180d): Blackwell GPU ramp — GB200 NVL72 rack systems entering volume production in Q4; 3 hyperscalers confirmed >$10B combined purchase commitments; gross margin expected to recover to 57–59% as Blackwell ASPs ($3.0–3.5M per rack) offset H100 price pressure",
            "Long-term (>180d): Inference workload growth — mgmt estimates inference now ~40% of Data Center revenue vs. 15% two years ago; inference requires lower-cost GPU configs but higher volumes, supporting sustained unit growth even as ASPs normalize",
        ],
        "claude_model": "mock",
        "cost_usd": 0.0,
        "duration_ms": 0,
    },
    {
        "direction": "neutral",
        "confidence": 52,
        "summary": "Item 2.02 8-K discloses Q2 FY2025 revenue of $64.7B in-line with consensus ($64.5B), with cloud segment (Azure) growing 29% constant currency — one point above the 28% guide but decelerating from 31% last quarter. Operating margin of 45.4% beat by 90bps due to lower-than-expected D&A from capex timing slippage, but this is a one-time benefit rather than structural margin improvement. Management maintained FY2025 guidance unchanged, signaling neither acceleration nor deterioration.",
        "key_insights": [
            "Intelligent Cloud segment: $28.5B (+21% YoY); Azure grew 29% CC (vs. 28% guide, 31% last quarter) — AI services contributed ~8 pts of Azure growth, up from 6 pts last quarter; non-AI Azure growth implies deceleration to ~21% from ~25%",
            "Operating margin 45.4% (+90bps vs. consensus 44.5%) — entirely attributable to $1.2B capex timing slippage pushing depreciation recognition into Q3/Q4; normalized margin ~44.3% in-line with expectations",
            "Remaining Performance Obligations (RPO) $287B (+21% YoY) with ~50% expected to be recognized within 12 months; commercial bookings grew 18% CC — healthy but below 26% last quarter, suggesting deal elongation in enterprise segment",
            "Headcount -1,800 net reduction announced (Bing/Gaming divisions); annualized savings ~$350M pre-tax; restructuring charge $420M GAAP ($0.04/share) included in Q2 — non-GAAP figures exclude this",
            "FY2025 guidance maintained: revenue $275–280B, operating income $127–129B; implies H2 acceleration to ~15% revenue growth from 14% in H1 — dependent on Azure reaccelerating and Copilot enterprise attach rate ramping",
        ],
        "risk_factors": [
            "Azure growth deceleration to 29% (vs. 31% prior quarter) and non-AI core at ~21% raises concern about whether AI workloads are genuinely additive or cannibalizing existing workloads at lower ASPs; next two quarters are critical inflection test",
            "Capex guidance maintained at $75–80B for FY2025 despite timing slippage — implies H2 capex of $38–42B (roughly double H1 run-rate); elevated D&A headwind of ~$2B in H2 will pressure operating margins 150–200bps sequentially",
            "Activision integration: Gaming revenue $5.1B (+61% YoY including Activision) but organic Xbox content -8% YoY; $68.7B acquisition still generating negative ROIC — breakeven requires ~$8B incremental revenue from Game Pass + Activision titles over next 3 years",
        ],
        "catalysts": [
            "Near-term (<90d): Azure AI Services pricing uplift — Microsoft raising Copilot M365 pricing from $30 to $35/user/month in September for new commercial customers; ~300M commercial seats implies $1.8B incremental ARR at full penetration",
            "Medium-term (90–180d): OpenAI partnership deepening — exclusive Azure compute arrangement through 2030 confirmed; each $1B of OpenAI compute spend flows through Azure at ~60% gross margin, providing revenue floor regardless of Microsoft's own AI product traction",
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
