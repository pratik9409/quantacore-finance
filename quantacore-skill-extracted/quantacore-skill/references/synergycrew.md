# SynergyCrew — Phase 4 Specs

Build order: `tools.py` → `agents.py` → `tasks.py` → `crew.py` → `report_generator.py`

---

## tools.py — All 5 Custom Tools

### 1. `DCFCalculatorTool(BaseTool)`

```python
name = "DCF Valuation Calculator"
description = "Calculates intrinsic value of a company using Discounted Cash Flow analysis"
```

**`_run(ticker, growth_rate, wacc, terminal_growth, years=5) -> str`**
1. Fetch FCF history from `yfinance` for `ticker` (5-year history)
2. Project FCF for `years` at `growth_rate`
3. Terminal value: `TV = FCF_n * (1 + terminal_growth) / (wacc - terminal_growth)` (Gordon Growth)
4. Discount all cash flows at WACC
5. Return JSON string: `{intrinsic_value, current_price, upside_pct, bear_case, bull_case, key_assumptions}`

### 2. `ComparablesFetcherTool(BaseTool)`

```python
name = "Comparable Companies Fetcher"
description = "Fetches EV/EBITDA, P/E, EV/Revenue multiples for comparable companies"
```

**`_run(ticker, sector) -> str`**
1. Get sector peers from yfinance
2. Fetch EV/EBITDA, P/E, EV/Revenue for each peer
3. Calculate median and 25th/75th percentile multiples
4. Apply to target company to get implied valuation range
5. Return: `{multiples_table, implied_value_range, trading_premium_discount}`

### 3. `SynergyModelTool(BaseTool)`

```python
name = "M&A Synergy Model"
description = "Models revenue and cost synergies for a potential acquisition"
```

**`_run(acquirer_ticker, target_ticker) -> str`**

Revenue synergies:
- Cross-sell: 10–15% of target revenue
- Market expansion: 5–10%
- Pricing power improvement

Cost synergies:
- Overlapping headcount (fetch employee counts from yfinance info)
- Shared IT/infrastructure (3–5% of combined opex)
- Procurement scale (2–4% of combined COGS)

Phase-in schedule: Year 1: 30%, Year 2: 70%, Year 3: 100%

NPV of synergies at WACC.

Return: `{revenue_synergies_by_year, cost_synergies_by_year, total_synergy_npv, key_risks}`

### 4. `RegulatoryCheckerTool(BaseTool)`

```python
name = "Regulatory Risk Checker"
description = "Checks CCI (Competition Commission of India) thresholds and regulatory risks"
```

**`_run(acquirer_ticker, target_ticker) -> str`**

CCI threshold check:
- Combined assets > INR 1,000 Cr **OR** combined turnover > INR 3,000 Cr → mandatory CCI filing

Sector-specific approvals needed:
- Banking → RBI approval
- Telecom → TRAI clearance
- Pharma → DCGI review

Return: `{cci_filing_required, sector_approvals_needed, estimated_approval_timeline, risk_level}`

### 5. `PrecedentTransactionsTool(BaseTool)`

```python
name = "Precedent Transactions Analyzer"
description = "Finds comparable M&A transactions and deal multiples"
```

**`_run(sector, deal_size_range) -> str`**
1. Search for recent M&A deals in same sector (past 3 years) via web search
2. Extract: target, acquirer, deal value, EV/EBITDA paid, EV/Revenue paid, premium to market price
3. Return table with median multiples

---

## agents.py — 5 CrewAI Agents

Use `LLM: ChatOpenAI(model=settings.openai_model)` for all agents.
All agents: `verbose=True`.

| Agent var | role | goal | tools | allow_delegation |
|---|---|---|---|---|
| `target_analyst` | "Senior Financial Analyst" | "Provide comprehensive fundamental analysis of acquisition target" | DCFCalculatorTool, ComparablesFetcherTool | False |
| `comps_analyst` | "Comparable Transactions Specialist" | "Identify relevant comparable companies and transactions" | ComparablesFetcherTool, PrecedentTransactionsTool | False |
| `synergy_modeller` | "M&A Integration Specialist" | "Quantify revenue and cost synergies with assumptions" | SynergyModelTool | False |
| `risk_assessor` | "Regulatory and Risk Analyst" | "Identify and score all deal risks" | RegulatoryCheckerTool | False |
| `deal_structurer` | "Investment Banking MD" | "Recommend optimal deal structure and pricing" | DCFCalculatorTool, SynergyModelTool | **True** |

Backstories should be 2–3 sentences each, referencing Indian equity markets experience.

---

## tasks.py — 5 Task Definitions

One task per agent. Each `Task` specifies:
- `description`: detailed instructions referencing the acquirer/target tickers
- `expected_output`: exact format (e.g., "JSON with keys: dcf_value, comps_value, recommendation_price")
- `agent`: the assigned agent

Task descriptions should reference outputs from prior tasks (use CrewAI context passing).

**Deal Structurer task** is last and synthesizes all prior outputs into a final deal recommendation.

---

## crew.py — MAEvaluationCrew

### Class: `MAEvaluationCrew`

**`async evaluate_target(acquirer_ticker: str, target_ticker: str) -> MAReport`**

```python
Crew(
    agents=[target_analyst, comps_analyst, synergy_modeller, risk_assessor, deal_structurer],
    tasks=[...all 5 tasks...],
    process=Process.hierarchical,
    manager_llm=ChatOpenAI(model=settings.openai_model),
    memory=True,
    verbose=True,
)
```

Run via `crew.kickoff_async(inputs={"acquirer": acquirer_ticker, "target": target_ticker})`.

Parse the string result into an `MAReport` dataclass (defined in `schemas.py`).

**`generate_pdf_memo(report: MAReport) -> bytes`**

Use Jinja2 to render HTML template → WeasyPrint to convert to PDF bytes.

PDF sections:
1. Executive Summary
2. Target Company Analysis
3. Valuation (DCF + Comps)
4. Synergy Analysis
5. Risk & Regulatory Assessment
6. Deal Structure Recommendation

Return raw PDF bytes (caller saves to `settings.reports_dir`).

---

## report_generator.py

Standalone module for the Jinja2 HTML template and WeasyPrint rendering.

**Template** (`templates/investment_memo.html`): Professional investment banking style.
- QuantaCore letterhead
- Color scheme: navy (#1a3a5c) and gold (#c9a227)
- Tables for all quantitative data
- Numbered sections with page breaks between major sections

**`render_memo(report: MAReport) -> bytes`**
- Load template with `jinja2.Environment(loader=FileSystemLoader(...))`
- Render HTML
- Convert with `weasyprint.HTML(string=html_content).write_pdf()`
- Return bytes
