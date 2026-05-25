# Data Layer — Phase 6 Specs

---

## yfinance_fetcher.py

### Class: `YFinanceFetcher`

**Critical**: yfinance returns `None` for many fields. Always `.get()` with defaults. Never access dict keys directly.

**`fetch_fundamentals(ticker: str) -> CompanyFundamentals`**

Fetch from `yf.Ticker(ticker)`:
- `.info` → market_cap, enterprise_value, sector, industry, employee_count
- `.financials` → revenue, EBITDA, net_income, operating_income (rows: "Total Revenue", "EBITDA", "Net Income")
- `.balance_sheet` → total_debt, total_equity, total_assets
- `.cashflow` → FCF = operating_cash_flow - capex
- `.quarterly_financials` → same as financials but quarterly

None-handling pattern:
```python
revenue = financials.loc["Total Revenue"].iloc[0] if "Total Revenue" in financials.index else None
```

Return `CompanyFundamentals` with every field explicitly typed as `float | None`.

**`fetch_price_history(ticker: str, years: int = 5) -> pd.DataFrame`**

```python
df = yf.download(ticker, period=f"{years}y", auto_adjust=True)
df["daily_return"] = df["Close"].pct_change()
df["volatility_21d"] = df["daily_return"].rolling(21).std() * np.sqrt(252)
# Beta vs NIFTY50
nifty = yf.download("^NSEI", period=f"{years}y", auto_adjust=True)["Close"].pct_change()
df["beta_63d"] = df["daily_return"].rolling(63).cov(nifty) / nifty.rolling(63).var()
```

**`fetch_corporate_actions(ticker: str) -> list[CorporateAction]`**

```python
t = yf.Ticker(ticker)
dividends = t.dividends   # pd.Series indexed by date
splits = t.splits          # pd.Series indexed by date
```

Map to `CorporateAction` dataclasses with `action_type`, `date`, `value`.

---

## nse_fetcher.py

### Class: `NSEFetcher`

Scrapes NSE India public filing data (SEBI EDGAR equivalent).

**`fetch_annual_report_url(ticker: str, fiscal_year: str) -> str | None`**

NSE base URL: `https://www.nseindia.com/companies-listing/corporate-filings-annual-reports`

Use `httpx` with proper headers (NSE requires `User-Agent` and `Referer`). Return PDF download URL.

**`download_filing(url: str, save_path: Path) -> Path`**

Download with streaming (`httpx.stream`). Show progress with `tqdm`. Return path to saved file.

Add retry with `tenacity`: 3 attempts, 5s exponential backoff, on `httpx.RequestError`.

---

## earnings_fetcher.py

### Class: `EarningsFetcher`

**`fetch_earnings_audio(ticker: str, quarter: str) -> str | None`**

Scrapes IR page for audio URLs. Common IR page patterns:
- `https://www.{company-name}.com/investors/earnings`
- Look for `.mp3`, `.wav`, `.m4a` links

Return direct URL or None if not found.

**`fetch_earnings_slides(ticker: str, quarter: str) -> str | None`**

Same IR page, look for PDF links containing "presentation", "slides", "earnings".

---

## filing_parser.py

### Class: `FilingParser`

**`parse_annual_report(pdf_path: Path) -> list[Document]`**

1. Open with `pdfplumber.open(pdf_path)`
2. Extract text page by page, preserving table structure
3. Split into chunks: 512 tokens, 50-token overlap (use `langchain.text_splitter.RecursiveCharacterTextSplitter`)
4. Each chunk: `Document(page_content=text, metadata={"source": str(pdf_path), "page": page_num, "ticker": ticker, "fiscal_year": fy})`

**`extract_financial_tables(pdf_path: Path) -> dict[str, pd.DataFrame]`**

Use `pdfplumber` table extraction. Return `{"P&L": df, "Balance Sheet": df, "Cash Flow": df}`.

---

## graph_populator.py

### Class: `GraphPopulator`

**`populate_from_fundamentals(fundamentals: CompanyFundamentals, ticker: str, fiscal_year: str) -> None`**

For each financial metric in `CompanyFundamentals`, create a `TemporalFact` and call `temporal_graph.store_fact()`.

Key metrics to store:
```
Revenue, EBITDA, Net_Income, FCF, Total_Debt, Equity, EPS, ROCE, ROE,
NPA_Ratio (banks only), Gross_Margin, EBITDA_Margin
```

Skip `None` values — do not store facts with null values.

**`populate_nifty50(fiscal_years: list[str] = None) -> None`**

Default `fiscal_years = ["FY2021", "FY2022", "FY2023", "FY2024"]`.

```python
for ticker in NIFTY50_TICKERS:
    for fy in fiscal_years:
        try:
            fundamentals = yfinance_fetcher.fetch_fundamentals(ticker)
            await self.populate_from_fundamentals(fundamentals, ticker, fy)
            logger.info(f"Populated {ticker} {fy}")
        except Exception as e:
            logger.warning(f"Skipped {ticker} {fy}: {e}")
```

Use `tqdm` for progress display. Handle missing tickers gracefully — log and continue.
