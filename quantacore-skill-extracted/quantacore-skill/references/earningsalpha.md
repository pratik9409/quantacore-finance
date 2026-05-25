# EarningsAlpha — Phase 5 Specs

Build order: `audio_processor.py` → `slide_scorer.py` → `text_analyzer.py` → `fusion_model.py` → `backtester.py`

Each processor is **independent**. Test each before building fusion.

---

## audio_processor.py

### Class: `EarningsAudioProcessor`

**`transcribe(audio_path: str) -> WhisperTranscript`**
- Load with `openai-whisper` (`whisper.load_model("base")` or `"medium"` if GPU available)
- Transcribe with `word_timestamps=True`
- Return `WhisperTranscript` dataclass with: `{text, segments: list[{start, end, text}], language}`

**`extract_acoustic_features(transcript: WhisperTranscript, audio_path: str) -> AcousticFeatures`**

Load audio with `librosa.load(audio_path, sr=16000)`.

Features to extract:

| Feature | How to Calculate |
|---|---|
| `pause_rate` | Count pauses > 0.5s per minute of speech (gaps between transcript segments) |
| `speech_rate_variance` | Std dev of words-per-minute across 30s windows |
| `filler_density` | Count "um", "uh", "you know", "I mean" per 100 words in transcript |
| `pitch_variance` | `np.var(librosa.feature.spectral_centroid(y=y, sr=sr))` |
| `qa_hesitation_delta` | `pause_rate(qa_section) - pause_rate(prepared_section)` — positive = less prepared in Q&A |
| `answer_latency` | Average seconds before management answer begins after analyst question ends |

Split transcript into prepared remarks vs Q&A by detecting "Q&A", "questions", "operator" keywords.

---

## slide_scorer.py

### Class: `EarningsSlideScorer`

**`__init__(checkpoint_path: Path | None = None)`**
- Primary: load fine-tuned ViT (`google/vit-base-patch16-224`) from checkpoint
- Fallback (no checkpoint): use GPT-4 Vision API to classify each slide
- Log which mode is active

**`score_slides(pdf_path: str) -> SlideFeatures`**

1. Extract all slides as images using `fitz.open(pdf_path)` → `page.get_pixmap()`
2. For each slide, classify into:
   - `FORWARD_LOOKING` — projections, guidance, outlook, targets
   - `BACKWARD_LOOKING` — historical results, actuals
   - `OPERATIONAL` — business updates, KPIs, non-financial
3. Detect `GUIDANCE_PRESENT`: does the slide include FY guidance metrics with specific numbers?
4. Calculate:
   - `forward_ratio = forward_looking_count / total_slides`
   - `guidance_present: bool`
   - `visual_complexity`: count of chart elements per slide (simple bar = 1, multi-axis = 3+)
   - `hidden_metrics: int` — slides with financial data but no explicit labels (obfuscation signal)

Return `SlideFeatures` dataclass.

---

## text_analyzer.py

### Class: `EarningsTextAnalyzer`

**`__init__()`**
- Load FinBERT: `ProsusAI/finbert` from HuggingFace (sentiment: positive/negative/neutral)
- Hedging classifier: fine-tune `bert-base-uncased` on hedging language dataset OR use regex-based fallback

**`analyze(transcript_text: str) -> TextFeatures`**

| Feature | How to Calculate |
|---|---|
| `hedging_density` | Count per 100 words: "approximately", "we believe", "subject to", "we expect", "may", "could", "should", "if conditions permit" |
| `guidance_confidence_score` | FinBERT sentiment mean on sentences containing: "next year", "FY", "guidance", "outlook" |
| `script_qa_consistency` | Embed prepared section + Q&A section → cosine similarity. Low = management deviating |
| `negative_acceleration` | `hedging_density(last_30%) - hedging_density(first_30%)` — positive = increasing nervousness |

Use `sentence-transformers/all-MiniLM-L6-v2` for the consistency embedding.

Return `TextFeatures` dataclass.

---

## fusion_model.py

### Class: `EarningsAlphaFusionModel`

**Feature vector** (13 features, in this exact order):
```python
[
    pause_rate, speech_rate_variance, filler_density, pitch_variance,
    qa_hesitation_delta, answer_latency,          # 6 acoustic features
    forward_ratio, guidance_present,               # 2 slide features  (guidance_present cast to float)
    visual_complexity,                             # 1 slide feature
    hedging_density, guidance_confidence_score,    # 2 text features
    script_qa_consistency, negative_acceleration,  # 2 text features
]
```

**`build_feature_vector(acoustic, slides, text) -> np.ndarray`** → shape `(13,)`

**`predict(acoustic, slides, text) -> EarningsSignal`**
- `prob = model.predict_proba([X])[0][1]`
- `signal_strength`: "STRONG_SHORT" if prob > 0.80, "MODERATE_SHORT" if 0.65–0.80, "NEUTRAL" if < 0.65
- `feature_contributions`: SHAP values via `shap.TreeExplainer`
- Return `EarningsSignal(revision_probability=prob, signal_strength=..., feature_contributions=...)`

**`train(X_train, y_train) -> dict`**

XGBoost config:
```python
XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    scale_pos_weight=neg_count/pos_count,  # auto-calculate
    eval_metric="aucpr",
    use_label_encoder=False,
)
```

5-fold cross-validation. Log `cv_auc`, `cv_precision`, `cv_recall`, `feature_importances` to W&B.

---

## backtester.py

### Class: `EarningsAlphaBacktester`

**`run_backtest(signals, prices_df, threshold=0.70) -> BacktestResult`**

1. Filter: signals where `revision_probability > threshold`
2. For each signal: simulate **short position** held for 30 days after earnings announcement date
3. Use `vectorbt`:
   ```python
   pf = vbt.Portfolio.from_signals(prices, entries=short_entries, exits=short_exits, short_entries=..., ...)
   ```
4. Calculate:
   - Total return vs buy-and-hold benchmark
   - Sharpe ratio (annualized)
   - Maximum drawdown
   - Win rate (% of short trades that were profitable)
5. **Multimodal vs text-only baseline comparison**: Run same strategy using only text features (zero out acoustic + slide features). Report the uplift.

Return `BacktestResult` with all metrics and a comparison DataFrame.
