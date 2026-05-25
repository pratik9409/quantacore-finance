# FinSage — Phase 3 Specs

Build order: `preference_generator.py` → `trainer.py` → `evaluator.py` → `inference.py`

---

## preference_generator.py

Generates 5,000 DPO preference pairs from SEC EDGAR analyst excerpts vs Reddit retail analysis.

### Class: `PreferenceDataGenerator`

**`generate_pairs(n_pairs: int = 5000) -> Dataset`**

Steps:
1. **`fetch_analyst_excerpts()`** — Download public analyst report excerpts from SEC EDGAR using `requests` + `BeautifulSoup`. Parse research reports for clean analytical paragraphs (≥100 words, contains financial metrics).

2. **`fetch_retail_analysis()`** — Use Reddit PRAW API to fetch posts from `r/IndiaInvestments`, `r/Nifty` about the same companies.

3. **Topic matching** — Embed both sets with `sentence-transformers/all-MiniLM-L6-v2`. For each analyst excerpt, find the closest retail post. Filter pairs where `cosine_similarity > 0.6` (same topic) but quality visibly differs.

4. **GPT-4o quality judge** — For each candidate pair, score on:
   - `depth` (1–5): How much domain knowledge is demonstrated?
   - `accuracy` (1–5): Are the claims verifiable and specific?
   - `actionability` (1–5): Does it produce a clear investment thesis?
   Keep pairs where `chosen_score - rejected_score >= 3`.

5. **Format** as HuggingFace `Dataset` with columns: `{prompt, chosen, rejected}`.

---

## trainer.py

### Class: `FinSageDPOTrainer`

**`load_base_model(quantize_4bit: bool = True) -> tuple[AutoModelForCausalLM, AutoTokenizer]`**

- Load `Mistral-7B-Instruct-v0.3` from HuggingFace with `BitsAndBytesConfig`:
  - `load_in_4bit=True`, `bnb_4bit_compute_dtype=torch.bfloat16`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_quant_type="nf4"`
- Apply LoRA via `get_peft_model()`:
  - `r=16`, `lora_alpha=32`
  - `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`
  - `lora_dropout=0.05`, `bias="none"`
- Return `(model, tokenizer)`

**`train(dataset: Dataset, run_name: str) -> str`**

DPOConfig parameters:
```python
DPOConfig(
    beta=0.1,
    max_length=1024,
    max_prompt_length=512,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=5e-7,
    num_train_epochs=3,
    warmup_ratio=0.1,
    lr_scheduler_type="cosine",
    logging_steps=10,
    eval_steps=50,
    save_steps=100,
    report_to="wandb",
    fp16=True,
    output_dir=str(settings.checkpoints_dir / "finsage"),
    run_name=run_name,
)
```

W&B metrics to log: `loss`, `perplexity`, `chosen_rewards`, `rejected_rewards`, `reward_margin`.

Save best checkpoint to `checkpoints/finsage/`. Return checkpoint path.

---

## evaluator.py

### Class: `FinSageEvaluator`

**`evaluate_on_financebench(model_fn: Callable, n_samples: int = 100) -> dict`**

- Load FinanceBench dataset (HuggingFace: `PatronusAI/financebench`)
- For each sample: run `model_fn(question)`, compare to ground truth
- Metrics: exact match, F1, ROUGE-L
- Return `{exact_match, f1, rouge_l, n_samples}`

**`run_custom_benchmark(model_fn: Callable) -> dict`**

20 hand-crafted questions covering: revenue growth queries, leadership change queries, M&A synergy estimation, sector comparison — all answerable from Nifty50 data. Graded by GPT-4o judge on a 1–5 scale.

---

## inference.py

### Class: `FinSageInference`

**`__init__(checkpoint_path: Path | None = None)`**
- If `checkpoint_path` exists and is valid: load fine-tuned model (PEFT + base) for local inference
- Else: configure GPT-4o fallback. Log which mode is active at INFO level.

**`async analyze(query: str, context: str = "", stream: bool = False) -> str | AsyncGenerator`**

- Build prompt: `[INST] {context}\n\n{query} [/INST]` (Mistral instruction format)
- If local model: generate with `max_new_tokens=settings.finsage_max_tokens`
- If GPT-4o fallback: call OpenAI chat completions API

**GPT-4o fallback system prompt:**
```
You are a senior financial analyst at a tier-1 investment bank.
Provide institutional-quality analysis with:
- Specific data citations with fiscal years
- Quantitative reasoning (numbers, percentages, multiples)
- Bull/bear case scenarios with distinct assumptions
- Actionable conclusions with explicit catalysts
Never be vague. If data is unavailable, say so explicitly.
```
