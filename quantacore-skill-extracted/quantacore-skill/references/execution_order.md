# Execution Order — 61 Files, 11 Phases

Follow this order **exactly**. Do not skip ahead.

---

## PHASE 1 — Foundation
*(Nothing else compiles without these)*

1. `quantacore-finance/` — create project root
2. `pyproject.toml` — project metadata, build system
3. `requirements.txt` — exact versions (see `environment_setup.md`)
4. `.env.example` — complete (see `environment_setup.md`)
5. `.gitignore` — Python standard + custom additions
6. `src/config.py` — **copy exactly** from `config_py.md`
7. All `__init__.py` files with `__all__ = []`:
   - `src/__init__.py`
   - `src/api/__init__.py`
   - `src/api/routes/__init__.py`
   - `src/knowledge/__init__.py`
   - `src/finsage/__init__.py`
   - `src/crew/__init__.py`
   - `src/earnings/__init__.py`
   - `src/data/__init__.py`
   - `src/data/fetchers/__init__.py`
   - `src/data/processors/__init__.py`
   - `src/monitoring/__init__.py`
   - `tests/__init__.py`
8. `src/data/schemas.py` — ALL dataclasses

---

## PHASE 2 — Knowledge Layer

9. `src/knowledge/neo4j_client.py`
10. `src/knowledge/temporal_graph.py`
11. `src/knowledge/vector_store.py`
12. `src/knowledge/graph_rag_engine.py`

---

## PHASE 3 — FinSage

13. `src/finsage/preference_generator.py`
14. `src/finsage/trainer.py`
15. `src/finsage/evaluator.py`
16. `src/finsage/inference.py`

---

## PHASE 4 — SynergyCrew

17. `src/crew/tools.py` (all 5 tools)
18. `src/crew/agents.py`
19. `src/crew/tasks.py`
20. `src/crew/crew.py`
21. `src/crew/report_generator.py`

---

## PHASE 5 — EarningsAlpha

22. `src/earnings/audio_processor.py`
23. `src/earnings/slide_scorer.py`
24. `src/earnings/text_analyzer.py`
25. `src/earnings/fusion_model.py`
26. `src/earnings/backtester.py`

---

## PHASE 6 — Data Layer

27. `src/data/fetchers/yfinance_fetcher.py`
28. `src/data/fetchers/nse_fetcher.py`
29. `src/data/fetchers/earnings_fetcher.py`
30. `src/data/processors/filing_parser.py`
31. `src/data/processors/graph_populator.py`

---

## PHASE 7 — Monitoring

32. `src/monitoring/experiment_tracker.py`
33. `src/monitoring/drift_detector.py`

---

## PHASE 8 — API

34. `src/api/routes/health.py`
35. `src/api/routes/rag.py`
36. `src/api/routes/finsage.py`
37. `src/api/routes/crew.py`
38. `src/api/routes/earnings.py`
39. `src/api/routes/data.py`
40. `src/api/main.py`

---

## PHASE 9 — Scripts

41. `scripts/setup_neo4j.py`
42. `scripts/ingest_nifty50.py`
43. `scripts/train_finsage.py`
44. `scripts/build_faiss_index.py`
45. `scripts/run_backtest.py`

---

## PHASE 10 — Tests

46. `tests/conftest.py`
47. `tests/test_temporal_graph.py`
48. `tests/test_vector_store.py`
49. `tests/test_graph_rag_engine.py`
50. `tests/test_crew_tools.py`
51. `tests/test_earnings_pipeline.py`
52. `tests/test_api_routes.py`
53. `tests/test_data_schemas.py`

---

## PHASE 11 — Infrastructure

54. `Dockerfile`
55. `docker-compose.yml`
56. `Makefile`
57. `monitoring/prometheus.yml`
58. `monitoring/grafana/dashboard.json`
59. `.github/workflows/ci.yml`
60. `.github/workflows/cd.yml`
61. `README.md`
62. `pytest.ini`

*(62 total including pytest.ini — the original count of 61 omitted pytest.ini from the numbered list)*

---

## After Each Phase: Smoke Test

Before moving to the next phase, run:
```bash
python -c "import src.<module>; print('OK')"
```

For Phase 1: `python -c "from src.config import get_settings; print(get_settings())"`

For Phase 2: `python -c "from src.knowledge.graph_rag_engine import GraphRAGEngine; print('OK')"`

For Phase 8: `python -c "from src.api.main import app; print('OK')"`
