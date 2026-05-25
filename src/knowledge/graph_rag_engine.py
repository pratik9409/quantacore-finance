"""QuantaCore Knowledge Layer — LangGraph Hybrid RAG Engine.

Orchestrates temporal graph queries (Neo4j) and vector search (FAISS)
through a LangGraph state machine with intent classification, routing,
retrieval, merging, and synthesis nodes.
"""

from __future__ import annotations

__all__ = ["GraphRAGEngine"]

import asyncio
import time
from typing import TYPE_CHECKING, Any

import httpx
from langgraph.graph import END, StateGraph
from loguru import logger
from typing_extensions import TypedDict

from src.config import Settings, get_settings
from src.knowledge.temporal_graph import TemporalGraphManager

if TYPE_CHECKING:
    from src.knowledge.neo4j_client import Neo4jClient
    from src.knowledge.vector_store import VectorStore


class RAGState(TypedDict, total=False):
    """State flowing through the RAG graph."""

    query: str
    temporal_intent: dict[str, Any]
    graph_results: list[dict[str, Any]]
    vector_results: list[dict[str, Any]]
    reranked_results: list[dict[str, Any]]
    answer: str
    sources: list[dict[str, Any]]
    routing_reason: str
    latency_ms: float


class GraphRAGEngine:
    """LangGraph-based hybrid retrieval engine.

    Combines Neo4j temporal graph queries with FAISS vector search,
    routing automatically based on query intent.

    Args:
        neo4j_client: Async Neo4j client.
        vector_store: FAISS vector store instance.
        settings: Application settings.
    """

    def __init__(
        self,
        neo4j_client: Neo4jClient,
        vector_store: VectorStore,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._neo4j = neo4j_client
        self._temporal = TemporalGraphManager(neo4j_client, self._settings)
        self._vector = vector_store
        self._graph = self._build_graph()

    # ── Graph Construction ───────────────────────────────────────────────

    def _build_graph(self) -> Any:
        """Build and compile the LangGraph state machine.

        Returns:
            Compiled LangGraph runnable.
        """
        workflow = StateGraph(RAGState)

        workflow.add_node("intent_classifier", self._intent_classifier)
        workflow.add_node("graph_retrieval", self._graph_retrieval_node)
        workflow.add_node("vector_retrieval", self._vector_retrieval_node)
        workflow.add_node("hybrid_retrieval", self._hybrid_retrieval_node)
        workflow.add_node("result_merger", self._result_merger_node)
        workflow.add_node("synthesis", self._synthesis_node)

        workflow.set_entry_point("intent_classifier")

        workflow.add_conditional_edges(
            "intent_classifier",
            self._temporal_router,
            {
                "graph_retrieval": "graph_retrieval",
                "vector_retrieval": "vector_retrieval",
                "hybrid_retrieval": "hybrid_retrieval",
            },
        )

        workflow.add_edge("graph_retrieval", "result_merger")
        workflow.add_edge("vector_retrieval", "result_merger")
        workflow.add_edge("hybrid_retrieval", "result_merger")
        workflow.add_edge("result_merger", "synthesis")
        workflow.add_edge("synthesis", END)

        return workflow.compile()

    # ── Node Implementations ─────────────────────────────────────────────

    async def _intent_classifier(self, state: RAGState) -> dict[str, Any]:
        """Extract temporal intent from the user query via GPT-4o-mini.

        Args:
            state: Current RAG state.

        Returns:
            Updated state with temporal_intent populated.
        """
        query = state["query"]
        system_prompt = (
            "You are a financial query intent classifier. Analyse the query and "
            "return a JSON object with: has_specific_date (bool), "
            "date_range ([from, to] or null), is_leadership_query (bool), "
            "is_comparison (bool), tickers (list[str]), metric_type (str or null). "
            "Return ONLY valid JSON."
        )
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._settings.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._settings.openai_mini_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": query},
                        ],
                        "temperature": 0.0,
                        "max_tokens": 200,
                        "response_format": {"type": "json_object"},
                    },
                )
                resp.raise_for_status()
                import json

                intent = json.loads(resp.json()["choices"][0]["message"]["content"])
        except Exception as exc:
            logger.warning("Intent classification failed, defaulting to vector: {e}", e=exc)
            intent = {
                "has_specific_date": False,
                "date_range": None,
                "is_leadership_query": False,
                "is_comparison": False,
                "tickers": [],
                "metric_type": None,
            }

        logger.info("Intent classified: {i}", i=intent)
        return {"temporal_intent": intent}

    def _temporal_router(self, state: RAGState) -> str:
        """Route to the appropriate retrieval node based on intent.

        Args:
            state: Current RAG state with temporal_intent.

        Returns:
            Node name to route to.
        """
        intent = state.get("temporal_intent", {})
        has_date = intent.get("has_specific_date", False)
        is_leadership = intent.get("is_leadership_query", False)
        is_comparison = intent.get("is_comparison", False)
        date_range = intent.get("date_range")

        if has_date or is_leadership:
            logger.info("Routing to graph retrieval (temporal/leadership query)")
            return "graph_retrieval"
        elif is_comparison and date_range:
            logger.info("Routing to hybrid retrieval (comparison query)")
            return "hybrid_retrieval"
        else:
            logger.info("Routing to vector retrieval (general query)")
            return "vector_retrieval"

    async def _graph_retrieval_node(self, state: RAGState) -> dict[str, Any]:
        """Retrieve from Neo4j temporal graph.

        Args:
            state: Current RAG state.

        Returns:
            Updated state with graph_results and routing_reason.
        """
        query = state["query"]
        try:
            cypher = await self._temporal.generate_timeline_cypher(query)
            results = await self._neo4j.execute_query(cypher)
            logger.info("Graph retrieval returned {n} results", n=len(results))
            return {
                "graph_results": results,
                "routing_reason": "Temporal/leadership query routed to Neo4j graph",
            }
        except (ConnectionError, RuntimeError) as exc:
            logger.warning("Graph retrieval failed, falling back: {e}", e=exc)
            return {
                "graph_results": [],
                "routing_reason": f"Graph retrieval failed ({exc}), using fallback",
            }

    async def _vector_retrieval_node(self, state: RAGState) -> dict[str, Any]:
        """Retrieve from FAISS vector store.

        Args:
            state: Current RAG state.

        Returns:
            Updated state with vector_results and routing_reason.
        """
        query = state["query"]
        top_k = self._settings.rag_top_k
        results = self._vector.search(query, top_k=top_k)
        logger.info("Vector retrieval returned {n} results", n=len(results))
        return {
            "vector_results": results,
            "routing_reason": "General query routed to FAISS vector store",
        }

    async def _hybrid_retrieval_node(self, state: RAGState) -> dict[str, Any]:
        """Run both graph and vector retrieval in parallel.

        Args:
            state: Current RAG state.

        Returns:
            Updated state with both graph_results and vector_results.
        """
        graph_task = self._graph_retrieval_node(state)
        vector_task = self._vector_retrieval_node(state)
        graph_result, vector_result = await asyncio.gather(
            graph_task,
            vector_task,
            return_exceptions=True,
        )

        merged: dict[str, Any] = {"routing_reason": "Hybrid retrieval (graph + vector)"}
        if isinstance(graph_result, dict):
            merged["graph_results"] = graph_result.get("graph_results", [])
        else:
            merged["graph_results"] = []
        if isinstance(vector_result, dict):
            merged["vector_results"] = vector_result.get("vector_results", [])
        else:
            merged["vector_results"] = []

        return merged

    async def _result_merger_node(self, state: RAGState) -> dict[str, Any]:
        """Merge and rerank results from graph and vector retrieval.

        Args:
            state: Current RAG state.

        Returns:
            Updated state with reranked_results.
        """
        graph_results = state.get("graph_results", [])
        vector_results = state.get("vector_results", [])

        merged: list[dict[str, Any]] = []
        seen_keys: set[str] = set()

        # Graph results get a relevance boost for temporal queries
        for r in graph_results:
            key = str(r)
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append({**r, "source_type": "graph", "relevance_boost": 1.2})

        for r in vector_results:
            text = r.get("text", "")
            if text not in seen_keys:
                seen_keys.add(text)
                merged.append(
                    {
                        "text": text,
                        "metadata": r.get("metadata", {}),
                        "score": r.get("score", 0.0),
                        "source_type": "vector",
                        "relevance_boost": 1.0,
                    }
                )

        merged.sort(
            key=lambda x: x.get("score", 0.0) * x.get("relevance_boost", 1.0),
            reverse=True,
        )

        logger.info(
            "Merged {n} results ({g} graph + {v} vector)",
            n=len(merged),
            g=len(graph_results),
            v=len(vector_results),
        )
        return {"reranked_results": merged[: self._settings.rag_top_k]}

    async def _synthesis_node(self, state: RAGState) -> dict[str, Any]:
        """Synthesise a final answer from reranked results via GPT-4o.

        Args:
            state: Current RAG state.

        Returns:
            Updated state with answer and sources.
        """
        results = state.get("reranked_results", [])
        query = state["query"]

        context_parts: list[str] = []
        sources: list[dict[str, Any]] = []
        for r in results:
            if "text" in r:
                context_parts.append(r["text"])
            else:
                context_parts.append(str(r))
            sources.append(
                {
                    "source_type": r.get("source_type", "unknown"),
                    "metadata": r.get("metadata", {}),
                }
            )

        context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant data found."

        system_prompt = (
            "You are a senior financial analyst. Synthesise a precise, data-driven "
            "answer from the provided context. Cite sources with dates. Be explicit "
            "about temporal validity. Flag if data is incomplete or uncertain."
        )

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self._settings.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self._settings.openai_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {
                                "role": "user",
                                "content": f"Context:\n{context}\n\nQuestion: {query}",
                            },
                        ],
                        "temperature": 0.2,
                        "max_tokens": 1000,
                    },
                )
                resp.raise_for_status()
                answer = resp.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            logger.error("Synthesis failed: {e}", e=exc)
            answer = (
                "I was unable to generate a complete answer due to a service error. "
                f"Error: {exc}"
            )

        return {"answer": answer, "sources": sources}

    # ── Public Interface ─────────────────────────────────────────────────

    async def query(self, question: str) -> dict[str, Any]:
        """Execute a full RAG pipeline for a financial question.

        Args:
            question: Natural-language financial question.

        Returns:
            Dict with answer, sources, routing_used, latency_ms.
        """
        start = time.perf_counter()
        initial_state: RAGState = {"query": question}

        result = await self._graph.ainvoke(initial_state)

        elapsed_ms = (time.perf_counter() - start) * 1000
        logger.info("RAG query completed in {ms:.0f}ms", ms=elapsed_ms)

        return {
            "answer": result.get("answer", ""),
            "sources": result.get("sources", []),
            "routing_used": result.get("routing_reason", ""),
            "latency_ms": round(elapsed_ms, 1),
        }
