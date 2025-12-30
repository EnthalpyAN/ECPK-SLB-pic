"""
Main RAG engine with multi-turn query rewriting and retrieval.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from rag_config import MAX_REWRITE_ROUNDS, TOP_K_DOCS, USE_LOCAL_LLM
from RAG_main.query_rewriter import QueryRewriter
from RAG_main.rerank_service import QwenRerankService
from RAG_main.vector_store import FAISSVectorStore


class RAGEngine:
    """Main RAG engine with query rewriting and multi-turn retrieval."""
    
    def __init__(
        self,
        vector_store: FAISSVectorStore,
        query_rewriter: Optional[QueryRewriter] = None,
        rerank_service: Optional[QwenRerankService] = None
    ):
        self.vector_store = vector_store
        # Query rewriter uses LLM (online API by default)
        self.query_rewriter = query_rewriter or QueryRewriter(use_local=USE_LOCAL_LLM)
        # Rerank service (local by default)
        self.rerank_service = rerank_service or QwenRerankService()
    
    def retrieve(
        self,
        query: str,
        top_k: int = TOP_K_DOCS,
        max_rewrite_rounds: int = MAX_REWRITE_ROUNDS,
        conversation_history: Optional[List[dict]] = None,
        use_rerank: bool = True
    ) -> Tuple[List[Tuple[str, dict, float]], List[str]]:
        """
        Retrieve relevant documents with multi-turn query rewriting.
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            max_rewrite_rounds: Maximum number of query rewriting rounds
            conversation_history: Previous conversation turns
            use_rerank: Whether to use reranking
        
        Returns:
            Tuple of (results, rewritten_queries) where:
            - results: List of (chunk_text, metadata, score) tuples
            - rewritten_queries: List of rewritten query strings (including original)
        """
        all_results = []
        seen_chunks = set()
        rewritten_queries = [query]  # Track all queries used
        
        # Always do at least one retrieval with the original query.
        current_query = query
        retrieved_context: Optional[str] = None

        # Heuristic: only trigger query rewriting loops when it is likely to help.
        enable_rewrite = max_rewrite_rounds > 1 and getattr(self.query_rewriter, "should_rewrite", lambda _q: True)(query)

        rounds = max_rewrite_rounds if enable_rewrite else 1

        for round_num in range(rounds):
            # Retrieve with current query
            results = self.vector_store.search(current_query, top_k=top_k * 2)

            added = 0
            for chunk_text, metadata, distance in results:
                chunk_id = f"{metadata.get('source', '')}_{metadata.get('chunk_id', 0)}"
                if chunk_id not in seen_chunks:
                    all_results.append((chunk_text, metadata, distance))
                    seen_chunks.add(chunk_id)
                    added += 1

            # Rewrite query for next round (if enabled)
            if enable_rewrite and round_num < rounds - 1:
                # Use best current results as context for rewriting
                if all_results:
                    top_ctx = sorted(all_results, key=lambda x: x[2])[:3]
                    retrieved_context = "\n".join([chunk for chunk, _, _ in top_ctx])
                else:
                    retrieved_context = None

                rewritten = self.query_rewriter.rewrite_query(
                    original_query=query,
                    conversation_history=conversation_history,
                    retrieved_context=retrieved_context,
                ).strip()

                # Only continue if query actually changed; otherwise stop early
                if rewritten and rewritten.lower() != current_query.lower():
                    current_query = rewritten
                    rewritten_queries.append(rewritten)
                else:
                    break

            # If we are not learning anything new, stop early (prevents useless extra rounds)
            if enable_rewrite and round_num > 0 and added == 0:
                break
        
        # Select top results
        all_results = sorted(all_results, key=lambda x: x[2])[:top_k * 2]
        
        # Rerank if enabled
        if use_rerank and len(all_results) > 1:
            chunk_texts = [chunk for chunk, _, _ in all_results]
            reranked = self.rerank_service.rerank(query, chunk_texts, top_k=top_k)
            
            # Map reranked results back to full results
            reranked_results = []
            reranked_texts = {text for text, _ in reranked}
            
            for chunk_text, metadata, distance in all_results:
                if chunk_text in reranked_texts:
                    # Find score from reranking
                    rerank_score = next(
                        (score for text, score in reranked if text == chunk_text),
                        1.0 - distance
                    )
                    reranked_results.append((chunk_text, metadata, rerank_score))
            
            # Sort by rerank score
            reranked_results.sort(key=lambda x: x[2], reverse=True)
            return reranked_results[:top_k], rewritten_queries
        
        # Return top results without reranking
        return all_results[:top_k], rewritten_queries
    
    def get_context(self, query: str, top_k: int = TOP_K_DOCS) -> str:
        """
        Get context string from retrieved documents.
        
        Returns:
            Formatted context string
        """
        results, _ = self.retrieve(query, top_k=top_k)
        
        context_parts = []
        for i, (chunk_text, metadata, score) in enumerate(results, 1):
            source = Path(metadata.get('source', 'unknown')).stem
            context_parts.append(
                f"[Document {i} - {source}]\n{chunk_text}\n"
            )
        
        return "\n".join(context_parts)

