"""
Query rewriting service using Qwen3 for multi-turn query refinement.
"""

from __future__ import annotations

import re
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from RAG_main.llm_service import LLMService

from rag_config import (
    USE_LOCAL_LLM,
    LLM_API_PROVIDER,
    OPENAI_API_KEY,
    OPENAI_API_BASE,
    OPENAI_MODEL,
    DEEPSEEK_API_KEY,
    DEEPSEEK_API_BASE,
    DEEPSEEK_MODEL,
    QWEN_API_BASE,
    QWEN_API_KEY,
    QWEN_CHAT_MODEL,
    LOCAL_LLM_MODEL,
)


class QueryRewriter:
    """Service for rewriting queries to improve retrieval."""

    # Simple guardrails for common colloquial finance questions (Chinese).
    # These are used only when the user query is short/colloquial and lacks finance keywords.
    _FINANCE_KEYWORDS = (
        "年报", "财报", "营收", "营业收入", "收入", "净利润", "利润", "毛利", "毛利率",
        "现金流", "经营现金流", "自由现金流", "资产负债率", "负债", "带息负债", "偿债",
        "分部", "主营业务", "收入结构", "成本", "费用", "费用率", "同比", "环比", "三年", "近三年",
        "管理层讨论", "MD&A", "风险因素", "关键财务指标", "审计"
    )

    _COLLOQUIAL_PATTERNS: List[tuple[re.Pattern, str]] = [
        (
            re.compile(r"(主要)?(怎么|靠什么|赚|挣钱|赚钱).{0,6}(钱|收入)?\??"),
            "公司主营业务及收入结构（按产品/业务板块/地区拆分），以及主要收入来源的变化原因"
        ),
        (
            re.compile(r"(有(没)?|会(不)?会)?(亏|亏钱|亏损).*\??"),
            "公司最近三年净利润是否为负（是否亏损）、亏损/扭亏的主要原因，以及经营现金流是否为负"
        ),
        (
            re.compile(r"(发展|前景|趋势|怎么样|好吗|稳不稳).*\??"),
            "公司最近三年营业收入、净利润、毛利率与经营现金流的变化趋势及主要驱动因素（结合年报MD&A）"
        ),
    ]
    
    def __init__(
        self,
        use_local: bool = USE_LOCAL_LLM,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        api_model: Optional[str] = None,
        local_model: Optional[str] = None
    ):
        self.use_local = use_local
        
        if use_local:
            # Lazy import to avoid circular dependency
            self.llm_service = None
            self._local_model = local_model or LOCAL_LLM_MODEL
        else:
            from openai import OpenAI
            
            # Determine API provider and settings
            provider = LLM_API_PROVIDER
            
            if provider == "openai":
                self.api_key = api_key or OPENAI_API_KEY
                self.api_base = api_base or OPENAI_API_BASE
                self.api_model = api_model or OPENAI_MODEL
                if not self.api_key:
                    raise ValueError("OPENAI_API_KEY is not set.")
            elif provider == "deepseek":
                self.api_key = api_key or DEEPSEEK_API_KEY
                self.api_base = api_base or DEEPSEEK_API_BASE
                self.api_model = api_model or DEEPSEEK_MODEL
                if not self.api_key:
                    raise ValueError("DEEPSEEK_API_KEY is not set.")
            elif provider == "qwen":
                self.api_key = api_key or QWEN_API_KEY
                self.api_base = api_base or QWEN_API_BASE
                self.api_model = api_model or QWEN_CHAT_MODEL
                if not self.api_key:
                    raise ValueError("QWEN_API_KEY is not set.")
            else:
                raise ValueError(f"Unsupported LLM_API_PROVIDER: {provider}")
            
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.api_base
            )

    def _is_colloquial_finance_query(self, q: str) -> bool:
        q = (q or "").strip()
        if not q:
            return False
        # Short and question-like, and doesn't already contain finance keywords.
        if len(q) > 30:
            return False
        q_lower = q.lower()
        if any(k.lower() in q_lower for k in self._FINANCE_KEYWORDS):
            return False
        return True

    def should_rewrite(self, query: str) -> bool:
        """
        Heuristic gate: avoid calling LLM rewrite for already-professional queries.
        Returns True for short/colloquial finance questions where rewriting tends to help retrieval.
        """
        q = (query or "").strip()
        if not q:
            return False
        if self._is_colloquial_finance_query(q):
            return True
        # Extra colloquial cues (kept conservative)
        q_lower = q.lower()
        colloquial_markers = ("呢", "啊", "呀", "嘛", "么", "咋", "怎么", "咋样", "多少", "多少钱", "赚不赚", "亏不亏")
        if any(m in q_lower for m in colloquial_markers) and not any(k.lower() in q_lower for k in self._FINANCE_KEYWORDS):
            return len(q) <= 60
        return False

    def _rule_based_rewrite(self, q: str) -> Optional[str]:
        if not self._is_colloquial_finance_query(q):
            return None
        for pat, target in self._COLLOQUIAL_PATTERNS:
            if pat.search(q):
                return target
        return None

    def _build_finance_system_prompt(self) -> str:
        # Keep this as a single system prompt so both API and local LLM paths benefit.
        return (
            "你是“财经年报检索”的查询改写器。你的目标是把用户的口语化/模糊问题，改写成更专业、"
            "更具体、适合在公司年报/财报（MD&A、分部信息、关键财务数据、合并报表附注等）中检索的问题。\n"
            "\n"
            "改写规则：\n"
            "1) 尽量补全为可检索的财务口径/指标（如：主营业务、收入结构、分部收入、营收/净利、毛利率、"
            "经营现金流、资产负债率、费用率等）。\n"
            "2) 若用户未给时间范围，默认用“报告期/最近三年”。\n"
            "3) 若用户给了公司名称/股票代码，必须保留；若未给，不要编造。\n"
            "4) 只输出“改写后的Query”一行，不要解释、不要加引号、不要编号。\n"
            "\n"
            "示例：\n"
            "用户：公司主要赚什么钱？\n"
            "输出：公司主营业务及收入结构（按业务板块/产品/地区拆分）以及主要收入来源\n"
            "用户：有没有亏钱？\n"
            "输出：最近三年净利润是否为负（是否亏损）以及亏损原因/扭亏因素\n"
            "用户：公司发展怎么样？\n"
            "输出：最近三年公司营收与利润变化趋势（含毛利率、经营现金流）及主要驱动因素\n"
        )
    
    def rewrite_query(
        self,
        original_query: str,
        conversation_history: Optional[List[dict]] = None,
        retrieved_context: Optional[str] = None
    ) -> str:
        """
        Rewrite query to improve retrieval.
        
        Args:
            original_query: Original user query
            conversation_history: Previous conversation turns (optional)
            retrieved_context: Previously retrieved context (optional)
        
        Returns:
            Rewritten query
        """
        # Fast path for common colloquial finance questions (keeps UX deterministic).
        rule_rewritten = self._rule_based_rewrite(original_query)
        if rule_rewritten:
            return rule_rewritten

        system_prompt = self._build_finance_system_prompt()

        messages = [{"role": "system", "content": system_prompt}]
        
        # Add conversation history if available
        if conversation_history:
            for turn in conversation_history[-3:]:  # Last 3 turns
                if 'user' in turn:
                    messages.append({"role": "user", "content": turn['user']})
                if 'assistant' in turn:
                    messages.append({"role": "assistant", "content": turn['assistant']})
        
        # Add current query
        query_prompt = f"原始问题：{original_query}\n\n"
        
        if retrieved_context:
            query_prompt += f"已检索到的相关片段（可能有用）：\n{retrieved_context[:500]}...\n\n"
        
        query_prompt += "改写后的Query："
        
        messages.append({"role": "user", "content": query_prompt})
        
        try:
            if self.use_local:
                # Lazy load LLM service
                if self.llm_service is None:
                    from RAG_main.llm_service import LLMService
                    self.llm_service = LLMService(use_local=True, local_model=self._local_model)
                
                # Use local model via LLM service
                context = retrieved_context or ""
                rewritten = self.llm_service.generate_answer(
                    query=query_prompt,
                    context=context,
                    system_prompt=system_prompt
                )
                rewritten = rewritten.strip().strip('"').strip("'")
                return rewritten
            else:
                # Use API
                response = self.client.chat.completions.create(
                    model=self.api_model,
                    messages=messages,
                    temperature=0.3,
                    max_tokens=200
                )
                
                rewritten = response.choices[0].message.content.strip()
                # Remove quotes if present
                rewritten = rewritten.strip('"').strip("'")
                return rewritten
        
        except Exception as e:
            print(f"[WARN] Query rewriting failed: {e}. Using original query.")
            return original_query
    
    def expand_query(self, query: str) -> List[str]:
        """
        Generate multiple query variations for better retrieval.
        
        Returns:
            List of query variations
        """
        prompt = (
            f"Generate 3 different ways to express this query for document search:\n"
            f"Query: {query}\n\n"
            f"Return only the 3 variations, one per line, no numbering."
        )
        
        try:
            if self.use_local:
                # Lazy load LLM service
                if self.llm_service is None:
                    from RAG_main.llm_service import LLMService
                    self.llm_service = LLMService(use_local=True, local_model=self._local_model)
                
                # Use local model
                variations_text = self.llm_service.generate_answer(
                    query=prompt,
                    context="",
                    system_prompt="You are a query expansion assistant."
                )
                variations = variations_text.strip().split('\n')
            else:
                # Use API
                response = self.client.chat.completions.create(
                    model=self.api_model,
                    messages=[
                        {"role": "system", "content": "You are a query expansion assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.5,
                    max_tokens=200
                )
                variations_text = response.choices[0].message.content.strip()
                variations = variations_text.split('\n')
            
            variations = [v.strip().strip('-').strip() for v in variations if v.strip()]
            variations = [v for v in variations if v]  # Remove empty
            
            # Always include original query
            if query not in variations:
                variations.insert(0, query)
            
            return variations[:4]  # Max 4 variations
        
        except Exception as e:
            print(f"[WARN] Query expansion failed: {e}. Using original query.")
            return [query]

