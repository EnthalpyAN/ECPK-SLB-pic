"""
Rerank service using Qwen3 for reordering search results.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

from rag_config import (
    USE_LOCAL_RERANK,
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


class QwenRerankService:
    """Service for reranking search results using either API or local models."""
    
    def __init__(
        self,
        use_local: bool = USE_LOCAL_RERANK,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        api_model: Optional[str] = None,
        local_model: Optional[str] = None
    ):
        self.use_local = use_local
        
        if use_local:
            # Local rerank: either using a dedicated Qwen3 reranker model or LLM-based rerank
            self._local_model_name = local_model or LOCAL_LLM_MODEL
            # Detect whether we should use Qwen3-Reranker-* via transformers
            self._use_qwen_reranker = "Qwen3-Reranker" in self._local_model_name or "Qwen3_Reranker" in self._local_model_name

            if self._use_qwen_reranker:
                try:
                    import torch
                    from transformers import AutoModelForCausalLM, AutoTokenizer
                    from pathlib import Path
                except ImportError:
                    raise ImportError(
                        "transformers/torch not installed. Install with: pip install transformers torch accelerate"
                    )

                print(f"[INFO] Loading local Qwen3 reranker model: {self._local_model_name}")
                
                # Check if it's a local path (absolute path starting with /)
                model_path = Path(self._local_model_name)
                is_local_path = model_path.is_absolute() and model_path.exists()
                
                if is_local_path:
                    # Use local_files_only=True for local paths to avoid network requests
                    print(f"[INFO] Loading from local path: {model_path}")
                    self._rerank_tokenizer = AutoTokenizer.from_pretrained(
                        str(model_path),
                        local_files_only=True,
                        trust_remote_code=True,
                    )
                    if self._rerank_tokenizer.pad_token is None:
                        self._rerank_tokenizer.pad_token = self._rerank_tokenizer.eos_token
                        self._rerank_tokenizer.pad_token_id = self._rerank_tokenizer.eos_token_id
                    # Qwen3 reranker uses CausalLM scoring; left padding recommended by upstream.
                    self._rerank_tokenizer.padding_side = "left"
                    self._rerank_model = AutoModelForCausalLM.from_pretrained(
                        str(model_path),
                        local_files_only=True,
                        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                else:
                    # Fallback to HuggingFace Hub
                    self._rerank_tokenizer = AutoTokenizer.from_pretrained(
                        self._local_model_name,
                        trust_remote_code=True,
                    )
                    if self._rerank_tokenizer.pad_token is None:
                        self._rerank_tokenizer.pad_token = self._rerank_tokenizer.eos_token
                        self._rerank_tokenizer.pad_token_id = self._rerank_tokenizer.eos_token_id
                    self._rerank_tokenizer.padding_side = "left"
                    self._rerank_model = AutoModelForCausalLM.from_pretrained(
                        self._local_model_name,
                        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                        device_map="auto",
                        trust_remote_code=True,
                    )
                self._rerank_model.eval()

                # Precompute scoring tokens and prompt templates (per upstream README).
                # The model is prompted to answer strictly "yes" or "no"; we score via P(yes).
                self._token_false_id = self._rerank_tokenizer.convert_tokens_to_ids("no")
                self._token_true_id = self._rerank_tokenizer.convert_tokens_to_ids("yes")
                self._max_length = 8192
                self._instruction = (
                    "Given a web search query, retrieve relevant passages that answer the query"
                )
                self._prefix = (
                    "<|im_start|>system\n"
                    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
                    "Note that the answer can only be \"yes\" or \"no\"."
                    "<|im_end|>\n"
                    "<|im_start|>user\n"
                )
                self._suffix = (
                    "<|im_end|>\n"
                    "<|im_start|>assistant\n"
                    "<think>\n\n</think>\n\n"
                )
                self._prefix_tokens = self._rerank_tokenizer.encode(self._prefix, add_special_tokens=False)
                self._suffix_tokens = self._rerank_tokenizer.encode(self._suffix, add_special_tokens=False)
                print("[INFO] Local Qwen3 reranker model loaded successfully")
            else:
                # Fallback: use local LLM via LLMService with prompt-based rerank
                self.llm_service = None
                self._local_model = self._local_model_name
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

    def _format_instruction(self, instruction: Optional[str], query: str, doc: str) -> str:
        inst = instruction or self._instruction
        return "<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}".format(
            instruction=inst, query=query, doc=doc
        )

    def _process_inputs(self, pairs: List[str]):
        """
        Build padded batch inputs for Qwen3 reranker (CausalLM yes/no scoring).
        Mirrors upstream reference implementation in model README.
        """
        import torch

        max_length = int(getattr(self, "_max_length", 8192))
        prefix_tokens = getattr(self, "_prefix_tokens", [])
        suffix_tokens = getattr(self, "_suffix_tokens", [])

        # Tokenize without padding first, truncating to leave space for prefix/suffix.
        inputs = self._rerank_tokenizer(
            pairs,
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=max_length - len(prefix_tokens) - len(suffix_tokens),
        )
        for i, ele in enumerate(inputs["input_ids"]):
            inputs["input_ids"][i] = prefix_tokens + ele + suffix_tokens

        # Pad to batch and move to model device.
        padded = self._rerank_tokenizer.pad(
            inputs,
            padding=True,
            return_tensors="pt",
            max_length=max_length,
        )
        device = getattr(self._rerank_model, "device", None) or torch.device("cpu")
        for k in padded:
            padded[k] = padded[k].to(device)
        return padded

    def _score_pairs_yes_probability(self, pairs: List[str]) -> List[float]:
        """
        Compute relevance scores for pairs by P(yes) under a constrained yes/no prompt.
        """
        import torch

        token_false_id = int(getattr(self, "_token_false_id", -1))
        token_true_id = int(getattr(self, "_token_true_id", -1))
        if token_false_id < 0 or token_true_id < 0:
            # Fallback: cannot score; return uniform
            return [0.5 for _ in pairs]

        batch_inputs = self._process_inputs(pairs)
        with torch.no_grad():
            logits = self._rerank_model(**batch_inputs).logits[:, -1, :]
            false_vec = logits[:, token_false_id]
            true_vec = logits[:, token_true_id]
            two = torch.stack([false_vec, true_vec], dim=1)
            logp = torch.nn.functional.log_softmax(two, dim=1)
            scores = logp[:, 1].exp().detach().cpu().tolist()
        if not isinstance(scores, list):
            scores = [float(scores)]
        # Guard numeric issues
        return [float(s) if s is not None and not math.isnan(float(s)) else 0.0 for s in scores]
    
    def rerank(
        self,
        query: str,
        documents: List[str],
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """
        Rerank documents based on relevance to query.
        
        Args:
            query: Query text
            documents: List of document texts to rerank
            top_k: Number of top results to return
        
        Returns:
            List of (document_text, relevance_score) tuples, sorted by relevance
        """
        if not documents:
            return []
        
        try:
            if self.use_local and getattr(self, "_use_qwen_reranker", False):
                # Use local Qwen3 reranker model (CausalLM yes/no scoring; per upstream README).

                max_input_chars = 8000
                q = (query or "")[:max_input_chars]

                # Build instruction-aware pairs (one per document).
                docs = []
                pairs = []
                for doc in documents:
                    d = (doc or "")[:max_input_chars]
                    if not d.strip():
                        continue
                    docs.append(d)
                    pairs.append(self._format_instruction(self._instruction, q, d))

                if not pairs:
                    return []

                scores = self._score_pairs_yes_probability(pairs)
                scored = list(zip(range(len(docs)), scores, docs))
                scored.sort(key=lambda x: x[1], reverse=True)

                reranked = [(doc, float(score)) for _, score, doc in scored[:top_k]]
                return reranked

            # Fallback: original LLM-based rerank (local or API)
            # Create prompt for reranking
            prompt = self._create_rerank_prompt(query, documents)

            if self.use_local:
                # Lazy load LLM service
                if getattr(self, "llm_service", None) is None:
                    from RAG_main.llm_service import LLMService
                    self.llm_service = LLMService(use_local=True, local_model=self._local_model)
                
                result_text = self.llm_service.generate_answer(
                    query=prompt,
                    context="",
                    system_prompt="You are a helpful assistant that ranks documents by relevance to a query. Return only a JSON array of indices, ordered by relevance (most relevant first)."
                )
            else:
                # Use API
                response = self.client.chat.completions.create(
                    model=self.api_model,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a helpful assistant that ranks documents by relevance to a query. Return only a JSON array of indices, ordered by relevance (most relevant first)."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.1
                )
                
                # Parse response
                result_text = response.choices[0].message.content.strip()
            
            # Try to extract JSON array of indices
            import json
            import re
            
            json_match = re.search(r'\[[\d,\s]+\]', result_text)
            if json_match:
                indices = json.loads(json_match.group())
            else:
                indices = list(range(len(documents)))
            
            reranked = []
            seen_indices = set()
            
            for idx in indices:
                if isinstance(idx, int) and 0 <= idx < len(documents) and idx not in seen_indices:
                    reranked.append((documents[idx], 1.0 - (len(reranked) / len(documents))))
                    seen_indices.add(idx)
            
            for i, doc in enumerate(documents):
                if i not in seen_indices:
                    reranked.append((doc, 0.5 - (len(reranked) / len(documents))))
            
            return reranked[:top_k]
        
        except Exception as e:
            print(f"[WARN] Reranking failed: {e}. Returning original order.")
            return [(doc, 1.0 - i / len(documents)) for i, doc in enumerate(documents[:top_k])]
    
    def _create_rerank_prompt(self, query: str, documents: List[str]) -> str:
        """Create prompt for reranking."""
        prompt = f"Query: {query}\n\n"
        prompt += "Documents to rank:\n\n"
        
        for i, doc in enumerate(documents):
            # Truncate long documents
            doc_preview = doc[:500] + "..." if len(doc) > 500 else doc
            prompt += f"[{i}] {doc_preview}\n\n"
        
        prompt += "Return a JSON array of document indices ordered by relevance to the query (most relevant first). Example: [2, 0, 1]"
        
        return prompt

