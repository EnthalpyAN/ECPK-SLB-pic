"""
Embedding service supporting both online API and local models.
"""

from __future__ import annotations

import os
from typing import List, Optional

import numpy as np

from rag_config import (
    USE_LOCAL_EMBEDDING,
    QWEN_API_BASE,
    QWEN_API_KEY,
    QWEN_EMBED_MODEL,
    LOCAL_EMBED_MODEL,
    HF_ENDPOINT,
    HF_HOME,
    MODELSCOPE_CACHE,
)

# Set HuggingFace endpoint at module level (before any imports that use it)
if HF_ENDPOINT:
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT


class EmbeddingService:
    """Service for generating embeddings using either API or local models."""
    
    def __init__(
        self,
        use_local: bool = USE_LOCAL_EMBEDDING,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        api_model: Optional[str] = None,
        local_model: Optional[str] = None
    ):
        self.use_local = use_local
        
        if use_local:
            # Use local model (SentenceTransformer or Qwen3 embedding via transformers)
            self.local_model_name = local_model or LOCAL_EMBED_MODEL
            print(f"[INFO] Loading local embedding model: {self.local_model_name}")

            # Flag: are we using a Qwen3 Embedding model (transformers) instead of SentenceTransformer?
            self._use_qwen_embedding = "Qwen3-Embedding" in self.local_model_name or "Qwen3_Embedding" in self.local_model_name

            try:
                # HF_ENDPOINT is already set at module level
                if HF_ENDPOINT:
                    print(f"[INFO] Using HuggingFace mirror: {HF_ENDPOINT}")

                cache_folder = HF_HOME if HF_HOME else None

                if self._use_qwen_embedding:
                    # Load Qwen3 Embedding model via transformers
                    try:
                        import torch
                        from transformers import AutoModel, AutoTokenizer
                        from pathlib import Path
                    except ImportError:
                        raise ImportError(
                            "transformers/torch not installed. Install with: pip install transformers torch accelerate"
                        )

                    print("[INFO] Detected Qwen3 Embedding local model, using transformers backend")
                    
                    # Check if it's a local path (absolute path starting with /)
                    model_path = Path(self.local_model_name)
                    is_local_path = model_path.is_absolute() and model_path.exists()
                    
                    if is_local_path:
                        # Use local_files_only=True for local paths to avoid network requests
                        print(f"[INFO] Loading from local path: {model_path}")
                        self._tokenizer = AutoTokenizer.from_pretrained(
                            str(model_path),
                            local_files_only=True,
                            trust_remote_code=True,
                        )
                        self._hf_model = AutoModel.from_pretrained(
                            str(model_path),
                            local_files_only=True,
                            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                            device_map="auto",
                            trust_remote_code=True,
                        )
                    else:
                        # Fallback to HuggingFace Hub (with cache_dir)
                        self._tokenizer = AutoTokenizer.from_pretrained(
                            self.local_model_name,
                            cache_dir=cache_folder,
                            trust_remote_code=True,
                        )
                        self._hf_model = AutoModel.from_pretrained(
                            self.local_model_name,
                            cache_dir=cache_folder,
                            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                            device_map="auto",
                            trust_remote_code=True,
                        )
                    self._hf_model.eval()
                    print("[INFO] Qwen3 Embedding model loaded successfully")
                else:
                    # Fallback: generic sentence-transformers model
                    try:
                        from sentence_transformers import SentenceTransformer
                    except ImportError:
                        raise ImportError(
                            "sentence-transformers not installed. Install with: pip install sentence-transformers"
                        )

                    try:
                        self.model = SentenceTransformer(
                            self.local_model_name,
                            cache_folder=cache_folder,
                        )
                        print("[INFO] Local embedding model loaded successfully")
                    except Exception as e:
                        error_msg = str(e)
                        if (
                            "Network is unreachable" in error_msg
                            or "Failed to establish" in error_msg
                            or "Max retries exceeded" in error_msg
                        ):
                            print("[ERROR] 无法连接到HuggingFace下载模型")
                            print("[INFO] 解决方案:")
                            print("  1. 配置镜像源（推荐）: 在.env文件中设置 HF_ENDPOINT=https://hf-mirror.com")
                            print("  2. 手动下载模型到本地，然后使用本地路径")
                            print("  3. 使用在线API: 设置 USE_LOCAL_EMBEDDING=false")
                            raise RuntimeError(
                                f"无法下载模型 {self.local_model_name}。"
                                f"请配置镜像源（HF_ENDPOINT=https://hf-mirror.com）或使用在线API。"
                            )
                        else:
                            raise
            except Exception as e:
                raise RuntimeError(f"Failed to load local embedding model: {e}")
        else:
            # Use API
            from openai import OpenAI
            self.api_base = api_base or QWEN_API_BASE
            self.api_key = api_key or QWEN_API_KEY
            self.api_model = api_model or QWEN_EMBED_MODEL
            
            if not self.api_key:
                raise ValueError(
                    "QWEN_API_KEY is not set. Please set it in environment variables or .env file, "
                    "or set USE_LOCAL_MODELS=true to use local models."
                )
            
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.api_base
            )
    
    def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Returns:
            numpy array of embedding vector
        """
        return self.embed_texts([text])[0]
    
    def embed_texts(self, texts: List[str], batch_size: int = 32) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            batch_size: Number of texts to process in each batch
        
        Returns:
            List of numpy arrays (embedding vectors)
        """
        if self.use_local:
            # Use local model
            if getattr(self, "_use_qwen_embedding", False):
                # Qwen3 Embedding via transformers
                import torch

                all_embeddings: List[np.ndarray] = []
                # Reduce input length to ease GPU memory (token count roughly proportional)
                max_input_chars = 1500

                for i in range(0, len(texts), batch_size):
                    batch = texts[i:i + batch_size]
                    # Truncate very long inputs to avoid OOM
                    batch = [
                        (t or "")[:max_input_chars]
                        for t in batch
                    ]
                    # Skip empty strings
                    batch = [t for t in batch if t.strip()]
                    if not batch:
                        continue

                    enc = self._tokenizer(
                        batch,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1024,
                    ).to(self._hf_model.device)

                    # Use autocast to reduce memory and speed up on GPU
                    autocast_enabled = torch.cuda.is_available()
                    # torch.cuda.amp.autocast is deprecated; use torch.amp.autocast
                    amp_ctx = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast
                    with amp_ctx("cuda", enabled=autocast_enabled, dtype=torch.float16):
                        with torch.no_grad():
                            outputs = self._hf_model(**enc)
                    # Use mean pooling over sequence as embedding
                    last_hidden = outputs.last_hidden_state  # [B, L, H]
                    emb = last_hidden.mean(dim=1).cpu().numpy().astype("float32")
                    for e in emb:
                        all_embeddings.append(e)

                return all_embeddings
            else:
                # SentenceTransformer backend
                embeddings = self.model.encode(
                    texts,
                    batch_size=batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                return [np.array(emb, dtype=np.float32) for emb in embeddings]
        else:
            # Use API
            all_embeddings = []

            # Some providers (e.g., Qwen3 Embedding) have:
            # - strict max batch size (e.g. 10 items)
            # - strict max input length per text (e.g. 8192 tokens)
            # To be safe, we:
            #   1) cap request batch size at 10
            #   2) truncate very long texts before sending
            max_api_batch = 10
            api_batch_size = min(batch_size, max_api_batch)

            # Rough safeguard for max input length; API reports [1, 8192]
            # We don't have tokenization here, so we use characters with a margin.
            max_input_chars = 8000

            # Preprocess texts: ensure non-empty and within length limit
            safe_texts: List[str] = []
            for t in texts:
                if not t:
                    # Skip empty strings to avoid API errors
                    continue
                if len(t) > max_input_chars:
                    # Truncate overly long inputs
                    safe_texts.append(t[:max_input_chars])
                else:
                    safe_texts.append(t)

            for i in range(0, len(safe_texts), api_batch_size):
                batch = safe_texts[i:i + api_batch_size]
                
                try:
                    response = self.client.embeddings.create(
                        model=self.api_model,
                        input=batch
                    )
                    
                    # Extract embeddings from response
                    batch_embeddings = [
                        np.array(item.embedding, dtype=np.float32)
                        for item in response.data
                    ]
                    
                    all_embeddings.extend(batch_embeddings)
                
                except Exception as e:
                    raise RuntimeError(
                        f"Failed to generate embeddings for batch {i//api_batch_size + 1}: {e}"
                    )
            
            return all_embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        # Test with a short text to get dimension
        test_embedding = self.embed_text("test")
        return len(test_embedding)

    def get_tokenizer(self):
        """
        Best-effort access to a tokenizer for token-based chunking.
        - For Qwen3-Embedding transformers backend: returns self._tokenizer
        - For SentenceTransformer backend: returns model.tokenizer if present
        - Otherwise: None
        """
        tok = getattr(self, "_tokenizer", None)
        if tok is not None:
            return tok
        model = getattr(self, "model", None)
        return getattr(model, "tokenizer", None)


# Alias for backward compatibility
QwenEmbeddingService = EmbeddingService

