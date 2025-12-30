"""
FAISS vector store for RAG system.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import faiss
import numpy as np

from rag_config import INDEX_DIR
from RAG_main.runtime_settings import get_chunking_settings

try:
    from RAG_main.embedding_service import EmbeddingService
    from RAG_main.text_chunker import chunk_all_markdown_files, TextChunker
except ImportError:
    # Handle circular imports
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from RAG_main.embedding_service import EmbeddingService
    from RAG_main.text_chunker import chunk_all_markdown_files, TextChunker


class FAISSVectorStore:
    """FAISS-based vector store for document retrieval."""
    
    def __init__(self, index_dir: Path = INDEX_DIR):
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        self.index: Optional[faiss.Index] = None
        self.metadata: List[dict] = []
        self.embedding_service: Optional[EmbeddingService] = None
        self.dimension: Optional[int] = None
    
    def initialize_embedding_service(self):
        """Initialize the embedding service."""
        if self.embedding_service is None:
            self.embedding_service = EmbeddingService()
            self.dimension = self.embedding_service.get_embedding_dimension()
    
    def build_index(
        self,
        markdown_dir: Path,
        index_name: str = "default",
        force_rebuild: bool = False,
        progress_callback: Optional[Callable[[Dict], None]] = None,
    ):
        """
        Build FAISS index from markdown files.
        
        Args:
            markdown_dir: Directory containing markdown files
            index_name: Name of the index to save
            force_rebuild: If True, rebuild even if index exists
        """
        index_path = self.index_dir / f"{index_name}.index"
        metadata_path = self.index_dir / f"{index_name}_metadata.json"
        
        # Check if index already exists
        if not force_rebuild and index_path.exists() and metadata_path.exists():
            print(f"[INFO] Loading existing index: {index_name}")
            self.load_index(index_name)
            return
        
        print(f"[INFO] Building new index: {index_name}")
        
        # Initialize embedding service
        self.initialize_embedding_service()

        # Reset index/metadata when rebuilding
        self.index = None
        self.metadata = []

        # Load runtime chunking settings
        chunking_settings = get_chunking_settings()
        
        # Get model name for logging
        model_name = (
            self.embedding_service.local_model_name 
            if self.embedding_service.use_local 
            else self.embedding_service.api_model
        )
        
        # Initialize FAISS index (we'll get dimension from first batch)
        # Tune batch size: increase a bit for speed; lower if OOM
        embedding_batch_size = 16
        
        # Process files one by one to avoid memory issues
        md_files = sorted(markdown_dir.glob("*.md"))
        if not md_files:
            raise ValueError("No markdown files found. Please ensure markdown files exist.")
        
        print(f"[INFO] Processing {len(md_files)} markdown files...")
        print(f"[INFO] Generating embeddings using {model_name} (batch size: {embedding_batch_size})...")
        
        total_chunks_processed = 0
        total_files = len(md_files)
        
        # Process each file individually
        for file_idx, md_file in enumerate(md_files, 1):
            try:
                # Chunk this file
                tok = None
                if self.embedding_service is not None:
                    try:
                        tok = self.embedding_service.get_tokenizer()
                    except Exception:
                        tok = None
                chunker = TextChunker(
                    chunk_size_tokens=chunking_settings.chunk_size_tokens,
                    chunk_overlap_ratio=chunking_settings.chunk_overlap_ratio,
                    tokenizer=tok,
                )
                file_chunks = chunker.chunk_file(md_file)
                
                if not file_chunks:
                    print(f"[WARN] No chunks created from {md_file.name}, skipping...")
                    continue
                
                print(f"[INFO] File {file_idx}/{len(md_files)}: {md_file.name} -> {len(file_chunks)} chunks")
                if progress_callback:
                    try:
                        progress_callback(
                            {
                                "phase": "file_started",
                                "file_name": md_file.name,
                                "file_idx": file_idx,
                                "total_files": total_files,
                                "file_chunks_total": len(file_chunks),
                                "file_chunks_done": 0,
                                "chunks_processed_total": total_chunks_processed,
                            }
                        )
                    except Exception:
                        pass
                
                # Process chunks in batches
                for batch_start in range(0, len(file_chunks), embedding_batch_size):
                    batch_end = min(batch_start + embedding_batch_size, len(file_chunks))
                    batch_chunks = file_chunks[batch_start:batch_end]
                    
                    # Extract texts for this batch
                    batch_texts = [chunk for chunk, _ in batch_chunks]
                    
                    # Store metadata with chunk text
                    for chunk, meta in batch_chunks:
                        meta['chunk_text'] = chunk
                        meta['chunk_size_tokens'] = chunking_settings.chunk_size_tokens
                        meta['chunk_overlap_ratio'] = chunking_settings.chunk_overlap_ratio
                        self.metadata.append(meta)
                    
                    # Generate embeddings for this batch
                    # Slightly larger inner batch for speed; lower if OOM
                    batch_embeddings = self.embedding_service.embed_texts(batch_texts, batch_size=4)
                    batch_embeddings_array = np.array(batch_embeddings).astype('float32')
                    
                    # Initialize index with first batch
                    if self.index is None:
                        self.dimension = batch_embeddings_array.shape[1]
                        self.index = faiss.IndexFlatL2(self.dimension)
                    
                    # Add batch to index
                    self.index.add(batch_embeddings_array)
                    total_chunks_processed += len(batch_chunks)
                    if progress_callback:
                        try:
                            progress_callback(
                                {
                                    "phase": "batch_done",
                                    "file_name": md_file.name,
                                    "file_idx": file_idx,
                                    "total_files": total_files,
                                    "file_chunks_total": len(file_chunks),
                                    "file_chunks_done": min(batch_end, len(file_chunks)),
                                    "chunks_processed_total": total_chunks_processed,
                                    "index_vectors": int(getattr(self.index, "ntotal", 0)) if self.index else 0,
                                }
                            )
                        except Exception:
                            pass

                    # Try to release GPU cache after each batch
                    try:
                        import torch
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                
                # Clear file chunks from memory after processing
                del file_chunks
                if progress_callback:
                    try:
                        progress_callback(
                            {
                                "phase": "file_done",
                                "file_name": md_file.name,
                                "file_idx": file_idx,
                                "total_files": total_files,
                                "file_chunks_total": 0,
                                "file_chunks_done": 0,
                                "chunks_processed_total": total_chunks_processed,
                                "index_vectors": int(getattr(self.index, "ntotal", 0)) if self.index else 0,
                            }
                        )
                    except Exception:
                        pass
                
            except Exception as e:
                print(f"[ERROR] Failed to process {md_file.name}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        if self.index is None or self.index.ntotal == 0:
            raise ValueError("No chunks were successfully processed. Please check your markdown files.")
        
        print(f"[INFO] Index built with {self.index.ntotal} vectors from {total_chunks_processed} chunks")
        
        # Save index and metadata
        self.save_index(index_name)
    
    def save_index(self, index_name: str):
        """Save FAISS index and metadata to disk."""
        if self.index is None:
            raise ValueError("No index to save. Build index first.")
        
        index_path = self.index_dir / f"{index_name}.index"
        metadata_path = self.index_dir / f"{index_name}_metadata.json"
        
        # Save FAISS index
        faiss.write_index(self.index, str(index_path))
        
        # Save metadata
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
        
        print(f"[INFO] Index saved to {index_path}")
        print(f"[INFO] Metadata saved to {metadata_path}")
    
    def load_index(self, index_name: str):
        """Load FAISS index and metadata from disk."""
        index_path = self.index_dir / f"{index_name}.index"
        metadata_path = self.index_dir / f"{index_name}_metadata.json"
        
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Index files not found. Expected {index_path} and {metadata_path}"
            )
        
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        
        # Load metadata
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        self.dimension = self.index.d
        self.initialize_embedding_service()
        
        print(f"[INFO] Index loaded: {self.index.ntotal} vectors, {len(self.metadata)} metadata entries")
    
    def search(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Tuple[str, dict, float]]:
        """
        Search for similar chunks.
        
        Args:
            query: Query text
            top_k: Number of results to return
        
        Returns:
            List of (chunk_text, metadata, distance) tuples, sorted by relevance
        """
        if self.index is None:
            raise ValueError("No index loaded. Build or load index first.")
        
        if self.embedding_service is None:
            self.initialize_embedding_service()
        
        # Generate query embedding
        query_embedding = self.embedding_service.embed_text(query)
        query_vector = np.array([query_embedding]).astype('float32')
        
        # Search
        distances, indices = self.index.search(query_vector, top_k)
        
        # Retrieve results
        results = []
        for i, (idx, dist) in enumerate(zip(indices[0], distances[0])):
            if idx < len(self.metadata):
                # We need to store the actual chunk text somewhere
                # For now, we'll need to reload it from the source file
                metadata = self.metadata[idx]
                chunk_text = self._load_chunk_text(metadata)
                results.append((chunk_text, metadata, float(dist)))
        
        return results
    
    def _load_chunk_text(self, metadata: dict) -> str:
        """Load chunk text from metadata."""
        # Chunk text is stored in metadata
        return metadata.get('chunk_text', '')

