"""
Web application for RAG system with PDF upload and Q&A.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from pathlib import Path
import sys

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from RAG_main.pdf_pipeline import process_pdf
from rag_config import DATA_MARKDOWN_DIR, DATA_PDF_DIR, INDEX_DIR
from RAG_main.rag_engine import RAGEngine
from RAG_main.llm_service import LLMService
from RAG_main.vector_store import FAISSVectorStore
from RAG_main.runtime_settings import ChunkingSettings, get_chunking_settings, load_runtime_settings, save_chunking_settings

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = str(DATA_PDF_DIR)

# Ensure upload directory exists
DATA_PDF_DIR.mkdir(parents=True, exist_ok=True)

# Global RAG components
vector_store: Optional[FAISSVectorStore] = None
rag_engine: Optional[RAGEngine] = None
llm_service: Optional[LLMService] = None

# Conversation history storage (in production, use a proper database)
conversations: Dict[str, List[dict]] = {}

# Background rebuild state
_rebuild_lock = threading.Lock()
_rebuild_state = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "error": None,
    "index_vectors": None,
    "settings": None,
    "progress": {
        "phase": None,
        "file_name": None,
        "file_idx": 0,
        "total_files": 0,
        "file_chunks_total": 0,
        "file_chunks_done": 0,
        "chunks_processed_total": 0,
        "pct_files": 0,
        "pct_file_chunks": 0,
    },
}


def initialize_rag_system():
    """Initialize RAG system components."""
    global vector_store, rag_engine, llm_service
    
    try:
        # Initialize vector store
        vector_store = FAISSVectorStore()
        
        # Try to load existing index
        try:
            vector_store.load_index("default")
            print("[INFO] Loaded existing FAISS index")
        except FileNotFoundError:
            # Build index if it doesn't exist
            if list(DATA_MARKDOWN_DIR.glob("*.md")):
                print("[INFO] Building FAISS index from existing markdown files...")
                vector_store.build_index(DATA_MARKDOWN_DIR, "default")
            else:
                print("[WARN] No markdown files found. Index will be built when first PDF is uploaded.")
        
        # Initialize RAG engine
        rag_engine = RAGEngine(vector_store)
        
        # Initialize LLM service (uses online API by default)
        llm_service = LLMService()
        
        print("[INFO] RAG system initialized successfully")
    
    except Exception as e:
        print(f"[ERROR] Failed to initialize RAG system: {e}")
        print("[WARN] System will continue but may not function properly")


@app.route('/')
def index():
    """Main page."""
    return render_template('index.html')


@app.route('/api/upload', methods=['POST'])
def upload_pdf():
    """Handle PDF file upload."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.lower().endswith('.pdf'):
        return jsonify({'error': 'Only PDF files are allowed'}), 400
    
    try:
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = DATA_PDF_DIR / filename
        file.save(str(filepath))
        
        # Process PDF
        print(f"[INFO] Processing uploaded PDF: {filename}")
        md_path, image_paths = process_pdf(filepath, force_reprocess=False)
        
        # Rebuild index with new document
        if vector_store:
            print("[INFO] Rebuilding FAISS index with new document...")
            vector_store.build_index(DATA_MARKDOWN_DIR, "default", force_rebuild=True)
            print("[INFO] Index rebuilt successfully")
        
        return jsonify({
            'success': True,
            'message': f'PDF processed successfully: {filename}',
            'markdown_file': str(md_path),
            'images_count': len(image_paths)
        })
    
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500


@app.route('/api/query', methods=['POST'])
def query():
    """Handle query and return answer."""
    data = request.get_json()
    query_text = data.get('query', '').strip()
    conversation_id = data.get('conversation_id', 'default')
    
    if not query_text:
        return jsonify({'error': 'Query is required'}), 400
    
    if not rag_engine or not llm_service:
        return jsonify({'error': 'RAG system not initialized'}), 500
    
    try:
        # Get conversation history
        history = conversations.get(conversation_id, [])
        
        # Retrieve relevant documents
        print(f"[INFO] Retrieving documents for query: {query_text[:50]}...")
        results, rewritten_queries = rag_engine.retrieve(
            query_text,
            top_k=5,
            conversation_history=history
        )
        
        # Build context
        context = "\n\n".join([
            f"[Document {i+1}]\n{chunk}" 
            for i, (chunk, _, _) in enumerate(results)
        ])
        
        if not context:
            return jsonify({
                'answer': 'No relevant documents found. Please upload PDFs first.',
                'sources': [],
                'rewritten_queries': rewritten_queries
            })
        
        # Generate answer
        print(f"[INFO] Generating answer...")
        answer = llm_service.generate_answer(
            query=query_text,
            context=context,
            conversation_history=history
        )
        
        # Update conversation history
        history.append({'user': query_text, 'assistant': answer})
        conversations[conversation_id] = history[-10:]  # Keep last 10 turns
        
        # Prepare sources
        sources = [
            {
                'source': Path(meta.get('source', 'unknown')).stem,
                'chunk_id': meta.get('chunk_id', 0),
                'score': float(score)
            }
            for _, meta, score in results
        ]
        
        return jsonify({
            'answer': answer,
            'sources': sources,
            'context_length': len(context),
            'rewritten_queries': rewritten_queries
        })
    
    except Exception as e:
        return jsonify({'error': f'Query failed: {str(e)}'}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    """Handle streaming chat (for real-time responses)."""
    data = request.get_json()
    query_text = data.get('query', '').strip()
    conversation_id = data.get('conversation_id', 'default')
    
    if not query_text:
        return jsonify({'error': 'Query is required'}), 400
    
    if not rag_engine or not llm_service:
        return jsonify({'error': 'RAG system not initialized'}), 500
    
    try:
        # Get conversation history
        history = conversations.get(conversation_id, [])
        
        # Retrieve relevant documents
        results, rewritten_queries = rag_engine.retrieve(
            query_text,
            top_k=5,
            conversation_history=history
        )
        
        # Build context
        context = "\n\n".join([
            f"[Document {i+1}]\n{chunk}" 
            for i, (chunk, _, _) in enumerate(results)
        ])
        
        if not context:
            return jsonify({
                'answer': 'No relevant documents found. Please upload PDFs first.',
                'sources': [],
                'rewritten_queries': rewritten_queries
            })
        
        # Stream answer (for now, return full answer)
        # In production, use Server-Sent Events (SSE) for streaming
        answer = ""
        for chunk in llm_service.stream_answer(
            query=query_text,
            context=context,
            conversation_history=history
        ):
            answer += chunk
        
        # Update conversation history
        history.append({'user': query_text, 'assistant': answer})
        conversations[conversation_id] = history[-10:]
        
        # Prepare sources
        sources = [
            {
                'source': Path(meta.get('source', 'unknown')).stem,
                'chunk_id': meta.get('chunk_id', 0),
                'score': float(score)
            }
            for _, meta, score in results
        ]
        
        return jsonify({
            'answer': answer,
            'sources': sources,
            'rewritten_queries': rewritten_queries
        })
    
    except Exception as e:
        return jsonify({'error': f'Chat failed: {str(e)}'}), 500


@app.route('/api/status', methods=['GET'])
def status():
    """Get system status."""
    index_exists = (Path(INDEX_DIR) / "default.index").exists()
    markdown_count = len(list(DATA_MARKDOWN_DIR.glob("*.md")))
    
    return jsonify({
        'index_loaded': vector_store is not None and vector_store.index is not None,
        'index_exists': index_exists,
        'markdown_files': markdown_count,
        'rag_ready': rag_engine is not None and llm_service is not None
    })


@app.route('/api/config', methods=['GET'])
def get_config():
    """Get RAG system configuration information."""
    from rag_config import (
        USE_LOCAL_EMBEDDING, USE_LOCAL_RERANK, USE_LOCAL_LLM,
        LLM_API_PROVIDER, LLM_TEMPERATURE,
        LOCAL_EMBED_MODEL, LOCAL_LLM_MODEL,
        OPENAI_MODEL, DEEPSEEK_MODEL, QWEN_CHAT_MODEL,
        OPENAI_API_BASE, DEEPSEEK_API_BASE, QWEN_API_BASE,
        QWEN_EMBED_MODEL
    )
    
    # Runtime chunking settings
    chunking = get_chunking_settings()

    config = {
        'embedding': {
            'mode': 'local' if USE_LOCAL_EMBEDDING else 'online',
            'model': LOCAL_EMBED_MODEL if USE_LOCAL_EMBEDDING else QWEN_EMBED_MODEL,
            'loaded': False,
            'error': None
        },
        'rerank': {
            'mode': 'local' if USE_LOCAL_RERANK else 'online',
            'model': LOCAL_LLM_MODEL if USE_LOCAL_RERANK else 'N/A',
            'loaded': False,
            'error': None
        },
        'llm': {
            'mode': 'local' if USE_LOCAL_LLM else 'online',
            'provider': LLM_API_PROVIDER if not USE_LOCAL_LLM else 'local',
            'model': None,
            'temperature': LLM_TEMPERATURE,
            'loaded': False,
            'error': None
        },
        'chunking': {
            'chunk_size_tokens': chunking.chunk_size_tokens,
            'chunk_overlap_ratio': chunking.chunk_overlap_ratio,
            'chunk_overlap_tokens': chunking.chunk_overlap_tokens,
        },
    }
    
    # Check embedding service
    if vector_store:
        try:
            # Ensure embedding service is initialized
            if vector_store.embedding_service is None:
                vector_store.initialize_embedding_service()
            
            embed_service = vector_store.embedding_service
            config['embedding']['loaded'] = embed_service is not None
            if embed_service:
                if embed_service.use_local and hasattr(embed_service, 'local_model_name'):
                    config['embedding']['model'] = embed_service.local_model_name
                elif not embed_service.use_local and hasattr(embed_service, 'api_model'):
                    config['embedding']['model'] = embed_service.api_model
        except Exception as e:
            config['embedding']['error'] = str(e)
            config['embedding']['loaded'] = False
    
    # Check rerank service
    if rag_engine and hasattr(rag_engine, 'rerank_service'):
        try:
            rerank_service = rag_engine.rerank_service
            config['rerank']['loaded'] = rerank_service is not None
            if rerank_service:
                if hasattr(rerank_service, '_local_model_name'):
                    config['rerank']['model'] = rerank_service._local_model_name
        except Exception as e:
            config['rerank']['error'] = str(e)
    
    # Check LLM service
    if llm_service:
        try:
            config['llm']['loaded'] = True
            if llm_service.use_local:
                if hasattr(llm_service, 'local_model_name'):
                    config['llm']['model'] = llm_service.local_model_name
            else:
                config['llm']['model'] = llm_service.api_model
                if LLM_API_PROVIDER == 'openai':
                    config['llm']['api_base'] = OPENAI_API_BASE
                elif LLM_API_PROVIDER == 'deepseek':
                    config['llm']['api_base'] = DEEPSEEK_API_BASE
                elif LLM_API_PROVIDER == 'qwen':
                    config['llm']['api_base'] = QWEN_API_BASE
        except Exception as e:
            config['llm']['error'] = str(e)
            config['llm']['loaded'] = False
    
    return jsonify(config)


@app.route('/api/chunking', methods=['GET', 'POST'])
def chunking_settings():
    """
    Get/Set runtime chunking settings used for indexing.
    NOTE: settings take effect only after rebuilding the FAISS index.
    """
    if request.method == 'GET':
        data = load_runtime_settings()
        s = get_chunking_settings()
        return jsonify({
            "chunk_size_tokens": s.chunk_size_tokens,
            "chunk_overlap_ratio": s.chunk_overlap_ratio,
            "chunk_overlap_tokens": s.chunk_overlap_tokens,
            "updated_at": data.get("updated_at"),
        })

    payload = request.get_json(silent=True) or {}

    # Accept ratio directly, or percent (20-30) as convenience
    ratio = payload.get("chunk_overlap_ratio", None)
    if ratio is None and payload.get("chunk_overlap_percent") is not None:
        try:
            ratio = float(payload.get("chunk_overlap_percent")) / 100.0
        except Exception:
            ratio = None

    try:
        size = int(payload.get("chunk_size_tokens"))
    except Exception:
        return jsonify({"error": "chunk_size_tokens is required and must be an integer"}), 400

    if ratio is None:
        return jsonify({"error": "chunk_overlap_ratio (or chunk_overlap_percent) is required"}), 400

    s = save_chunking_settings(ChunkingSettings(chunk_size_tokens=size, chunk_overlap_ratio=float(ratio)))
    return jsonify({
        "success": True,
        "chunk_size_tokens": s.chunk_size_tokens,
        "chunk_overlap_ratio": s.chunk_overlap_ratio,
        "chunk_overlap_tokens": s.chunk_overlap_tokens,
        "note": "Settings saved. Rebuild index to take effect.",
    })


def _rebuild_index_worker(index_name: str = "default") -> None:
    global vector_store, rag_engine
    try:
        with _rebuild_lock:
            _rebuild_state["running"] = True
            _rebuild_state["error"] = None
            _rebuild_state["started_at"] = time.time()
            _rebuild_state["finished_at"] = None
            _rebuild_state["index_vectors"] = None
            s = get_chunking_settings()
            _rebuild_state["settings"] = {
                "chunk_size_tokens": s.chunk_size_tokens,
                "chunk_overlap_ratio": s.chunk_overlap_ratio,
            }
            _rebuild_state["progress"] = {
                "phase": "starting",
                "file_name": None,
                "file_idx": 0,
                "total_files": 0,
                "file_chunks_total": 0,
                "file_chunks_done": 0,
                "chunks_processed_total": 0,
                "pct_files": 0,
                "pct_file_chunks": 0,
            }

        if vector_store is None:
            vector_store = FAISSVectorStore()
        # Force rebuild using latest runtime settings (vector_store reads them internally)
        def _progress_cb(update: dict):
            with _rebuild_lock:
                prog = _rebuild_state.get("progress", {}) or {}
                prog.update(update or {})
                # Derived percentages
                try:
                    fi = int(prog.get("file_idx") or 0)
                    tf = int(prog.get("total_files") or 0)
                    prog["pct_files"] = int(round((fi / tf) * 100)) if tf > 0 else 0
                except Exception:
                    prog["pct_files"] = 0
                try:
                    done = int(prog.get("file_chunks_done") or 0)
                    total = int(prog.get("file_chunks_total") or 0)
                    prog["pct_file_chunks"] = int(round((done / total) * 100)) if total > 0 else 0
                except Exception:
                    prog["pct_file_chunks"] = 0
                _rebuild_state["progress"] = prog
                if "index_vectors" in update:
                    _rebuild_state["index_vectors"] = update.get("index_vectors")

        vector_store.build_index(DATA_MARKDOWN_DIR, index_name, force_rebuild=True, progress_callback=_progress_cb)
        # Ensure rag_engine points to the latest store instance
        if rag_engine is not None:
            rag_engine.vector_store = vector_store

        with _rebuild_lock:
            _rebuild_state["index_vectors"] = int(getattr(vector_store.index, "ntotal", 0)) if vector_store.index else 0
            _rebuild_state["finished_at"] = time.time()
            _rebuild_state["running"] = False
    except Exception as e:
        with _rebuild_lock:
            _rebuild_state["error"] = str(e)
            _rebuild_state["finished_at"] = time.time()
            _rebuild_state["running"] = False
            prog = _rebuild_state.get("progress", {}) or {}
            prog["phase"] = "error"
            _rebuild_state["progress"] = prog


@app.route('/api/index_info', methods=['GET'])
def index_info():
    """
    Return current index info including vectors and the chunking params used when the index was built
    (best-effort, from metadata JSON).
    """
    index_name = request.args.get("index_name", "default")
    metadata_path = (Path(INDEX_DIR) / f"{index_name}_metadata.json")
    index_path = (Path(INDEX_DIR) / f"{index_name}.index")

    info = {
        "index_name": index_name,
        "index_exists": index_path.exists() and metadata_path.exists(),
        "index_vectors": None,
        "index_chunking": None,
    }

    # vectors
    try:
        if vector_store and vector_store.index is not None:
            info["index_vectors"] = int(getattr(vector_store.index, "ntotal", 0))
    except Exception:
        pass

    # chunking from metadata
    if metadata_path.exists():
        try:
            data = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                first = data[0] if isinstance(data[0], dict) else {}
                cs = first.get("chunk_size_tokens")
                cr = first.get("chunk_overlap_ratio")
                if cs is not None and cr is not None:
                    info["index_chunking"] = {
                        "chunk_size_tokens": int(cs),
                        "chunk_overlap_ratio": float(cr),
                        "chunk_overlap_percent": int(round(float(cr) * 100)),
                    }
        except Exception:
            # ignore
            pass

    return jsonify(info)


@app.route('/api/rebuild_index', methods=['POST'])
def rebuild_index():
    """
    Trigger a background rebuild of the FAISS index.
    """
    payload = request.get_json(silent=True) or {}
    index_name = payload.get("index_name", "default")

    with _rebuild_lock:
        if _rebuild_state.get("running"):
            return jsonify({"success": False, "error": "Rebuild already running"}), 409

    t = threading.Thread(target=_rebuild_index_worker, kwargs={"index_name": index_name}, daemon=True)
    t.start()
    return jsonify({"success": True, "message": "Rebuild started", "index_name": index_name})


@app.route('/api/rebuild_status', methods=['GET'])
def rebuild_status():
    with _rebuild_lock:
        state = dict(_rebuild_state)
    return jsonify(state)


if __name__ == '__main__':
    # Initialize RAG system on startup
    initialize_rag_system()
    
    # Run Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)

