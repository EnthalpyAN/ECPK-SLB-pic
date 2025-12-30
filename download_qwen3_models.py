#!/usr/bin/env python3
"""
Download Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B models for local deployment.

Usage:
    python download_qwen3_models.py [--model-dir MODEL_DIR] [--use-mirror]
"""

import argparse
import os
import sys
from pathlib import Path

try:
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import HfHubHTTPError
except ImportError:
    print("[ERROR] huggingface_hub not installed. Installing...")
    os.system("pip install huggingface_hub -q")
    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import HfHubHTTPError

# Try to import modelscope as alternative
try:
    from modelscope import snapshot_download as ms_snapshot_download
    MODELSCOPE_AVAILABLE = True
except ImportError:
    MODELSCOPE_AVAILABLE = False
    print("[INFO] ModelScope not installed. Will use HuggingFace only.")


def download_model(
    repo_id: str,
    local_dir: Path,
    use_mirror: bool = False,
    model_name: str = "",
    use_modelscope: bool = False
):
    """
    Download a model from HuggingFace Hub or ModelScope.
    
    Args:
        repo_id: Repository ID (e.g., "Qwen/Qwen3-Embedding-0.6B" or "qwen/Qwen3-Embedding-0.6B")
        local_dir: Local directory to save the model
        use_mirror: Whether to use HuggingFace mirror (hf-mirror.com)
        model_name: Display name for the model
        use_modelscope: Whether to use ModelScope instead of HuggingFace
    """
    print(f"\n{'='*60}")
    print(f"Downloading {model_name or repo_id}")
    print(f"{'='*60}")
    print(f"Repository: {repo_id}")
    print(f"Local directory: {local_dir}")
    
    # Create directory if it doesn't exist
    local_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if model already exists
    if local_dir.exists() and any(local_dir.iterdir()):
        print(f"[INFO] Directory {local_dir} already exists and contains files.")
        response = input("Do you want to re-download? (y/N): ").strip().lower()
        if response != 'y':
            print(f"[SKIP] Skipping {model_name or repo_id}")
            return True
    
    # Try ModelScope first if requested and available
    if use_modelscope and MODELSCOPE_AVAILABLE:
        try:
            print(f"[INFO] Using ModelScope to download...")
            # ModelScope snapshot_download parameters
            # Note: ModelScope doesn't support resume_download parameter
            try:
                # Try with local_dir parameter (newer API)
                ms_snapshot_download(
                    model_id=repo_id,
                    local_dir=str(local_dir),
                )
            except TypeError:
                # Fallback to cache_dir (older API)
                ms_snapshot_download(
                    model_id=repo_id,
                    cache_dir=str(local_dir),
                )
            print(f"[OK] Successfully downloaded {model_name or repo_id} from ModelScope to {local_dir}")
            return True
        except Exception as e:
            print(f"[WARN] ModelScope download failed: {e}")
            print(f"[INFO] Error details: {str(e)}")
            if "not found" in str(e).lower() or "404" in str(e).lower() or "不存在" in str(e):
                print(f"[INFO] Model may not exist on ModelScope. Trying HuggingFace...")
            else:
                print(f"[INFO] Falling back to HuggingFace...")
    
    # Use HuggingFace
    if use_mirror:
        # Set mirror endpoint
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print(f"Using HuggingFace mirror: https://hf-mirror.com")
    else:
        print(f"Using HuggingFace Hub")
    
    # Try different repository name variations
    repo_variations = [
        repo_id,  # Original
        repo_id.lower(),  # Lowercase
        repo_id.replace("Qwen/", "qwen/"),  # Lowercase org
        repo_id.replace("qwen/", "Qwen/"),  # Uppercase org
    ]
    
    for repo_variant in repo_variations:
        try:
            print(f"[INFO] Trying repository: {repo_variant}")
            print(f"[INFO] Starting download... This may take a while (several GB)...")
            snapshot_download(
                repo_id=repo_variant,
                local_dir=str(local_dir),
                local_dir_use_symlinks=False,
                resume_download=True,
            )
            print(f"[OK] Successfully downloaded {model_name or repo_id} to {local_dir}")
            return True
        except HfHubHTTPError as e:
            if repo_variant != repo_variations[-1]:
                print(f"[WARN] Failed with {repo_variant}, trying next variation...")
                continue
            print(f"[ERROR] Failed to download {repo_id} (tried variations): {e}")
            print(f"[INFO] Possible solutions:")
            print(f"  1. Check if the repository name is correct: {repo_id}")
            print(f"  2. Try using mirror: python download_qwen3_models.py --use-mirror")
            print(f"  3. Try using ModelScope: python download_qwen3_models.py --use-modelscope")
            print(f"  4. Check your internet connection")
            return False
        except Exception as e:
            if repo_variant != repo_variations[-1]:
                print(f"[WARN] Error with {repo_variant}: {e}, trying next variation...")
                continue
            print(f"[ERROR] Unexpected error: {e}")
            return False
    
    return False


def main():
    global MODELSCOPE_AVAILABLE, ms_snapshot_download
    
    parser = argparse.ArgumentParser(
        description="Download Qwen3-Embedding-0.6B and Qwen3-Reranker-0.6B models"
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default="/root/models",
        help="Base directory to save models (default: /root/models)"
    )
    parser.add_argument(
        "--use-mirror",
        action="store_true",
        help="Use HuggingFace mirror (hf-mirror.com) for faster download in China"
    )
    parser.add_argument(
        "--use-modelscope",
        action="store_true",
        help="Use ModelScope instead of HuggingFace (recommended for China)"
    )
    parser.add_argument(
        "--embedding-only",
        action="store_true",
        help="Only download embedding model"
    )
    parser.add_argument(
        "--reranker-only",
        action="store_true",
        help="Only download reranker model"
    )
    
    args = parser.parse_args()
    
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Model configurations
    models = []
    
    if not args.reranker_only:
        models.append({
            "repo_id": "qwen/Qwen3-Embedding-0.6B",  # ModelScope format
            "local_dir": model_dir / "Qwen3-Embedding-0.6B",
            "name": "Qwen3-Embedding-0.6B"
        })
    
    if not args.embedding_only:
        models.append({
            "repo_id": "qwen/Qwen3-Reranker-0.6B",  # ModelScope format
            "local_dir": model_dir / "Qwen3-Reranker-0.6B",
            "name": "Qwen3-Reranker-0.6B"
        })
    
    if not models:
        print("[ERROR] No models to download. Use --embedding-only or --reranker-only")
        sys.exit(1)
    
    print("\n" + "="*60)
    print("Qwen3 Models Download Script")
    print("="*60)
    print(f"Models to download: {len(models)}")
    for model in models:
        print(f"  - {model['name']}")
    print(f"Base directory: {model_dir}")
    print(f"Using mirror: {args.use_mirror}")
    print(f"Using ModelScope: {args.use_modelscope}")
    if args.use_modelscope and not MODELSCOPE_AVAILABLE:
        print("\n[INFO] ModelScope requested but not installed. Installing...")
        os.system("pip install modelscope -q")
        try:
            from modelscope import snapshot_download as ms_snapshot_download
            MODELSCOPE_AVAILABLE = True
            print("[OK] ModelScope installed successfully")
        except Exception as e:
            print(f"[ERROR] Failed to install ModelScope: {e}")
            print("[WARN] Will use HuggingFace only.")
    elif not args.use_modelscope:
        print("\n[INFO] Tip: Use --use-modelscope for faster download in China")
    print("="*60)
    
    # Check GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            print(f"\n[INFO] GPU detected: {torch.cuda.get_device_name(0)}")
            print(f"[INFO] GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("\n[WARN] No GPU detected. Models will run on CPU (much slower).")
    except ImportError:
        print("\n[WARN] PyTorch not installed. Please install it for GPU support.")
    
    # Download models
    success_count = 0
    for model in models:
        success = download_model(
            repo_id=model["repo_id"],
            local_dir=model["local_dir"],
            use_mirror=args.use_mirror,
            model_name=model["name"],
            use_modelscope=args.use_modelscope
        )
        if success:
            success_count += 1
    
    # Summary
    print("\n" + "="*60)
    print("Download Summary")
    print("="*60)
    print(f"Successfully downloaded: {success_count}/{len(models)} models")
    
    if success_count == len(models):
        print("\n[OK] All models downloaded successfully!")
        print("\nNext steps:")
        print("1. Update your .env file:")
        print(f"   LOCAL_EMBED_MODEL={model_dir}/Qwen3-Embedding-0.6B")
        print(f"   LOCAL_LLM_MODEL={model_dir}/Qwen3-Reranker-0.6B")
        print("   USE_LOCAL_EMBEDDING=true")
        print("   USE_LOCAL_RERANK=true")
        print("\n2. Restart your application:")
        print("   python web_app.py")
    else:
        print("\n[WARN] Some models failed to download. Please check the errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()

