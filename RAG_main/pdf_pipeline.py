from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Optional

import sys

# Ensure project root (containing rag_config.py) is on sys.path even when this
# file is executed as a script via ``python RAG_main/pdf_pipeline.py ...``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import fitz  # PyMuPDF
from markitdown import MarkItDown

from rag_config import (
    DATA_IMAGES_DIR,
    DATA_MARKDOWN_DIR,
    ENABLE_OCR,
    PADDLE_OCR_LANG,
    PADDLE_OCR_USE_GPU,
)


def extract_tables_from_pdf(pdf_path: Path) -> List[dict]:
    """
    Extract tables from PDF using Camelot (preferred) or Tabula (fallback).
    Returns a list of dicts with page, index, and markdown representation.
    """
    tables: List[dict] = []

    # Try Camelot first (prefer stream for text-aligned tables)
    try:
        import camelot

        print("  [INFO] Extracting tables with Camelot (stream)...")
        cam_tables = camelot.read_pdf(str(pdf_path), pages="all", flavor="stream")
        if len(cam_tables) == 0:
            print("  [INFO] No tables found with stream, retrying with lattice...")
            cam_tables = camelot.read_pdf(str(pdf_path), pages="all", flavor="lattice")

        for t in cam_tables:
            df = t.df  # Camelot provides a pandas DataFrame
            tables.append(
                {
                    "page": t.page,
                    "index": t.order,
                    "markdown": df.to_markdown(index=False),
                }
            )

        if tables:
            return tables
    except ImportError:
        print("  [INFO] Camelot not installed, skipping Camelot table extraction.")
    except Exception as e:
        print(f"  [WARN] Camelot table extraction failed: {e}")

    # Fallback to Tabula
    try:
        import tabula
        import pandas as pd  # Tabula returns list of DataFrames

        print("  [INFO] Extracting tables with Tabula...")
        tab_tables = tabula.read_pdf(
            str(pdf_path), pages="all", multiple_tables=True
        )
        for idx, df in enumerate(tab_tables):
            if isinstance(df, pd.DataFrame) and not df.empty:
                tables.append(
                    {
                        "page": None,
                        "index": idx + 1,
                        "markdown": df.to_markdown(index=False),
                    }
                )
    except ImportError:
        print("  [INFO] Tabula not installed, skipping Tabula table extraction.")
    except Exception as e:
        print(f"  [WARN] Tabula table extraction failed: {e}")

    return tables


def append_tables_to_markdown(
    markdown_text: str, tables: List[dict], pdf_stem: str
) -> str:
    """
    Append extracted tables (as markdown) to the markdown text.
    """
    if not tables:
        return markdown_text

    section = "\n\n---\n\n## 表格提取结果 (Table Extraction Results)\n\n"
    for i, tbl in enumerate(tables, 1):
        page = tbl.get("page")
        idx = tbl.get("index")
        title_parts = [f"表格 {i}"]
        if page:
            title_parts.append(f"页码: {page}")
        if idx is not None:
            title_parts.append(f"序号: {idx}")
        title = " / ".join(title_parts)
        section += f"### {title}\n\n"
        section += f"{tbl.get('markdown', '')}\n\n"

    return markdown_text + section


def extract_images_with_pymupdf(pdf_path: Path, output_dir: Path) -> List[Path]:
    """
    Extract images from PDF pages and save them to output_dir using PyMuPDF.

    Returns a list of saved image paths.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    saved_paths: List[Path] = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        image_list = page.get_images(full=True)
        for img_index, img in enumerate(image_list):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]
            out_path = output_dir / f"{pdf_path.stem}_p{page_index}_i{img_index}.{image_ext}"
            out_path.write_bytes(image_bytes)
            saved_paths.append(out_path)

    return saved_paths


def ocr_image_with_paddle(image_path: Path) -> str:
    """
    Perform OCR on an image using PaddleOCR and return the recognized text.
    
    Returns empty string if OCR fails or is disabled.
    """
    if not ENABLE_OCR:
        return ""
    
    # Check if image format is supported by PaddleOCR
    # PaddleOCR supports: jpg, png, jpeg, bmp, pdf
    supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.pdf'}
    if image_path.suffix.lower() not in supported_formats:
        # Try to skip unsupported formats silently
        return ""
    
    try:
        from paddleocr import PaddleOCR
        
        # Initialize PaddleOCR (lazy initialization - will reuse if called multiple times)
        if not hasattr(ocr_image_with_paddle, '_ocr_instance'):
            # Note: use_angle_cls is deprecated, use use_textline_orientation instead
            # GPU usage is automatically detected if available
            ocr_kwargs = {
                'use_textline_orientation': True,  # Replaces deprecated use_angle_cls
                'lang': PADDLE_OCR_LANG
            }
            ocr_image_with_paddle._ocr_instance = PaddleOCR(**ocr_kwargs)
        
        ocr = ocr_image_with_paddle._ocr_instance
        # Use predict() instead of deprecated ocr() method
        try:
            result = ocr.predict(str(image_path))
        except AttributeError:
            # Fallback to ocr() for older versions
            result = ocr.ocr(str(image_path))
        
        if not result or not result[0]:
            return ""
        
        # Extract text from OCR results
        # result structure: [[[bbox, (text, confidence)], ...], ...]
        texts = []
        for line in result[0]:
            if line and len(line) >= 2:
                text_info = line[1]
                if isinstance(text_info, (list, tuple)) and len(text_info) >= 1:
                    text = text_info[0]
                    if text:
                        texts.append(text)
        
        return "\n".join(texts)
    
    except ImportError:
        print(f"  [WARN] PaddleOCR not installed. Install with: pip install paddlepaddle paddleocr")
        return ""
    except Exception as e:
        print(f"  [WARN] OCR failed for {image_path.name}: {e}")
        return ""


def process_images_with_ocr(image_paths: List[Path]) -> Dict[Path, str]:
    """
    Process all images with OCR and return a mapping from image path to OCR text.
    
    Returns a dictionary mapping image paths to their OCR text results.
    """
    ocr_results: Dict[Path, str] = {}
    
    if not ENABLE_OCR:
        return ocr_results
    
    # Filter out unsupported image formats
    supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.pdf'}
    supported_images = [img for img in image_paths if img.suffix.lower() in supported_formats]
    skipped_count = len(image_paths) - len(supported_images)
    
    if skipped_count > 0:
        print(f"  [INFO] Skipping {skipped_count} unsupported image format(s) (e.g., .jpx)")
    
    if not supported_images:
        print(f"  [WARN] No supported images found for OCR (supported: jpg, png, jpeg, bmp, pdf)")
        return ocr_results
    
    print(f"  [INFO] Processing {len(supported_images)} images with PaddleOCR...")
    for i, img_path in enumerate(supported_images, 1):
        print(f"  [INFO] OCR processing image {i}/{len(supported_images)}: {img_path.name}")
        ocr_text = ocr_image_with_paddle(img_path)
        if ocr_text:
            ocr_results[img_path] = ocr_text
            print(f"    [OK] Extracted {len(ocr_text)} characters from {img_path.name}")
        else:
            print(f"    [INFO] No text found in {img_path.name}")
    
    return ocr_results


def convert_pdf_to_markdown(pdf_path: Path) -> str:
    """
    Convert PDF to markdown using Markitdown.
    """
    md = MarkItDown()
    result = md.convert(str(pdf_path))
    return result.text_content


def append_ocr_to_markdown(
    markdown_text: str, 
    image_paths: List[Path], 
    ocr_results: Dict[Path, str],
    pdf_stem: str
) -> str:
    """
    Append OCR results to markdown text as a separate section.
    This ensures all image text content is searchable in the RAG system.
    """
    if not ocr_results:
        return markdown_text
    
    # Create OCR section
    ocr_section = "\n\n---\n\n## 图片 OCR 识别结果 (Image OCR Results)\n\n"
    
    for img_path in image_paths:
        if img_path in ocr_results:
            ocr_text = ocr_results[img_path]
            # Get relative path for display
            rel_path = img_path.relative_to(DATA_IMAGES_DIR)
            ocr_section += f"### 图片: {rel_path}\n\n"
            ocr_section += f"```\n{ocr_text}\n```\n\n"
    
    return markdown_text + ocr_section


def process_pdf(pdf_path: Path, force_reprocess: bool = False) -> Tuple[Path, List[Path]]:
    """
    High-level helper:
        1. Convert PDF to markdown using Markitdown
        2. Extract images and save to data_images
        3. Process images with PaddleOCR
        4. Append OCR results to markdown for RAG indexing
        5. Save final markdown to data_markdown
    
    Args:
        pdf_path: Path to the PDF file to process
        force_reprocess: If True, reprocess even if output already exists. 
                        If False, skip if markdown file already exists.
    
    Returns:
        Tuple of (markdown_path, image_paths)
    """
    pdf_path = pdf_path.resolve()
    
    # Check if already processed
    md_out_path = DATA_MARKDOWN_DIR / f"{pdf_path.stem}.md"
    if not force_reprocess and md_out_path.exists():
        print(f"  [SKIP] Markdown file already exists: {md_out_path}")
        print(f"  [INFO] Use --force to reprocess, or delete the file to regenerate")
        # Return existing paths
        img_output_dir = DATA_IMAGES_DIR / pdf_path.stem
        image_paths = list(img_output_dir.glob("*")) if img_output_dir.exists() else []
        return md_out_path, image_paths
    
    # Step 1: Convert PDF to markdown using Markitdown
    print(f"  [INFO] Converting PDF to markdown using Markitdown...")
    markdown_text = convert_pdf_to_markdown(pdf_path)
    print(f"  [OK] Markdown conversion completed")

    # Step 2: Extract images
    img_output_dir = DATA_IMAGES_DIR / pdf_path.stem
    image_paths = extract_images_with_pymupdf(pdf_path, img_output_dir)
    print(f"  [OK] Extracted {len(image_paths)} images")

    # Step 3: Process images with OCR if enabled
    ocr_results: Dict[Path, str] = {}
    if image_paths and ENABLE_OCR:
        ocr_results = process_images_with_ocr(image_paths)
        if ocr_results:
            print(f"  [OK] OCR processed {len(ocr_results)} images successfully")
    
    # Step 4: Extract tables (Camelot/Tabula) and append
    tables = extract_tables_from_pdf(pdf_path)
    if tables:
        markdown_text = append_tables_to_markdown(markdown_text, tables, pdf_path.stem)
        print(f"  [OK] Extracted {len(tables)} tables and appended to markdown")
    else:
        print("  [INFO] No tables extracted (or extraction libraries not available)")

    # Step 5: Append OCR results to markdown
    if ocr_results:
        markdown_text = append_ocr_to_markdown(
            markdown_text, 
            image_paths, 
            ocr_results,
            pdf_path.stem
        )
        print(f"  [OK] OCR results appended to markdown")
    
    # Step 6: Save final markdown
    md_out_path.write_text(markdown_text, encoding="utf-8")
    print(f"  [OK] Final markdown saved to: {md_out_path}")

    return md_out_path, image_paths


def _process_input_path(path: Path, force_reprocess: bool = False) -> None:
    """
    Helper for CLI:
        - If `path` is a PDF file, process it.
        - If `path` is a directory, process all *.pdf inside (non-recursive).
    
    Args:
        path: PDF file or directory containing PDFs
        force_reprocess: If True, reprocess even if output already exists
    """
    if path.is_dir():
        pdf_files = sorted(p for p in path.glob("*.pdf") if p.is_file())
        if not pdf_files:
            print(f"[WARN] No PDF files found in directory: {path}")
            return
        print(f"[INFO] Found {len(pdf_files)} PDF files in directory: {path}")
        for pdf_file in pdf_files:
            print(f"[INFO] Processing PDF: {pdf_file}")
            md_path, imgs = process_pdf(pdf_file, force_reprocess=force_reprocess)
            print(f"  - Markdown saved to: {md_path}")
            print(f"  - Extracted {len(imgs)} images into {DATA_IMAGES_DIR / pdf_file.stem}")
    else:
        if not path.exists():
            print(f"[WARN] Path does not exist, skipping: {path}")
            return
        if path.suffix.lower() != ".pdf":
            print(f"[WARN] Not a PDF file, skipping: {path}")
            return
        print(f"[INFO] Processing PDF: {path}")
        md_path, imgs = process_pdf(path, force_reprocess=force_reprocess)
        print(f"  - Markdown saved to: {md_path}")
        print(f"  - Extracted {len(imgs)} images into {DATA_IMAGES_DIR / path.stem}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Process PDF files with Markitdown.\n"
            "You can pass one or more PDF paths, or directories containing PDFs.\n"
            "By default, already processed PDFs will be skipped."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="One or more PDF file paths or directories containing PDF files",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force reprocessing even if output files already exist",
    )
    args = parser.parse_args()

    for inp in args.inputs:
        _process_input_path(Path(inp), force_reprocess=args.force)


