import os
import io
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
from PIL import Image

logger = logging.getLogger("rag.pdf_parser")


class ExtractedPage:
    def __init__(self, page_number: int, text: str, images: List[Dict[str, Any]]):
        self.page_number = page_number
        self.text = text
        # List of dicts: {"image_bytes": bytes, "format": str, "width": int, "height": int, "index": int}
        self.images = images


class PDFParser:
    """
    Extracts text layout and figure/chart images from PDF documents using PyMuPDF (fitz).
    """
    def __init__(self, min_image_width: int = 120, min_image_height: int = 120):
        self.min_image_width = min_image_width
        self.min_image_height = min_image_height

    def parse_pdf(self, file_path: Path) -> List[ExtractedPage]:
        """
        Parses a PDF file into a list of ExtractedPage objects.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            logger.error("PyMuPDF (fitz) is not installed. Run 'pip install pymupdf'.")
            raise

        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found at: {file_path}")

        doc = fitz.open(file_path)
        extracted_pages: List[ExtractedPage] = []

        logger.info(f"Parsing PDF '{file_path.name}' with {len(doc)} pages...")

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_text = page.get_text("text").strip()
            images_list = []

            # Extract images from this page
            image_info_list = page.get_images(full=True)
            for img_idx, img_info in enumerate(image_info_list):
                xref = img_info[0]
                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    image_ext = base_image["ext"]
                    width = base_image["width"]
                    height = base_image["height"]

                    # Filter out tiny icons, logos, bullets
                    if width >= self.min_image_width and height >= self.min_image_height:
                        images_list.append({
                            "index": img_idx,
                            "xref": xref,
                            "format": image_ext,
                            "width": width,
                            "height": height,
                            "image_bytes": image_bytes,
                        })
                except Exception as img_err:
                    logger.warning(f"Failed to extract image xref {xref} on page {page_idx+1}: {img_err}")

            extracted_pages.append(
                ExtractedPage(
                    page_number=page_idx + 1,
                    text=page_text,
                    images=images_list,
                )
            )

        doc.close()
        logger.info(f"Finished parsing '{file_path.name}': {len(extracted_pages)} pages, "
                    f"{sum(len(p.images) for p in extracted_pages)} figures/charts detected.")
        return extracted_pages


pdf_parser = PDFParser()
