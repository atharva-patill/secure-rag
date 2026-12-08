"""Compatibility facade for the masking transformations.

The implementation lives in :mod:`secure_rag.masking`.
"""

from .masking import mask_document, mask_text

__all__ = ["mask_text", "mask_document"]
