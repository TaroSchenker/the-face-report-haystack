"""Haystack 2.x/3.x components for The Face Report (https://thefacereport.com/developers)."""

from .components import (
    VALID_CATEGORIES,
    VALID_SHAPES,
    FaceShapeGuideLoader,
    FaceShapeStatsFetcher,
    FaceShapeStyleLookup,
    normalize_category,
    normalize_face_shape,
)

__all__ = [
    "FaceShapeGuideLoader",
    "FaceShapeStyleLookup",
    "FaceShapeStatsFetcher",
    "VALID_SHAPES",
    "VALID_CATEGORIES",
    "normalize_face_shape",
    "normalize_category",
]
__version__ = "0.1.0"
