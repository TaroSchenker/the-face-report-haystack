"""Native Haystack 2.x/3.x components for The Face Report face-shape styling guides,
2.05M-analysis dataset statistics, and keyless public REST API
(https://thefacereport.com/developers).
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from importlib import resources
from typing import Any, Dict, List, Optional, Tuple

from haystack import Document, component

API_BASE = "https://thefacereport.com/api/v1"
USER_AGENT = "the-face-report-haystack/0.1.0 (+https://thefacereport.com/developers)"

VALID_SHAPES: Tuple[str, ...] = ("oval", "round", "square", "heart", "diamond", "oblong")
VALID_CATEGORIES: Tuple[str, ...] = ("all", "eyewear", "hairstyles", "beards")

_SHAPE_SET = frozenset(VALID_SHAPES)
_CATEGORY_ALIASES: Dict[str, str] = {
    "all": "all",
    "eyewear": "eyewear",
    "glasses": "eyewear",
    "frames": "eyewear",
    "hairstyles": "hairstyles",
    "hair": "hairstyles",
    "haircuts": "hairstyles",
    "beards": "beards",
    "beard": "beards",
}


def _load_bundled_data() -> Dict[str, Any]:
    raw = (
        resources.files("the_face_report_haystack.data")
        .joinpath("face_shape_guides.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(raw)


_BUNDLED: Dict[str, Any] = _load_bundled_data()
_BUNDLED_STYLES: Dict[str, Dict[str, Any]] = _BUNDLED["styles"]
_BUNDLED_STATS: Dict[str, Any] = _BUNDLED["statistics"]


def normalize_face_shape(shape: str) -> Optional[str]:
    """Validate and normalize a face shape against the strict 6-shape allowlist."""
    if not isinstance(shape, str):
        return None
    cleaned = shape.strip().lower()
    if cleaned in _SHAPE_SET:
        return cleaned
    return None


def normalize_category(category: Optional[str]) -> Optional[str]:
    """Validate and normalize a style category against the strict allowlist."""
    if category is None:
        return "all"
    if not isinstance(category, str):
        return None
    cleaned = category.strip().lower()
    if not cleaned:
        return "all"
    return _CATEGORY_ALIASES.get(cleaned)


def _http_get_json(url: str, timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": USER_AGENT},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _filter_style_payload(data: Dict[str, Any], category: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "shape": data["shape"],
        "label": data["label"],
        "description": data["description"],
        "share": dict(data["share"]),
    }
    if category in ("all", "eyewear") and "eyewear" in data:
        out["eyewear"] = data["eyewear"]
    if category in ("all", "hairstyles") and "hairstyles" in data:
        out["hairstyles"] = data["hairstyles"]
    if category in ("all", "beards") and "beards" in data:
        out["beards"] = data["beards"]

    guide = (
        out.get("eyewear", {}).get("guide")
        or out.get("hairstyles", {}).get("guide")
        or out.get("beards", {}).get("guide")
        or data.get("guide")
        or "https://thefacereport.com/tools/face-shape"
    )
    out["guide"] = guide
    return out


def _style_to_document(data: Dict[str, Any], category: str = "all") -> Document:
    shape = data["shape"]
    label = data.get("label", shape.title())
    description = data.get("description", "")
    share = data.get("share") or {}
    pct = share.get("percent")
    analyses = share.get("analyses")

    lines: List[str] = [f"{label} Face Shape Style Guide", f"Proportions: {description}"]
    if pct is not None and analyses is not None:
        lines.append(
            f"Observed share on The Face Report (Aug-Oct 2026): {pct}% ({analyses:,} of 2,048,842 analyses)."
        )

    eyewear = data.get("eyewear")
    if isinstance(eyewear, dict):
        lines.append("")
        lines.append("Eyewear Recommendations:")
        lines.append(f"Best frames: {', '.join(eyewear.get('best', []))}")
        lines.append(f"Frames to avoid: {', '.join(eyewear.get('avoid', []))}")
        if eyewear.get("why"):
            lines.append(f"Why: {eyewear['why']}")

    hairstyles = data.get("hairstyles")
    if isinstance(hairstyles, dict):
        lines.append("")
        lines.append("Hairstyle Recommendations:")
        if hairstyles.get("principle"):
            lines.append(f"Principle: {hairstyles['principle']}")
        women = hairstyles.get("women") or []
        if women:
            lines.append("Women's cuts:")
            for cut in women:
                lines.append(f"- {cut['name']}: {cut['why']}")
        men = hairstyles.get("men") or []
        if men:
            lines.append("Men's cuts:")
            for cut in men:
                lines.append(f"- {cut['name']}: {cut['why']}")
        avoid_hair = hairstyles.get("avoid") or []
        if avoid_hair:
            lines.append("Hairstyles to avoid:")
            for item in avoid_hair:
                lines.append(f"- {item}")

    beards = data.get("beards")
    if isinstance(beards, dict):
        lines.append("")
        lines.append("Beard Style Recommendations:")
        if beards.get("goal"):
            lines.append(f"Goal: {beards['goal']}")
        for style in beards.get("best") or []:
            lines.append(f"- {style['name']}: {style['why']}")
        if beards.get("avoid"):
            lines.append(f"Beards to avoid: {beards['avoid']}")

    meta: Dict[str, Any] = {
        "doc_type": "face_shape_guide",
        "shape": shape,
        "label": label,
        "category": category,
        "source_url": data.get("guide") or f"https://thefacereport.com/guides/glasses-for-{shape}-face",
    }
    if pct is not None:
        meta["share_percent"] = pct
    if analyses is not None:
        meta["analyses"] = analyses
    if isinstance(eyewear, dict) and eyewear.get("guide"):
        meta["eyewear_guide_url"] = eyewear["guide"]
    if isinstance(hairstyles, dict) and hairstyles.get("guide"):
        meta["hairstyles_guide_url"] = hairstyles["guide"]
    if isinstance(beards, dict) and beards.get("guide"):
        meta["beards_guide_url"] = beards["guide"]

    doc_id = f"tfr:guide:{shape}" if category == "all" else f"tfr:guide:{shape}:{category}"
    return Document(id=doc_id, content="\n".join(lines), meta=meta)


def _stats_to_documents(
    stats: Dict[str, Any],
    highlight_shape: Optional[str] = None,
) -> Tuple[Document, List[Document]]:
    total = int(stats.get("totalAnalyses", 0))
    date_range = stats.get("range", "1 August to 31 October 2026")
    source_url = stats.get("source", "https://thefacereport.com/guides/face-shape-statistics")
    note = stats.get("note", "")
    shapes = stats.get("shapes") or []

    overview_lines = [
        f"The Face Report Face Shape Distribution Statistics ({total:,} analyses, {date_range})",
    ]
    if shapes:
        ordered = sorted(shapes, key=lambda r: float(r.get("percent", 0)), reverse=True)
        top_row, rare_row = ordered[0], ordered[-1]
        overview_lines.append(
            f"Most common face shape: {top_row.get('label', top_row['shape'].title())} "
            f"({top_row['percent']}%). Rarest face shape: "
            f"{rare_row.get('label', rare_row['shape'].title())} ({rare_row['percent']}%)."
        )
    overview_lines.append("Dataset statistics and percentage breakdown by face shape:")
    per_shape_docs: List[Document] = []

    for row in shapes:
        s = row["shape"]
        label = row.get("label", s.title())
        pct = row["percent"]
        count = int(row["analyses"])
        marker = " [highlighted]" if highlight_shape == s else ""
        overview_lines.append(f"- {label}: {pct}% ({count:,} analyses){marker}")

        per_shape_docs.append(
            Document(
                id=f"tfr:stats:{s}",
                content=(
                    f"{label} Face Shape Frequency: {pct}% ({count:,} of {total:,} analyses on "
                    f"The Face Report, {date_range}). {note}"
                ),
                meta={
                    "doc_type": "face_shape_stat",
                    "shape": s,
                    "label": label,
                    "share_percent": pct,
                    "analyses": count,
                    "total_analyses": total,
                    "from": stats.get("from", "2026-08-01"),
                    "to": stats.get("to", "2026-10-31"),
                    "source_url": source_url,
                    "doi": stats.get("doi", "10.5281/zenodo.24868025"),
                },
            )
        )

    if note:
        overview_lines.append("")
        overview_lines.append(f"Methodological note: {note}")
    overview_lines.append(f"Source: {source_url} (CC-BY 4.0, DOI 10.5281/zenodo.24868025)")

    overview_doc = Document(
        id="tfr:stats:overview",
        content="\n".join(overview_lines),
        meta={
            "doc_type": "face_shape_statistics",
            "total_analyses": total,
            "from": stats.get("from", "2026-08-01"),
            "to": stats.get("to", "2026-10-31"),
            "range": date_range,
            "source_url": source_url,
            "doi": stats.get("doi", "10.5281/zenodo.24868025"),
            "license": "CC-BY-4.0",
        },
    )
    return overview_doc, per_shape_docs


@component
class FaceShapeGuideLoader:
    """Converts all 6 face-shape style guides (eyewear, hairstyles, beards) and the
    2.05M-analysis dataset statistics into typed Haystack Document objects for local
    BM25 or vector RAG pipelines. Runs 100% locally with no network calls or API keys.
    """

    def __init__(
        self,
        include_stats: bool = True,
        category: str = "all",
        shapes: Optional[List[str]] = None,
    ) -> None:
        norm_cat = normalize_category(category)
        if not norm_cat:
            raise ValueError(f"Invalid category {category!r}; expected one of {VALID_CATEGORIES}")
        self.include_stats = include_stats
        self.category = norm_cat
        self.shapes: Optional[List[str]] = None
        if shapes is not None:
            validated: List[str] = []
            for s in shapes:
                norm_s = normalize_face_shape(s)
                if not norm_s:
                    raise ValueError(f"Invalid face shape {s!r}; expected one of {VALID_SHAPES}")
                if norm_s not in validated:
                    validated.append(norm_s)
            self.shapes = validated

    @component.output_types(documents=List[Document])
    def run(
        self,
        include_stats: Optional[bool] = None,
        category: Optional[str] = None,
        shapes: Optional[List[str]] = None,
    ) -> Dict[str, List[Document]]:
        active_stats = self.include_stats if include_stats is None else include_stats
        active_cat = self.category if category is None else normalize_category(category)
        if not active_cat:
            raise ValueError(f"Invalid category {category!r}; expected one of {VALID_CATEGORIES}")

        if shapes is not None:
            active_shapes: List[str] = []
            for s in shapes:
                norm_s = normalize_face_shape(s)
                if not norm_s:
                    raise ValueError(f"Invalid face shape {s!r}; expected one of {VALID_SHAPES}")
                if norm_s not in active_shapes:
                    active_shapes.append(norm_s)
        elif self.shapes is not None:
            active_shapes = list(self.shapes)
        else:
            active_shapes = list(VALID_SHAPES)

        docs: List[Document] = []
        for slug in active_shapes:
            filtered = _filter_style_payload(_BUNDLED_STYLES[slug], active_cat)
            docs.append(_style_to_document(filtered, category=active_cat))

        if active_stats:
            overview_doc, _ = _stats_to_documents(_BUNDLED_STATS)
            docs.append(overview_doc)

        return {"documents": docs}


@component
class FaceShapeStyleLookup:
    """Looks up eyewear, hairstyle, and beard styling guidance for a face shape via
    the keyless public REST endpoint https://thefacereport.com/api/v1/face-shape-styles,
    with strict shape/category allowlist validation and offline fallback.
    """

    def __init__(
        self,
        offline: bool = False,
        fallback_to_offline: bool = True,
        timeout: float = 10.0,
    ) -> None:
        self.offline = offline
        self.fallback_to_offline = fallback_to_offline
        self.timeout = timeout

    @component.output_types(document=Document, styles=Dict[str, Any])
    def run(self, shape: str, category: str = "all") -> Dict[str, Any]:
        norm_shape = normalize_face_shape(shape)
        if not norm_shape:
            raise ValueError(f"Invalid face shape {shape!r}; expected one of {VALID_SHAPES}")

        norm_cat = normalize_category(category)
        if not norm_cat:
            raise ValueError(f"Invalid category {category!r}; expected one of {VALID_CATEGORIES}")

        if self.offline:
            payload = _filter_style_payload(_BUNDLED_STYLES[norm_shape], norm_cat)
        else:
            qs = urllib.parse.urlencode({"shape": norm_shape, "category": norm_cat})
            url = f"{API_BASE}/face-shape-styles?{qs}"
            try:
                payload = _http_get_json(url, timeout=self.timeout)
            except Exception:
                if not self.fallback_to_offline:
                    raise
                payload = _filter_style_payload(_BUNDLED_STYLES[norm_shape], norm_cat)

        doc = _style_to_document(payload, category=norm_cat)
        return {"document": doc, "styles": payload}


@component
class FaceShapeStatsFetcher:
    """Fetches published face-shape distribution statistics (2,048,842 analyses,
    1 August to 31 October 2026) from https://thefacereport.com/api/v1/face-shape-stats
    and returns structured Haystack Documents plus the raw JSON dict.
    """

    def __init__(
        self,
        offline: bool = False,
        fallback_to_offline: bool = True,
        timeout: float = 10.0,
    ) -> None:
        self.offline = offline
        self.fallback_to_offline = fallback_to_offline
        self.timeout = timeout

    @component.output_types(
        document=Document,
        documents=List[Document],
        stats=Dict[str, Any],
    )
    def run(self, highlight_shape: Optional[str] = None) -> Dict[str, Any]:
        norm_highlight: Optional[str] = None
        if highlight_shape is not None:
            norm_highlight = normalize_face_shape(highlight_shape)
            if not norm_highlight:
                raise ValueError(
                    f"Invalid face shape {highlight_shape!r}; expected one of {VALID_SHAPES}"
                )

        if self.offline:
            stats = dict(_BUNDLED_STATS)
        else:
            url = f"{API_BASE}/face-shape-stats"
            try:
                stats = _http_get_json(url, timeout=self.timeout)
            except Exception:
                if not self.fallback_to_offline:
                    raise
                stats = dict(_BUNDLED_STATS)

        overview_doc, per_shape_docs = _stats_to_documents(stats, highlight_shape=norm_highlight)
        return {
            "document": overview_doc,
            "documents": [overview_doc, *per_shape_docs],
            "stats": stats,
        }
