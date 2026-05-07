from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import requests

AUTOEVAL_ROOT = Path(__file__).resolve().parents[1]
GPT_FILE = AUTOEVAL_ROOT / "models" / "api" / "gpt.py"
NON_NORMAL = {"OOD", "ANTIFACT"}
GENERIC_STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "on",
    "in",
    "with",
    "to",
    "for",
    "and",
    "or",
    "at",
    "by",
    "from",
    "into",
    "as",
    "its",
    "their",
    "his",
    "her",
    "area",
}
TOKEN_REPLACEMENTS = {
    "replaced": "replace",
    "replacing": "replace",
    "embedded": "embed",
    "embedding": "embed",
    "transformed": "transform",
    "transforming": "transform",
    "turned": "turn",
    "floating": "float",
    "floats": "float",
    "flowing": "flow",
    "leaking": "leak",
    "unsupported": "supportless",
    "shaped": "shape",
    "lying": "lie",
    "rotated": "rotate",
    "rotates": "rotate",
    "rotating": "rotate",
    "facing": "face",
    "faces": "face",
}
MATERIAL_HINTS = {
    "wood",
    "wooden",
    "metal",
    "glass",
    "stone",
    "ice",
    "meat",
    "milk",
    "plastic",
    "fabric",
    "paper",
    "coconut",
    "gold",
    "golden",
    "silver",
    "bronze",
    "water",
}
COUNT_HINTS = {"pair", "both", "exactly", "single", "only", "one", "two", "three", "four", "five"}
SECONDARY_HINTS = {
    "empty",
    "only",
    "without",
    "unsupported",
    "supportless",
    "opposite",
    "backwards",
    "backward",
    "upside",
    "inverted",
    "vertical",
    "horizontal",
    "left",
    "right",
    "profile",
    "face",
    "degrees",
    "degree",
}
KEYWORD_MAP = {
    "replacement_swap": ("replace", "swap", "substitution"),
    "material_swap": ("material", "wood", "metal", "glass", "stone", "ice", "paper"),
    "embedded_feature": ("embed",),
    "fusion_hybrid": ("fusion", "hybrid", "fused"),
    "transform_morph": ("transform", "morph", "turn", "grow"),
    "content_swap_inside": ("inside", "filled", "content", "pulp"),
    "attachment_connection": ("attach", "connect"),
    "comparative_scale": ("bigger", "smaller", "larger"),
    "absence_or_exclusivity": ("missing", "absent", "empty", "only", "without"),
    "structural_impossibility": ("unsupported", "upside", "inverted", "rotate", "vertical", "horizontal"),
    "textual_counterfactual": ("text", "character", "word", "typo", "letter"),
}
OPENING_STYLE_HINTS = (
    (
        "subject_first",
        "Start with the main subject or host object directly, avoiding generic article-led openings when possible.",
    ),
    (
        "impossibility_first",
        "Open with the counter-real change itself before giving any ordinary scene context.",
    ),
    (
        "setting_phrase",
        "Use one short setting phrase first, then move immediately to the counter-real detail.",
    ),
    (
        "verb_led",
        "Begin with a verb-led clause or participial phrase describing the impossible state.",
    ),
    (
        "contrastive",
        "Open with a contrast between the normal expectation and the counter-real fact.",
    ),
)
FORMULAIC_OPENING_PREFIXES = (
    "a ",
    "an ",
    "the scene",
    "close-up",
    "close up",
    "a close-up",
    "a clear close-up",
    "in a plain",
    "a plain",
)
NON_VISUAL_PROMPT_PATTERNS = (
    (re.compile(r"\bwhat should be\b", re.IGNORECASE), "the prompt used an abstract setup phrase like 'what should be'"),
    (
        re.compile(r"(?:^|[.!?]\s+)(show|make|keep|depict|place|use)\b", re.IGNORECASE),
        "the prompt read like instructions instead of a direct image description",
    ),
    (
        re.compile(r"\bso the\b.*\b(clear|clearly|unmistakable)\b", re.IGNORECASE),
        "the prompt explained clarity or intent instead of only describing visible image content",
    ),
)
HUMAN_TERMS = {
    "person",
    "people",
    "human",
    "man",
    "woman",
    "boy",
    "girl",
    "child",
    "adult",
    "teenager",
    "cowboy",
    "rider",
    "driver",
    "worker",
    "artist",
    "player",
    "student",
    "chef",
    "doctor",
    "face",
    "head",
    "hair",
    "eye",
    "mouth",
    "arm",
    "hand",
    "leg",
    "foot",
    "feet",
    "torso",
    "body",
    "portrait",
}


def ensure_autoeval_imports() -> None:
    autoeval_str = str(AUTOEVAL_ROOT)
    if autoeval_str not in sys.path:
        sys.path.insert(0, autoeval_str)
    install_openai_error_compat()
    install_openai_responses_compat()


def install_openai_error_compat() -> None:
    try:
        import openai
    except Exception:
        return
    error_module = getattr(openai, "error", None)
    if error_module is None:
        return
    compat_pairs = {
        "RateLimitError": "RateLimitError",
        "APITimeoutError": "Timeout",
        "APIConnectionError": "APIConnectionError",
    }
    for public_name, legacy_name in compat_pairs.items():
        if hasattr(openai, public_name):
            continue
        legacy_value = getattr(error_module, legacy_name, None)
        if legacy_value is not None:
            setattr(openai, public_name, legacy_value)


class _CompatResponse(dict):
    def model_dump(self) -> dict[str, Any]:
        return dict(self)


class _ForcedResponsesCompat:
    def __init__(self, client: Any) -> None:
        self.client = client

    def create(self, *, input: list[dict[str, Any]], **kwargs: Any) -> _CompatResponse:
        normalized_input: list[dict[str, Any]] = []
        for message in input:
            role = str(message.get("role", "user"))
            content = message.get("content", [])
            normalized_content: list[dict[str, Any]] = []
            if isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    item_type = str(item.get("type", ""))
                    if item_type == "text":
                        normalized_content.append({"type": "input_text", "text": str(item.get("text", ""))})
                    elif item_type == "image_url":
                        image_payload = item.get("image_url", {})
                        image_url = image_payload.get("url") if isinstance(image_payload, dict) else image_payload
                        normalized_content.append({"type": "input_image", "image_url": str(image_url or "")})
                    else:
                        normalized_content.append(dict(item))
            normalized_input.append({"role": role, "content": normalized_content})

        payload = {
            "model": kwargs.pop("model"),
            "input": normalized_input,
            "max_output_tokens": kwargs.pop("max_output_tokens", None),
        }
        if payload["max_output_tokens"] is None:
            payload.pop("max_output_tokens")
        if "temperature" in kwargs:
            payload["temperature"] = kwargs.pop("temperature")
        response_format = kwargs.pop("response_format", None)
        if response_format is not None:
            payload["text"] = {"format": response_format}
        text_cfg = kwargs.pop("text", None)
        if text_cfg is not None:
            payload["text"] = text_cfg
        payload.update(kwargs)

        base_url = os.environ.get("BASE_URL", "").rstrip("/")
        if not base_url:
            raise RuntimeError("BASE_URL is not set.")
        if not base_url.startswith(("http://", "https://")):
            base_url = f"https://{base_url}"
        headers = {
            "Authorization": f"Bearer {self.client.api_key}",
            "Content-Type": "application/json",
        }
        responses_path = os.environ.get("API_RESPONSES_PATH", "/responses").strip() or "/responses"
        if not responses_path.startswith("/"):
            responses_path = f"/{responses_path}"
        response = requests.post(
            f"{base_url}{responses_path}",
            headers=headers,
            json=payload,
            timeout=300,
        )
        if not response.ok:
            body = response.text[:1000]
            raise requests.HTTPError(
                f"{response.status_code} Client Error for url: {response.url}; body={body}",
                response=response,
            )
        return _CompatResponse(response.json())


def install_openai_responses_compat() -> None:
    try:
        import openai
    except Exception:
        return
    if not hasattr(openai, "AzureOpenAI"):
        return

    def _responses(self: Any) -> _ForcedResponsesCompat:
        return _ForcedResponsesCompat(self)

    openai.AzureOpenAI.responses = property(_responses)  # type: ignore[attr-defined]


def ensure_runtime_requirements(scene_graph_dir: Path) -> None:
    if not scene_graph_dir.is_dir():
        raise RuntimeError(f"Missing required resource: {scene_graph_dir}")
    if not GPT_FILE.is_file():
        raise RuntimeError(f"Missing required resource: {GPT_FILE}")
    if not os.environ.get("BASE_URL"):
        raise RuntimeError("Missing required environment variable: BASE_URL")
    if not os.environ.get("API_KEY"):
        raise RuntimeError("Missing required environment variable: API_KEY")
    ensure_autoeval_imports()


def normalize_polarity(value: Any) -> str:
    text = str(value or "NORMAL").strip().upper()
    return text or "NORMAL"


def normalize_token(token: str) -> str:
    token = TOKEN_REPLACEMENTS.get(token, token)
    if token.endswith("ies") and len(token) > 4:
        token = token[:-3] + "y"
    elif token.endswith("es") and len(token) > 4:
        token = token[:-2]
    elif token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        token = token[:-1]
    return token


def text_tokens(text: str) -> tuple[str, ...]:
    tokens = []
    for raw in re.findall(r"[a-z0-9]+", str(text or "").lower()):
        token = normalize_token(raw)
        if token and token not in GENERIC_STOPWORDS:
            tokens.append(token)
    return tuple(tokens)


def label_match(expected: str, candidate: str, *, candidate_description: str = "") -> bool:
    expected_tokens = set(text_tokens(expected))
    if not expected_tokens:
        return False
    candidate_tokens = set(text_tokens(candidate)) | set(text_tokens(candidate_description))
    if expected_tokens.issubset(candidate_tokens):
        return True
    if len(expected_tokens) >= 2:
        overlap = len(expected_tokens & candidate_tokens)
        return overlap >= len(expected_tokens) - 1
    return False


def clean_sentence(text: str) -> str:
    value = re.sub(r"\s+", " ", str(text or "").strip())
    return value.rstrip(". ")


def short_json_dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def relaxed_json_load(text: str) -> Any:
    raw = str(text or "").strip()
    if not raw:
        return None
    cleaned = raw
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    for candidate in (cleaned, raw):
        try:
            return json.loads(candidate)
        except Exception:
            pass
    decoder = json.JSONDecoder()
    for index, char in enumerate(cleaned):
        if char not in "{[":
            continue
        try:
            parsed, _ = decoder.raw_decode(cleaned[index:])
            return parsed
        except Exception:
            continue
    return None


@dataclass(frozen=True)
class AnchorPredicate:
    predicate_type: str
    source_label: str | None = None
    relation: str | None = None
    relation_options: tuple[str, ...] = ()
    target_label: str | None = None
    polarity: str = "NORMAL"
    node_type: str | None = None
    description_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class Anchor:
    anchor_id: str
    source_graph_id: str
    anchor_kind: str
    polarity: str
    hard: bool
    primary: bool
    source_node_ids: tuple[str, ...]
    source_edge_ids: tuple[str, ...]
    host_label: str
    host_context_label: str
    target_label: str | None
    target_context_label: str | None
    qualifiers: tuple[str, ...]
    compatibility_tags: tuple[str, ...]
    required_predicates: tuple[AnchorPredicate, ...]
    anchor_text: str
    source_caption: str
    sampling_weight: float
    anchor_origin: str = "source"
    verification_mode: str = "strict"
    base_anchor_id: str | None = None
    donor_anchor_id: str | None = None
    novelty_key: str | None = None
    coverage_keywords: tuple[str, ...] = ()

    def to_prompt_payload(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "source_graph_id": self.source_graph_id,
            "anchor_kind": self.anchor_kind,
            "hard": self.hard,
            "primary": self.primary,
            "anchor_origin": self.anchor_origin,
            "verification_mode": self.verification_mode,
            "base_anchor_id": self.base_anchor_id,
            "donor_anchor_id": self.donor_anchor_id,
            "novelty_key": self.novelty_key,
            "anchor_text": self.anchor_text,
            "host_context": self.host_context_label,
            "target_context": self.target_context_label,
            "qualifiers": list(self.qualifiers),
            "coverage_keywords": list(self.coverage_keywords),
            "source_caption_hint": self.source_caption,
            "required_predicates": [asdict(predicate) for predicate in self.required_predicates],
        }


@dataclass(frozen=True)
class AnchorPack:
    pack_id: str
    reference_graph_ids: tuple[str, ...]
    anchors: tuple[Anchor, ...]
    primary_anchor_ids: tuple[str, ...]
    secondary_anchor_ids: tuple[str, ...]
    generation_brief: str
    opening_style_id: str = ""
    opening_style_hint: str = ""

    def to_prompt_payload(self) -> dict[str, Any]:
        reference_graph_ids = tuple(dict.fromkeys(self.reference_graph_ids))
        source_caption = ""
        if len(reference_graph_ids) == 1 and self.anchors:
            source_caption = self.anchors[0].source_caption
        return {
            "pack_id": self.pack_id,
            "source_graph_id": reference_graph_ids[0] if len(reference_graph_ids) == 1 else None,
            "source_caption_hint": source_caption,
            "reference_graph_ids": list(reference_graph_ids),
            "generation_brief": self.generation_brief,
            "opening_style_id": self.opening_style_id,
            "opening_style_hint": self.opening_style_hint,
            "anchors": [anchor.to_prompt_payload() for anchor in self.anchors],
        }


@dataclass
class GraphData:
    graph_id: str
    path: str
    caption: str
    raw: dict[str, Any]
    nodes: list[dict[str, Any]]
    edges: list[dict[str, Any]]
    node_map: dict[str, dict[str, Any]]
    incoming_edges: dict[str, list[dict[str, Any]]]
    outgoing_edges: dict[str, list[dict[str, Any]]]

    @classmethod
    def from_payload(cls, *, graph_id: str, path: str, payload: dict[str, Any]) -> "GraphData":
        nodes = []
        node_map: dict[str, dict[str, Any]] = {}
        for item in payload.get("nodes", []):
            normalized = {
                "id": str(item["id"]),
                "label": str(item.get("label", "")),
                "type": str(item.get("type", "Other")),
                "polarity": normalize_polarity(item.get("polarity")),
                "description": str(item.get("description", "")),
                "attributes": item.get("attributes") or {},
            }
            nodes.append(normalized)
            node_map[normalized["id"]] = normalized
        edges = []
        incoming: dict[str, list[dict[str, Any]]] = defaultdict(list)
        outgoing: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for index, item in enumerate(payload.get("edges", []), start=1):
            normalized = {
                "id": f"e_{index}",
                "source": str(item["source"]),
                "target": str(item["target"]),
                "relation": str(item.get("relation", "related_to")),
                "polarity": normalize_polarity(item.get("polarity")),
                "description": str(item.get("description", "")),
            }
            edges.append(normalized)
            outgoing[normalized["source"]].append(normalized)
            incoming[normalized["target"]].append(normalized)
        reasoning = payload.get("reasoning_trace") or {}
        caption = str(reasoning.get("input_caption") or payload.get("caption") or "").strip()
        return cls(
            graph_id=graph_id,
            path=path,
            caption=caption,
            raw=payload,
            nodes=nodes,
            edges=edges,
            node_map=node_map,
            incoming_edges=dict(incoming),
            outgoing_edges=dict(outgoing),
        )


@dataclass
class CorpusSummary:
    graph_count: int
    top_level_shapes: dict[str, int]
    node_polarity: dict[str, int]
    edge_polarity: dict[str, int]
    node_types: dict[str, int]
    relations: dict[str, int]
    graphs_with_non_normal: int


@dataclass
class VerificationReport:
    anchor_id: str
    passed: bool
    matched_predicates: list[dict[str, Any]]
    failed_predicates: list[dict[str, Any]]


@dataclass
class AttemptResult:
    attempt_id: int
    pack: AnchorPack
    generated_prompt: str | None
    generation_payload: dict[str, Any] | None
    canonicalized_graph: dict[str, Any] | None
    verification_reports: list[VerificationReport]
    passed: bool
    error: str | None = None
    elapsed_seconds: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "pack": asdict(self.pack),
            "generated_prompt": self.generated_prompt,
            "generation_payload": self.generation_payload,
            "canonicalized_graph": self.canonicalized_graph,
            "verification_reports": [asdict(report) for report in self.verification_reports],
            "passed": self.passed,
            "error": self.error,
            "elapsed_seconds": self.elapsed_seconds,
        }


@dataclass
class RunConfig:
    scene_graph_dir: Path
    output_dir: Path
    target_successes: int = 64
    max_attempts: int = 320
    anchors_per_pack: int = 3
    model_version: str = "gpt5.4"
    credential_name: str = "default"
    num_workers: int = 20
    seed: int = 20260411
    generation_max_output_tokens: int = 1200
    canonicalization_max_output_tokens: int = 3200
    novelty_mode: str = "strict"
    verification_policy: str = "soft"
    analogy_retry_limit: int = 3
    analogy_replace_count: int = 1
    exclude_human_source: bool = False
    resume: bool = False


@dataclass
class ResumeState:
    accepted_prompts: list[str]
    accepted_attempts: int
    raw_passes: int
    overflow_passes: int
    submitted_attempts: int
    completed_attempts: int
    resumed: bool


class GPTClientFactory:
    def __init__(self, *, model_version: str, credential_name: str, generation_max_output_tokens: int, canonicalization_max_output_tokens: int) -> None:
        self.model_version = model_version
        self.credential_name = credential_name
        self.generation_max_output_tokens = generation_max_output_tokens
        self.canonicalization_max_output_tokens = canonicalization_max_output_tokens
        self._local = threading.local()

    def _client(self):
        ensure_autoeval_imports()
        if not hasattr(self._local, "client"):
            from autoeval.llm.gpt_client import GPTClientConfig, RepoGPTClient

            self._local.client = RepoGPTClient(
                GPTClientConfig(
                    model_version=self.model_version,
                    credential_name=self.credential_name,
                    max_output_tokens=max(self.generation_max_output_tokens, self.canonicalization_max_output_tokens),
                    max_attempts=5,
                    retry_backoff_seconds=2.0,
                )
            )
        return self._local.client

    def available(self) -> bool:
        return self._client().available()

    def generate_text(self, *, system_prompt: str, user_text: str, max_output_tokens: int, json_mode: bool = False) -> str:
        return self._client().generate_text(
            system_prompt=system_prompt,
            user_text=user_text,
            json_mode=json_mode,
            max_output_tokens=max_output_tokens,
        )

    def generate_json(self, *, system_prompt: str, user_text: str, max_output_tokens: int) -> dict[str, Any] | list[Any] | None:
        return self._client().generate_json(
            system_prompt=system_prompt,
            user_text=user_text,
            max_output_tokens=max_output_tokens,
        )

    def generate_json_relaxed(self, *, system_prompt: str, user_text: str, max_output_tokens: int) -> tuple[Any, str | None]:
        payload = self.generate_json(
            system_prompt=system_prompt,
            user_text=user_text,
            max_output_tokens=max_output_tokens,
        )
        if payload is not None:
            return payload, None
        raw_text = self.generate_text(
            system_prompt=system_prompt,
            user_text=(
                f"{user_text}\n\nReturn only one valid JSON object. "
                "Do not wrap the JSON in markdown or explanatory prose."
            ),
            max_output_tokens=max_output_tokens,
            json_mode=True,
        )
        return relaxed_json_load(raw_text), raw_text


def load_scene_graphs(scene_graph_dir: Path) -> list[GraphData]:
    graphs = []
    for path in sorted(scene_graph_dir.glob("*.json")):
        payload = json.loads(path.read_text())
        graphs.append(GraphData.from_payload(graph_id=path.stem, path=str(path), payload=payload))
    if not graphs:
        raise RuntimeError(f"No scene graph JSON files found in {scene_graph_dir}")
    return graphs


def build_corpus_summary(graphs: list[GraphData]) -> CorpusSummary:
    top_level_shapes = Counter()
    node_polarity = Counter()
    edge_polarity = Counter()
    node_types = Counter()
    relations = Counter()
    graphs_with_non_normal = 0
    for graph in graphs:
        top_level_shapes[",".join(sorted(graph.raw.keys()))] += 1
        has_non_normal = False
        for node in graph.nodes:
            node_polarity[node["polarity"]] += 1
            node_types[node["type"]] += 1
            if node["polarity"] in NON_NORMAL:
                has_non_normal = True
        for edge in graph.edges:
            edge_polarity[edge["polarity"]] += 1
            relations[edge["relation"]] += 1
            if edge["polarity"] in NON_NORMAL:
                has_non_normal = True
        if has_non_normal:
            graphs_with_non_normal += 1
    return CorpusSummary(
        graph_count=len(graphs),
        top_level_shapes=dict(top_level_shapes),
        node_polarity=dict(node_polarity),
        edge_polarity=dict(edge_polarity),
        node_types=dict(node_types),
        relations=dict(relations),
        graphs_with_non_normal=graphs_with_non_normal,
    )


def parent_context_node_id(node_id: str, graph: GraphData) -> str | None:
    queue = [node_id]
    seen = {node_id}
    while queue:
        current = queue.pop(0)
        incoming = graph.incoming_edges.get(current, [])
        preferred = sorted(
            incoming,
            key=lambda edge: (
                0 if edge["relation"] == "has_part" else 1,
                0 if graph.node_map.get(edge["source"], {}).get("type") == "Entity" else 1,
            ),
        )
        for edge in preferred:
            if edge["relation"] not in {"has_part", "has_struct"}:
                continue
            parent_id = edge["source"]
            if parent_id in seen:
                continue
            parent = graph.node_map.get(parent_id)
            if not parent:
                continue
            if parent["type"] == "Entity":
                return parent_id
            seen.add(parent_id)
            queue.append(parent_id)
    return None


def simple_attribute_labels(node_id: str, graph: GraphData, *, polarity: str = "NORMAL", limit: int = 3) -> list[str]:
    labels = []
    for edge in graph.outgoing_edges.get(node_id, []):
        if edge["relation"] != "has_attribute" or edge["polarity"] != polarity:
            continue
        target = graph.node_map.get(edge["target"])
        if not target or target["type"] != "Attribute":
            continue
        label = clean_sentence(target["label"])
        if not label:
            continue
        labels.append(label)
    return labels[:limit]


def describe_node_in_context(node_id: str, graph: GraphData) -> str:
    node = graph.node_map.get(node_id)
    if not node:
        return node_id
    base = clean_sentence(node["label"])
    parent_id = parent_context_node_id(node_id, graph)
    if not parent_id:
        return base
    parent = graph.node_map.get(parent_id)
    if not parent:
        return base
    parent_label = clean_sentence(parent["label"])
    if not parent_label or label_match(base, parent_label):
        return base
    return f"{parent_label} {base}"


def describe_entity_phrase(node_id: str, graph: GraphData) -> str:
    node = graph.node_map.get(node_id)
    if not node:
        return node_id
    base = describe_node_in_context(node_id, graph)
    if node["type"] != "Entity":
        return base
    attrs = []
    count_label = None
    for label in simple_attribute_labels(node_id, graph, polarity="NORMAL", limit=4):
        tokens = set(text_tokens(label))
        if not tokens:
            continue
        if any(token in COUNT_HINTS for token in tokens) and count_label is None:
            count_label = label
            continue
        if len(tokens) <= 3:
            attrs.append(label)
    pieces = []
    if count_label:
        if count_label.startswith("pair"):
            pieces.append("a pair of")
        elif count_label.startswith("two"):
            pieces.append("two")
        elif count_label.startswith("three"):
            pieces.append("three")
        elif count_label.startswith("four"):
            pieces.append("four")
        else:
            pieces.append(count_label)
    pieces.extend(attrs[:2])
    pieces.append(base)
    phrase = " ".join(piece for piece in pieces if piece)
    return phrase.strip()


def edge_text_bundle(edge: dict[str, Any], source: dict[str, Any], target: dict[str, Any], companion_attrs: Iterable[str]) -> str:
    chunks = [edge["relation"], edge["description"], source.get("label", ""), target.get("label", "")]
    chunks.extend(companion_attrs)
    return " ".join(chunk for chunk in chunks if chunk).lower()


def classify_edge_anchor(edge: dict[str, Any], source: dict[str, Any], target: dict[str, Any], companion_attrs: Iterable[str]) -> str:
    edge_bundle = " ".join([edge["relation"], edge["description"], source.get("label", ""), target.get("label", "")]).lower()
    bundle = edge_text_bundle(edge, source, target, companion_attrs)
    if "embed" in edge_bundle:
        return "embedded_feature"
    if any(word in edge_bundle for word in ("fusion", "hybrid", "fused")):
        return "fusion_hybrid"
    if any(word in edge_bundle for word in ("transform", "morph", "turn into", "grows into", "grow into")):
        return "transform_morph"
    if any(word in edge_bundle for word in ("inside", "filled", "content", "pulp")):
        return "content_swap_inside"
    if any(word in edge_bundle for word in ("attach", "connect")):
        return "attachment_connection"
    if any(word in edge_bundle for word in ("bigger", "smaller", "larger", "comparative size")):
        return "comparative_scale"
    if any(word in edge_bundle for word in ("missing", "absent", "empty", "only", "without")):
        return "absence_or_exclusivity"
    if any(word in edge_bundle for word in ("text", "character", "letter", "word", "typo")):
        return "textual_counterfactual"
    if any(word in edge_bundle for word in ("unsupported", "upside", "inverted", "vertical", "horizontal", "rotate")):
        return "structural_impossibility"
    if any(word in bundle for word in ("replace", "swap", "substitution")):
        if any(token in bundle for token in MATERIAL_HINTS):
            return "material_swap"
        return "replacement_swap"
    return "other_counterreal"


def keyword_hints_for_kind(anchor_kind: str) -> tuple[str, ...]:
    return KEYWORD_MAP.get(anchor_kind, ())


def edge_relation_options(anchor_kind: str, relation: str) -> tuple[str, ...]:
    if relation == "relationship_edge":
        return ("relationship_edge",)
    if anchor_kind == "fusion_hybrid":
        return ("has_struct", "relationship_edge", "has_part")
    return (relation,)


def sampling_weight_for_anchor(anchor_kind: str, anchor_text: str, graph_caption: str) -> float:
    weight = 1.0
    if anchor_kind in {
        "replacement_swap",
        "material_swap",
        "embedded_feature",
        "transform_morph",
        "content_swap_inside",
        "attachment_connection",
        "comparative_scale",
        "structural_impossibility",
    }:
        weight += 1.0
    if any(char for char in anchor_text if ord(char) > 127):
        weight -= 0.35
    if len(text_tokens(anchor_text)) > 14:
        weight -= 0.3
    if any(token in text_tokens(graph_caption) for token in ("ui", "interface", "spreadsheet", "windows", "character")):
        weight -= 0.2
    if set(text_tokens(graph_caption)) & HUMAN_TERMS:
        weight -= 0.7
    if set(text_tokens(anchor_text)) & HUMAN_TERMS:
        weight -= 0.3
    if anchor_kind in {"other_counterreal", "textual_counterfactual"}:
        weight -= 0.55
    if any(token in text_tokens(anchor_text) for token in ("constraint", "concept", "interface", "ui", "depiction")):
        weight -= 0.45
    return max(weight, 0.2)


def is_high_confidence_anchor(anchor: Anchor) -> bool:
    allowed_kinds = {
        "replacement_swap",
        "material_swap",
        "embedded_feature",
        "fusion_hybrid",
        "transform_morph",
        "content_swap_inside",
        "attachment_connection",
        "comparative_scale",
        "absence_or_exclusivity",
        "structural_impossibility",
        "secondary_exact_constraint",
    }
    if anchor.anchor_kind not in allowed_kinds:
        return False
    banned_tokens = {
        "concept",
        "constraint",
        "depiction",
        "interface",
        "ui",
        "character",
        "text",
        "letter",
        "word",
        "component",
        "stroke",
        "segment",
        "readability",
        "calligraphy",
        "graffiti",
        "display",
        "photo",
        "source",
        "distributed",
        "platform",
    }
    merged_tokens = set(text_tokens(anchor.anchor_text)) | set(text_tokens(anchor.source_caption))
    if merged_tokens & banned_tokens:
        return False
    if anchor.anchor_kind == "secondary_exact_constraint":
        return bool(merged_tokens & {"horizontal", "vertical", "empty", "opposite", "backward", "upside", "inverted"})
    return True


def build_edge_anchor(
    *,
    graph: GraphData,
    edge: dict[str, Any],
    primary: bool,
    anchor_index: int,
) -> Anchor:
    source = graph.node_map[edge["source"]]
    target = graph.node_map[edge["target"]]
    companion_attrs = simple_attribute_labels(edge["source"], graph, polarity=edge["polarity"], limit=3)
    anchor_kind = classify_edge_anchor(edge, source, target, companion_attrs)
    host_label = source["label"]
    target_label = target["label"]
    host_context = describe_entity_phrase(edge["source"], graph)
    target_context = describe_entity_phrase(edge["target"], graph)
    description = clean_sentence(edge["description"])
    if not description:
        if edge["relation"] == "has_attribute":
            description = f"{host_context} has {target_context}"
        elif edge["relation"] == "has_struct":
            description = f"{host_context} has {target_context}"
        elif anchor_kind in {"replacement_swap", "material_swap"}:
            description = f"{host_context} is replaced by {target_context}"
        elif anchor_kind == "embedded_feature":
            description = f"{target_context} is embedded in {host_context}"
        elif anchor_kind == "transform_morph":
            description = f"{host_context} transforms into {target_context}"
        elif anchor_kind == "content_swap_inside":
            description = f"{host_context} is inside {target_context}"
        elif anchor_kind == "attachment_connection":
            description = f"{host_context} is attached to {target_context}"
        elif anchor_kind == "comparative_scale":
            description = f"{host_context} is bigger than {target_context}"
        else:
            description = f"{host_context} relates to {target_context}"
    predicates = [
        AnchorPredicate(
            predicate_type="edge",
            source_label=host_label,
            relation=edge["relation"],
            relation_options=edge_relation_options(anchor_kind, edge["relation"]),
            target_label=target_label,
            polarity=edge["polarity"],
            description_keywords=keyword_hints_for_kind(anchor_kind),
        )
    ]
    if edge["relation"] == "has_attribute":
        predicates[0] = AnchorPredicate(
            predicate_type="host_has_attribute",
            source_label=host_label,
            relation="has_attribute",
            relation_options=("has_attribute",),
            target_label=target_label,
            polarity=edge["polarity"],
            description_keywords=keyword_hints_for_kind(anchor_kind),
        )
    elif edge["relation"] == "has_struct":
        predicates[0] = AnchorPredicate(
            predicate_type="host_has_struct",
            source_label=host_label,
            relation="has_struct",
            relation_options=("has_struct",),
            target_label=target_label,
            polarity=edge["polarity"],
            description_keywords=keyword_hints_for_kind(anchor_kind),
        )
    qualifiers = tuple(companion_attrs)
    compatibility_tags = tuple(
        sorted(
            {
                f"kind:{anchor_kind}",
                f"host:{clean_sentence(host_context).lower()}",
                f"polarity:{edge['polarity']}",
            }
        )
    )
    anchor_id = f"{graph.graph_id}-a{anchor_index}"
    anchor_text = clean_sentence(description)
    return Anchor(
        anchor_id=anchor_id,
        source_graph_id=graph.graph_id,
        anchor_kind=anchor_kind,
        polarity=edge["polarity"],
        hard=True,
        primary=primary,
        source_node_ids=(edge["source"], edge["target"]),
        source_edge_ids=(edge["id"],),
        host_label=host_label,
        host_context_label=host_context,
        target_label=target_label,
        target_context_label=target_context,
        qualifiers=qualifiers,
        compatibility_tags=compatibility_tags,
        required_predicates=tuple(predicates),
        anchor_text=anchor_text,
        source_caption=graph.caption,
        sampling_weight=sampling_weight_for_anchor(anchor_kind, anchor_text, graph.caption),
    )


def build_node_anchor(*, graph: GraphData, node: dict[str, Any], anchor_index: int) -> Anchor:
    context = describe_entity_phrase(node["id"], graph)
    anchor_kind = "other_counterreal"
    description = clean_sentence(node["description"]) or context
    predicate = AnchorPredicate(
        predicate_type="node",
        source_label=node["label"],
        polarity=node["polarity"],
        node_type=node["type"],
        description_keywords=keyword_hints_for_kind(anchor_kind),
    )
    return Anchor(
        anchor_id=f"{graph.graph_id}-a{anchor_index}",
        source_graph_id=graph.graph_id,
        anchor_kind=anchor_kind,
        polarity=node["polarity"],
        hard=True,
        primary=True,
        source_node_ids=(node["id"],),
        source_edge_ids=(),
        host_label=node["label"],
        host_context_label=context,
        target_label=None,
        target_context_label=None,
        qualifiers=(),
        compatibility_tags=(f"kind:{anchor_kind}", f"host:{clean_sentence(context).lower()}", f"polarity:{node['polarity']}"),
        required_predicates=(predicate,),
        anchor_text=description,
        source_caption=graph.caption,
        sampling_weight=sampling_weight_for_anchor(anchor_kind, description, graph.caption) - 0.4,
    )


def maybe_secondary_anchor(*, graph: GraphData, edge: dict[str, Any], anchor_index: int) -> Anchor | None:
    if edge["polarity"] in NON_NORMAL:
        return None
    source = graph.node_map[edge["source"]]
    target = graph.node_map[edge["target"]]
    bundle = edge_text_bundle(edge, source, target, simple_attribute_labels(edge["source"], graph, limit=3))
    target_tokens = set(text_tokens(target.get("label", ""))) | set(text_tokens(target.get("description", ""))) | set(
        text_tokens(short_json_dump(target.get("attributes", {})))
    )
    if edge["relation"] == "has_attribute":
        if not (
            target_tokens & SECONDARY_HINTS
            or target_tokens & COUNT_HINTS
            or any(key in target.get("attributes", {}) for key in ("count", "value", "degrees", "degree", "exclusive"))
        ):
            return None
    elif edge["relation"] == "has_struct":
        if not (target_tokens & SECONDARY_HINTS or "degrees" in bundle or "rotation" in bundle):
            return None
    else:
        if not (target_tokens & {"left", "right", "opposite", "backwards"} or "degrees" in bundle):
            return None
    anchor = build_edge_anchor(graph=graph, edge=edge, primary=False, anchor_index=anchor_index)
    return Anchor(
        anchor_id=anchor.anchor_id,
        source_graph_id=anchor.source_graph_id,
        anchor_kind="secondary_exact_constraint",
        polarity=anchor.polarity,
        hard=anchor.hard,
        primary=False,
        source_node_ids=anchor.source_node_ids,
        source_edge_ids=anchor.source_edge_ids,
        host_label=anchor.host_label,
        host_context_label=anchor.host_context_label,
        target_label=anchor.target_label,
        target_context_label=anchor.target_context_label,
        qualifiers=anchor.qualifiers,
        compatibility_tags=anchor.compatibility_tags,
        required_predicates=anchor.required_predicates,
        anchor_text=anchor.anchor_text,
        source_caption=anchor.source_caption,
        sampling_weight=max(anchor.sampling_weight - 0.4, 0.2),
    )


def extract_anchors(graphs: list[GraphData]) -> tuple[list[Anchor], list[Anchor], dict[str, Any]]:
    primary: list[Anchor] = []
    secondary: list[Anchor] = []
    summary = {
        "graphs": len(graphs),
        "primary_anchor_count": 0,
        "secondary_anchor_count": 0,
        "primary_kinds": Counter(),
        "secondary_kinds": Counter(),
    }
    for graph in graphs:
        used_non_normal_attr_edges: set[str] = set()
        anchor_index = 1
        for edge in graph.edges:
            if edge["polarity"] not in NON_NORMAL:
                continue
            if edge["relation"] == "has_attribute":
                continue
            anchor = build_edge_anchor(graph=graph, edge=edge, primary=True, anchor_index=anchor_index)
            primary.append(anchor)
            summary["primary_kinds"][anchor.anchor_kind] += 1
            anchor_index += 1
            for maybe_attr in graph.outgoing_edges.get(edge["source"], []):
                if maybe_attr["polarity"] in NON_NORMAL and maybe_attr["relation"] == "has_attribute":
                    used_non_normal_attr_edges.add(maybe_attr["id"])
        for edge in graph.edges:
            if edge["polarity"] in NON_NORMAL and edge["relation"] == "has_attribute" and edge["id"] not in used_non_normal_attr_edges:
                anchor = build_edge_anchor(graph=graph, edge=edge, primary=True, anchor_index=anchor_index)
                primary.append(anchor)
                summary["primary_kinds"][anchor.anchor_kind] += 1
                anchor_index += 1
        incident_non_normal = {
            node_id
            for edge in graph.edges
            if edge["polarity"] in NON_NORMAL
            for node_id in (edge["source"], edge["target"])
        }
        for node in graph.nodes:
            if node["polarity"] in NON_NORMAL and node["id"] not in incident_non_normal:
                anchor = build_node_anchor(graph=graph, node=node, anchor_index=anchor_index)
                primary.append(anchor)
                summary["primary_kinds"][anchor.anchor_kind] += 1
                anchor_index += 1
        for edge in graph.edges:
            candidate = maybe_secondary_anchor(graph=graph, edge=edge, anchor_index=anchor_index)
            if candidate is None:
                continue
            secondary.append(candidate)
            summary["secondary_kinds"][candidate.anchor_kind] += 1
            anchor_index += 1
    summary["primary_anchor_count"] = len(primary)
    summary["secondary_anchor_count"] = len(secondary)
    summary["primary_kinds"] = dict(summary["primary_kinds"])
    summary["secondary_kinds"] = dict(summary["secondary_kinds"])
    return primary, secondary, summary


def weighted_choice(rng: random.Random, anchors: list[Anchor]) -> Anchor:
    weights = [anchor.sampling_weight for anchor in anchors]
    return rng.choices(anchors, weights=weights, k=1)[0]


def anchor_count_distribution(max_anchors_per_pack: int) -> tuple[tuple[int, float], ...]:
    capped = max(1, min(3, int(max_anchors_per_pack)))
    raw = ((1, 0.7), (2, 0.25), (3, 0.05))
    filtered = tuple((count, weight) for count, weight in raw if count <= capped)
    total = sum(weight for _, weight in filtered) or 1.0
    return tuple((count, weight / total) for count, weight in filtered)


def sample_opening_style(rng: random.Random) -> tuple[str, str]:
    return rng.choice(OPENING_STYLE_HINTS)


def looks_formulaic_prompt_opening(prompt: str) -> bool:
    normalized = str(prompt or "").strip().lower()
    return any(normalized.startswith(prefix) for prefix in FORMULAIC_OPENING_PREFIXES)


def prompt_image_description_issue(prompt: str) -> str | None:
    text = str(prompt or "").strip()
    for pattern, reason in NON_VISUAL_PROMPT_PATTERNS:
        if pattern.search(text):
            return reason
    return None


def prompt_unrequested_human_issue(prompt: str, pack_payload: dict[str, Any]) -> str | None:
    prompt_terms = set(text_tokens(prompt))
    if not (prompt_terms & HUMAN_TERMS):
        return None
    source_chunks = [
        str(pack_payload.get("generation_brief") or ""),
        str(pack_payload.get("source_caption_hint") or ""),
    ]
    for anchor in pack_payload.get("anchors", []):
        if not isinstance(anchor, dict):
            continue
        source_chunks.extend(
            str(anchor.get(key) or "")
            for key in (
                "anchor_text",
                "host_context",
                "target_context",
                "source_caption_hint",
            )
        )
    source_terms = set(text_tokens(" ".join(source_chunks)))
    if source_terms & HUMAN_TERMS:
        return None
    return "the prompt introduced a person or human body part even though the source graph did not require one"


def anchor_has_human_source(anchor: Anchor) -> bool:
    return bool(set(text_tokens(f"{anchor.source_caption} {anchor.anchor_text}")) & HUMAN_TERMS)


def anchors_compatible(existing: list[Anchor], candidate: Anchor) -> bool:
    candidate_host = clean_sentence(candidate.host_context_label).lower()
    candidate_target = clean_sentence(candidate.target_context_label or "").lower()
    for anchor in existing:
        if anchor.anchor_id == candidate.anchor_id:
            return False
        if anchor.source_graph_id != candidate.source_graph_id:
            return False
        same_host = clean_sentence(anchor.host_context_label).lower() == candidate_host
        same_kind = anchor.anchor_kind == candidate.anchor_kind
        if same_host and same_kind and clean_sentence(anchor.target_context_label or "").lower() != candidate_target:
            return False
        if same_host and anchor.polarity == candidate.polarity and anchor.target_context_label != candidate.target_context_label:
            if anchor.anchor_kind in {"replacement_swap", "material_swap", "embedded_feature", "secondary_exact_constraint"}:
                return False
    return True


class AnchorSampler:
    def __init__(self, *, primary: list[Anchor], secondary: list[Anchor], anchors_per_pack: int, seed: int) -> None:
        self.primary = list(primary)
        self.secondary = list(secondary)
        self.preferred_primary = [anchor for anchor in self.primary if is_high_confidence_anchor(anchor)]
        self.preferred_secondary = [
            anchor
            for anchor in self.secondary
            if is_high_confidence_anchor(anchor) and anchor.anchor_kind == "secondary_exact_constraint"
        ]
        self.anchors_per_pack = max(1, min(3, anchors_per_pack))
        self.anchor_count_distribution = anchor_count_distribution(self.anchors_per_pack)
        self.rng = random.Random(seed)

    def _sample_pack_size(self) -> int:
        counts = [count for count, _ in self.anchor_count_distribution]
        weights = [weight for _, weight in self.anchor_count_distribution]
        return self.rng.choices(counts, weights=weights, k=1)[0]

    def sample_pack(self, attempt_id: int) -> AnchorPack:
        if not self.primary:
            raise RuntimeError("Primary anchor pool is empty.")
        for _ in range(64):
            target_pack_size = self._sample_pack_size()
            first_pool = self.preferred_primary or self.primary
            selected = [weighted_choice(self.rng, first_pool)]
            while len(selected) < target_pack_size:
                use_secondary = bool(self.preferred_secondary or self.secondary) and self.rng.random() < 0.2
                if use_secondary:
                    pool = self.preferred_secondary or self.secondary
                else:
                    pool = self.preferred_primary or self.primary
                candidates = [anchor for anchor in pool if anchors_compatible(selected, anchor)]
                if not candidates and use_secondary:
                    fallback_primary = self.preferred_primary or self.primary
                    candidates = [anchor for anchor in fallback_primary if anchors_compatible(selected, anchor)]
                if not candidates:
                    candidates = [anchor for anchor in self.primary if anchors_compatible(selected, anchor)]
                if not candidates:
                    break
                selected.append(weighted_choice(self.rng, candidates))
            if len(selected) != target_pack_size:
                continue
            primary_anchor_ids = tuple(anchor.anchor_id for anchor in selected if anchor.primary)
            if not primary_anchor_ids:
                continue
            pack_id = f"pack-{attempt_id:04d}"
            brief = " | ".join(f"{anchor.anchor_id}: {anchor.anchor_text}" for anchor in selected)
            opening_style_id, opening_style_hint = sample_opening_style(self.rng)
            reference_graph_ids = tuple(dict.fromkeys(anchor.source_graph_id for anchor in selected))
            return AnchorPack(
                pack_id=pack_id,
                reference_graph_ids=reference_graph_ids,
                anchors=tuple(selected),
                primary_anchor_ids=primary_anchor_ids,
                secondary_anchor_ids=tuple(anchor.anchor_id for anchor in selected if not anchor.primary),
                generation_brief=brief,
                opening_style_id=opening_style_id,
                opening_style_hint=opening_style_hint,
            )
        raise RuntimeError("Failed to sample a compatible anchor pack.")


def normalize_canonical_payload(payload: dict[str, Any], prompt: str) -> dict[str, Any]:
    normalized = dict(payload)
    for nested_key in ("scene_graph", "graph", "final_graph"):
        candidate = normalized.get(nested_key)
        if isinstance(candidate, dict):
            if not isinstance(normalized.get("nodes"), list) and isinstance(candidate.get("nodes"), list):
                normalized["nodes"] = candidate["nodes"]
            if not isinstance(normalized.get("edges"), list) and isinstance(candidate.get("edges"), list):
                normalized["edges"] = candidate["edges"]
    normalized.setdefault("caption", prompt)
    reasoning = normalized.get("reasoning_trace")
    if not isinstance(reasoning, dict):
        reasoning = {"input_caption": prompt}
    else:
        reasoning = dict(reasoning)
        reasoning.setdefault("input_caption", prompt)
    normalized["reasoning_trace"] = reasoning
    if (
        "nodes" not in normalized
        and "edges" not in normalized
        and any(key in normalized for key in ("input_caption", "iterations", "final_summary"))
    ):
        raise RuntimeError("Canonicalization returned only a reasoning-trace object without top-level nodes/edges arrays.")
    if not isinstance(normalized.get("nodes"), list) or not isinstance(normalized.get("edges"), list):
        raise RuntimeError("Canonicalization returned JSON without list-valued nodes/edges.")
    return normalized


def canonicalize_prompt_with_retry(
    *,
    client_factory: GPTClientFactory,
    scene_graph_prompt: str,
    build_canonicalization_user_text,
    prompt: str,
    max_output_tokens: int,
) -> tuple[dict[str, Any], Any]:
    attempts = [
        (
            build_canonicalization_user_text(prompt),
            max_output_tokens,
        ),
        (
            build_canonicalization_user_text(
                prompt,
                retry_reason="the previous response omitted the top-level `nodes` / `edges` arrays or placed them under the wrong object",
            ),
            max(max_output_tokens, 3200),
        ),
        (
            build_canonicalization_user_text(
                prompt,
                retry_reason="the previous response returned only reasoning_trace; return the full outer object and keep reasoning_trace concise so `nodes` and `edges` are included",
            ),
            max(max_output_tokens, 3200),
        ),
    ]
    last_error: Exception | None = None
    last_payload: Any = None
    for user_text, token_limit in attempts:
        payload, raw_text = client_factory.generate_json_relaxed(
            system_prompt=scene_graph_prompt,
            user_text=user_text,
            max_output_tokens=token_limit,
        )
        last_payload = payload if payload is not None else raw_text
        if not isinstance(payload, dict):
            last_error = RuntimeError(f"Canonicalization returned non-dict JSON. raw_text_preview={str(raw_text or '')[:800]!r}")
            continue
        try:
            return normalize_canonical_payload(payload, prompt), payload
        except Exception as exc:
            last_error = exc
            last_payload = payload
            continue
    if last_error is None:
        raise RuntimeError("Canonicalization failed without returning any payload.")
    raise RuntimeError(f"{last_error} payload_preview={short_json_dump(last_payload)[:800]}")


def polarity_matches(expected: str, actual: str) -> bool:
    if expected in NON_NORMAL:
        return actual in NON_NORMAL
    return expected == actual


def verify_node_predicate(predicate: AnchorPredicate, graph: GraphData) -> dict[str, Any] | None:
    for node in graph.nodes:
        if not polarity_matches(predicate.polarity, node["polarity"]):
            continue
        if predicate.node_type and node["type"] != predicate.node_type:
            continue
        if predicate.source_label and label_match(predicate.source_label, node["label"], candidate_description=node["description"]):
            return {"node_id": node["id"], "label": node["label"], "type": node["type"]}
    return None


def verify_edge_like_predicate(predicate: AnchorPredicate, graph: GraphData) -> dict[str, Any] | None:
    for edge in graph.edges:
        if not polarity_matches(predicate.polarity, edge["polarity"]):
            continue
        relation_ok = False
        relation_options = predicate.relation_options or ((predicate.relation,) if predicate.relation else ())
        if edge["relation"] in relation_options:
            relation_ok = True
        if not relation_ok and predicate.description_keywords:
            edge_desc_tokens = set(text_tokens(edge["description"]))
            relation_ok = any(keyword in edge_desc_tokens for keyword in predicate.description_keywords)
        if not relation_ok:
            continue
        source = graph.node_map.get(edge["source"])
        target = graph.node_map.get(edge["target"])
        if not source or not target:
            continue
        if predicate.source_label and not label_match(predicate.source_label, source["label"], candidate_description=source["description"]):
            continue
        if predicate.target_label and not label_match(predicate.target_label, target["label"], candidate_description=target["description"]):
            continue
        return {
            "edge_id": edge["id"],
            "relation": edge["relation"],
            "source_label": source["label"],
            "target_label": target["label"],
        }
    return None


def non_normal_graph_evidence(graph: GraphData) -> list[dict[str, Any]]:
    evidence: list[dict[str, Any]] = []
    for node in graph.nodes:
        if node["polarity"] not in NON_NORMAL:
            continue
        evidence.append(
            {
                "evidence_type": "node",
                "evidence_id": node["id"],
                "tokens": set(text_tokens(node["label"])) | set(text_tokens(node["description"])),
                "label": node["label"],
                "description": node["description"],
            }
        )
    for edge in graph.edges:
        if edge["polarity"] not in NON_NORMAL:
            continue
        source = graph.node_map.get(edge["source"], {})
        target = graph.node_map.get(edge["target"], {})
        evidence.append(
            {
                "evidence_type": "edge",
                "evidence_id": edge["id"],
                "tokens": (
                    set(text_tokens(edge["description"]))
                    | set(text_tokens(edge["relation"]))
                    | set(text_tokens(source.get("label", "")))
                    | set(text_tokens(target.get("label", "")))
                ),
                "relation": edge["relation"],
                "source_label": source.get("label"),
                "target_label": target.get("label"),
                "description": edge["description"],
            }
        )
    return evidence


def verify_soft_anchor(anchor: Anchor, graph: GraphData, generation_payload: dict[str, Any] | None) -> VerificationReport:
    matched: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    coverage = None
    for item in (generation_payload or {}).get("anchor_coverage", []):
        if isinstance(item, dict) and item.get("anchor_id") == anchor.anchor_id:
            coverage = item
            break
    if not coverage or not str(coverage.get("rendered_clause", "")).strip():
        failed.append({"reason": "missing_anchor_coverage", "anchor_id": anchor.anchor_id})
        return VerificationReport(anchor_id=anchor.anchor_id, passed=False, matched_predicates=matched, failed_predicates=failed)
    evidence = non_normal_graph_evidence(graph)
    if not evidence:
        failed.append({"reason": "missing_non_normal_evidence", "anchor_id": anchor.anchor_id})
        return VerificationReport(anchor_id=anchor.anchor_id, passed=False, matched_predicates=matched, failed_predicates=failed)
    coverage_tokens = set(anchor.coverage_keywords) | set(text_tokens(str(coverage.get("rendered_clause", ""))))
    kind_tokens = set(keyword_hints_for_kind(anchor.anchor_kind))
    host_tokens = set(text_tokens(anchor.host_context_label))
    target_tokens = set(text_tokens(anchor.target_context_label or ""))
    for item in evidence:
        candidate_tokens = set(item["tokens"])
        if not (coverage_tokens & candidate_tokens):
            continue
        if kind_tokens & candidate_tokens or host_tokens & candidate_tokens or target_tokens & candidate_tokens:
            matched.append(
                {
                    "soft_match": {
                        "coverage": coverage,
                        "evidence_type": item["evidence_type"],
                        "evidence_id": item["evidence_id"],
                        "overlap_tokens": sorted((coverage_tokens | kind_tokens | host_tokens | target_tokens) & candidate_tokens),
                    }
                }
            )
            return VerificationReport(anchor_id=anchor.anchor_id, passed=True, matched_predicates=matched, failed_predicates=failed)
    failed.append(
        {
            "reason": "soft_anchor_not_grounded",
            "anchor_id": anchor.anchor_id,
            "coverage": coverage,
            "coverage_keywords": sorted(coverage_tokens),
        }
    )
    return VerificationReport(anchor_id=anchor.anchor_id, passed=False, matched_predicates=matched, failed_predicates=failed)


def verify_anchor(anchor: Anchor, graph: GraphData, *, generation_payload: dict[str, Any] | None = None) -> VerificationReport:
    if anchor.verification_mode == "soft":
        return verify_soft_anchor(anchor, graph, generation_payload)
    matched = []
    failed = []
    for predicate in anchor.required_predicates:
        if predicate.predicate_type == "node":
            result = verify_node_predicate(predicate, graph)
        else:
            result = verify_edge_like_predicate(predicate, graph)
        payload = {"predicate": asdict(predicate), "match": result}
        if result is None:
            failed.append(payload)
        else:
            matched.append(payload)
    return VerificationReport(anchor_id=anchor.anchor_id, passed=not failed, matched_predicates=matched, failed_predicates=failed)


def canonical_graph_from_payload(*, graph_id: str, payload: dict[str, Any]) -> GraphData:
    return GraphData.from_payload(graph_id=graph_id, path=f"<generated:{graph_id}>", payload=payload)


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            rows.append(json.loads(text))
    return rows


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _coerce_non_negative_int(value: Any, *, default: int = 0) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(number, 0)


def collect_resume_state(*, passed_path: Path, failed_path: Path, progress_path: Path) -> ResumeState:
    passed_rows = read_jsonl(passed_path)
    failed_rows = read_jsonl(failed_path)
    progress_payload = read_json(progress_path)
    completed_attempt_ids = {
        _coerce_non_negative_int(row.get("attempt_id"), default=-1)
        for row in [*passed_rows, *failed_rows]
        if _coerce_non_negative_int(row.get("attempt_id"), default=-1) >= 0
    }
    max_attempt_id = max(completed_attempt_ids, default=0)
    accepted_attempts = len(passed_rows)
    raw_passes = max(
        accepted_attempts,
        _coerce_non_negative_int(progress_payload.get("raw_passes"), default=accepted_attempts),
    )
    submitted_attempts = max(
        max_attempt_id,
        _coerce_non_negative_int(progress_payload.get("submitted_attempts"), default=max_attempt_id),
    )
    completed_attempts = max(
        len(completed_attempt_ids),
        _coerce_non_negative_int(progress_payload.get("completed_attempts"), default=len(completed_attempt_ids)),
    )
    overflow_passes = max(
        0,
        raw_passes - accepted_attempts,
        _coerce_non_negative_int(progress_payload.get("overflow_passes"), default=0),
    )
    return ResumeState(
        accepted_prompts=[str(row.get("generated_prompt") or "") for row in passed_rows],
        accepted_attempts=accepted_attempts,
        raw_passes=raw_passes,
        overflow_passes=overflow_passes,
        submitted_attempts=submitted_attempts,
        completed_attempts=completed_attempts,
        resumed=bool(passed_rows or failed_rows or progress_payload),
    )


def write_progress_state(
    path: Path,
    *,
    config: RunConfig,
    submitted_attempts: int,
    completed_attempts: int,
    accepted_attempts: int,
    raw_passes: int,
    overflow_passes: int,
    resumed_from_submitted: int = 0,
    resumed_from_completed: int = 0,
    resumed_from_accepted: int = 0,
) -> None:
    write_json(
        path,
        {
            "scene_graph_dir": str(config.scene_graph_dir),
            "output_dir": str(config.output_dir),
            "model_version": config.model_version,
            "credential_name": config.credential_name,
            "target_successes": config.target_successes,
            "max_attempts": config.max_attempts,
            "num_workers": config.num_workers,
            "resume_enabled": config.resume,
            "submitted_attempts": submitted_attempts,
            "completed_attempts": completed_attempts,
            "accepted_attempts": accepted_attempts,
            "raw_passes": raw_passes,
            "overflow_passes": overflow_passes,
            "resumed_from": {
                "submitted_attempts": resumed_from_submitted,
                "completed_attempts": resumed_from_completed,
                "accepted_attempts": resumed_from_accepted,
            },
            "updated_at_unix": time.time(),
        },
    )


def replay_attempt_history(
    *,
    submitted_attempts: int,
    sampler: "AnchorSampler",
    deriver: Any | None,
    config: RunConfig,
) -> None:
    if submitted_attempts <= 0:
        return
    print(f"[resume] replaying sampler state for {submitted_attempts} submitted attempts", flush=True)
    for attempt_id in range(1, submitted_attempts + 1):
        prepare_attempt_pack(attempt_id=attempt_id, sampler=sampler, deriver=deriver, config=config)
        if attempt_id % 100 == 0 or attempt_id == submitted_attempts:
            print(f"[resume] replayed {attempt_id}/{submitted_attempts} attempt packs", flush=True)


def import_prompt_builder(*, novelty_mode: str = "strict"):
    from counter_real_synth.prompts import (
        ANALOGY_PROMPT_GENERATOR_SYSTEM,
        CANONICALIZE_SCENE_GRAPH_SYSTEM,
        PROMPT_GENERATOR_SYSTEM,
        build_canonicalization_user_text,
        build_generation_user_text,
    )

    prompt_system = ANALOGY_PROMPT_GENERATOR_SYSTEM if novelty_mode == "analogy" else PROMPT_GENERATOR_SYSTEM
    return (
        prompt_system,
        build_generation_user_text,
        CANONICALIZE_SCENE_GRAPH_SYSTEM,
        build_canonicalization_user_text,
    )


def generate_prompt_with_retry(
    *,
    client_factory: GPTClientFactory,
    prompt_system: str,
    build_generation_user_text,
    pack_payload: dict[str, Any],
    novelty_mode: str,
    max_output_tokens: int,
) -> tuple[dict[str, Any], str]:
    retry_reasons = [None]
    last_payload: Any = None
    last_raw_text: str | None = None
    for retry_reason in retry_reasons:
        generation_raw, generation_raw_text = client_factory.generate_json_relaxed(
            system_prompt=prompt_system,
            user_text=build_generation_user_text(
                pack_payload,
                novelty_mode=novelty_mode,
                retry_reason=retry_reason,
            ),
            max_output_tokens=max_output_tokens,
        )
        last_payload = generation_raw
        last_raw_text = generation_raw_text
        if not isinstance(generation_raw, dict):
            raise RuntimeError(
                "Prompt generation returned non-dict JSON. "
                f"raw_text_preview={str(generation_raw_text or '')[:800]!r}"
            )
        generation_payload = dict(generation_raw)
        generated_prompt = str(generation_payload.get("prompt", "")).strip()
        if not generated_prompt:
            raise RuntimeError("Prompt generation returned an empty prompt.")
        image_description_issue = prompt_image_description_issue(generated_prompt)
        if retry_reason is None and image_description_issue:
            retry_reasons.append(
                f"{image_description_issue}; rewrite it as a direct visual description of one coherent image without "
                "instructional or abstract phrasing"
            )
            continue
        human_issue = prompt_unrequested_human_issue(generated_prompt, pack_payload)
        if retry_reason is None and human_issue:
            retry_reasons.append(
                f"{human_issue}; rewrite without people unless the selected source graph explicitly requires them"
            )
            continue
        if retry_reason is None and looks_formulaic_prompt_opening(generated_prompt):
            retry_reasons.append(
                "the previous prompt used a generic stock opening such as 'A ...' or 'Close-up ...'; "
                "rewrite it with a more varied opening while keeping it short and preserving all anchors"
            )
            continue
        return generation_payload, generated_prompt
    if not isinstance(last_payload, dict):
        raise RuntimeError(
            "Prompt generation returned non-dict JSON. "
            f"raw_text_preview={str(last_raw_text or '')[:800]!r}"
        )
    generation_payload = dict(last_payload)
    generated_prompt = str(generation_payload.get("prompt", "")).strip()
    if not generated_prompt:
        raise RuntimeError("Prompt generation returned an empty prompt.")
    return generation_payload, generated_prompt


def run_attempt(
    *,
    attempt_id: int,
    pack: AnchorPack,
    client_factory: GPTClientFactory,
    config: RunConfig,
) -> AttemptResult:
    started = time.time()
    reports: list[VerificationReport] = []
    generated_prompt: str | None = None
    generation_payload: dict[str, Any] | None = None
    canonical_payload: dict[str, Any] | None = None
    try:
        print(
            f"[attempt {attempt_id}] start pack={pack.pack_id} refs={list(pack.reference_graph_ids)}",
            flush=True,
        )
        prompt_system, build_generation_user_text, scene_graph_prompt, build_canonicalization_user_text = import_prompt_builder(
            novelty_mode=config.novelty_mode
        )
        print(f"[attempt {attempt_id}] generating prompt", flush=True)
        generation_payload, generated_prompt = generate_prompt_with_retry(
            client_factory=client_factory,
            prompt_system=prompt_system,
            build_generation_user_text=build_generation_user_text,
            pack_payload=pack.to_prompt_payload(),
            novelty_mode=config.novelty_mode,
            max_output_tokens=config.generation_max_output_tokens,
        )
        print(
            f"[attempt {attempt_id}] prompt ready words={len(generated_prompt.split())}",
            flush=True,
        )
        print(f"[attempt {attempt_id}] canonicalizing prompt", flush=True)
        canonical_payload, _ = canonicalize_prompt_with_retry(
            client_factory=client_factory,
            scene_graph_prompt=scene_graph_prompt,
            build_canonicalization_user_text=build_canonicalization_user_text,
            prompt=generated_prompt,
            max_output_tokens=config.canonicalization_max_output_tokens,
        )
        print(
            f"[attempt {attempt_id}] canonical graph ready nodes={len(canonical_payload.get('nodes', []))} "
            f"edges={len(canonical_payload.get('edges', []))}",
            flush=True,
        )
        canonical_graph = canonical_graph_from_payload(graph_id=f"generated-{attempt_id}", payload=canonical_payload)
        reports = [verify_anchor(anchor, canonical_graph, generation_payload=generation_payload) for anchor in pack.anchors]
        passed = all(report.passed for report in reports)
        print(
            f"[attempt {attempt_id}] verification passed={passed} "
            f"anchors={[report.anchor_id for report in reports if report.passed]} "
            f"failed={[report.anchor_id for report in reports if not report.passed]}",
            flush=True,
        )
        return AttemptResult(
            attempt_id=attempt_id,
            pack=pack,
            generated_prompt=generated_prompt,
            generation_payload=generation_payload,
            canonicalized_graph=canonical_payload,
            verification_reports=reports,
            passed=passed,
            elapsed_seconds=time.time() - started,
        )
    except Exception as exc:
        return AttemptResult(
            attempt_id=attempt_id,
            pack=pack,
            generated_prompt=generated_prompt,
            generation_payload=generation_payload,
            canonicalized_graph=canonical_payload,
            verification_reports=reports,
            passed=False,
            error=f"{type(exc).__name__}: {exc}",
            elapsed_seconds=time.time() - started,
        )


def prepare_attempt_pack(
    *,
    attempt_id: int,
    sampler: "AnchorSampler",
    deriver: Any | None,
    config: RunConfig,
) -> AnchorPack:
    for _ in range(max(config.analogy_retry_limit, 1)):
        pack = sampler.sample_pack(attempt_id)
        if config.novelty_mode != "analogy" or deriver is None:
            return pack
        try:
            return deriver.derive_pack(pack, verification_mode=config.verification_policy)
        except RuntimeError:
            continue
    raise RuntimeError(f"Failed to prepare attempt pack for attempt {attempt_id}")


def pipeline_run(config: RunConfig) -> dict[str, Any]:
    ensure_runtime_requirements(config.scene_graph_dir)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    passed_path = config.output_dir / "passed_samples.jsonl"
    failed_path = config.output_dir / "failed_attempts.jsonl"
    schema_path = config.output_dir / "schema_summary.json"
    run_summary_path = config.output_dir / "run_summary.json"
    progress_path = config.output_dir / "resume_state.json"
    if not config.resume:
        for path in (passed_path, failed_path, run_summary_path, progress_path):
            if path.exists():
                path.unlink()

    graphs = load_scene_graphs(config.scene_graph_dir)
    corpus_summary = build_corpus_summary(graphs)
    primary_anchors, secondary_anchors, anchor_summary = extract_anchors(graphs)
    if config.exclude_human_source:
        before_primary = len(primary_anchors)
        before_secondary = len(secondary_anchors)
        primary_anchors = [anchor for anchor in primary_anchors if not anchor_has_human_source(anchor)]
        secondary_anchors = [anchor for anchor in secondary_anchors if not anchor_has_human_source(anchor)]
        anchor_summary["human_source_filter"] = {
            "enabled": True,
            "primary_before": before_primary,
            "primary_after": len(primary_anchors),
            "secondary_before": before_secondary,
            "secondary_after": len(secondary_anchors),
        }
    write_json(schema_path, {"corpus_summary": asdict(corpus_summary), "anchor_summary": anchor_summary})

    sampler = AnchorSampler(
        primary=primary_anchors,
        secondary=secondary_anchors,
        anchors_per_pack=config.anchors_per_pack,
        seed=config.seed,
    )
    deriver = None
    if config.novelty_mode == "analogy":
        from counter_real_synth.analogy import AnalogyDeriver

        deriver = AnalogyDeriver(
            primary_anchors=primary_anchors,
            seed=config.seed,
            retry_limit=config.analogy_retry_limit,
            replace_count=config.analogy_replace_count,
        )
    client_factory = GPTClientFactory(
        model_version=config.model_version,
        credential_name=config.credential_name,
        generation_max_output_tokens=config.generation_max_output_tokens,
        canonicalization_max_output_tokens=config.canonicalization_max_output_tokens,
    )
    if not client_factory.available():
        raise RuntimeError(
            f"GPT client unavailable: BASE_URL={os.environ.get('BASE_URL')!r} "
            f"API_KEY={'set' if os.environ.get('API_KEY') else 'missing'}"
        )

    resume_state = ResumeState(
        accepted_prompts=[],
        accepted_attempts=0,
        raw_passes=0,
        overflow_passes=0,
        submitted_attempts=0,
        completed_attempts=0,
        resumed=False,
    )
    if config.resume:
        resume_state = collect_resume_state(
            passed_path=passed_path,
            failed_path=failed_path,
            progress_path=progress_path,
        )
        if resume_state.resumed:
            replay_attempt_history(
                submitted_attempts=resume_state.submitted_attempts,
                sampler=sampler,
                deriver=deriver,
                config=config,
            )
            print(
                f"[resume] accepted={resume_state.accepted_attempts} completed={resume_state.completed_attempts} "
                f"submitted={resume_state.submitted_attempts}",
                flush=True,
            )
        else:
            print("[resume] no prior state found; starting fresh", flush=True)

    accepted_prompts = list(resume_state.accepted_prompts)
    accepted_attempts = resume_state.accepted_attempts
    raw_passes = resume_state.raw_passes
    overflow_passes = resume_state.overflow_passes
    submitted = resume_state.submitted_attempts
    completed = resume_state.completed_attempts
    start_time = time.time()
    futures: dict[Future[AttemptResult], int] = {}
    write_progress_state(
        progress_path,
        config=config,
        submitted_attempts=submitted,
        completed_attempts=completed,
        accepted_attempts=accepted_attempts,
        raw_passes=raw_passes,
        overflow_passes=overflow_passes,
        resumed_from_submitted=resume_state.submitted_attempts,
        resumed_from_completed=resume_state.completed_attempts,
        resumed_from_accepted=resume_state.accepted_attempts,
    )

    with ThreadPoolExecutor(max_workers=config.num_workers) as executor:
        while (
            accepted_attempts < config.target_successes
            and submitted < config.max_attempts
            and len(futures) < config.num_workers
        ):
            submitted += 1
            pack = prepare_attempt_pack(attempt_id=submitted, sampler=sampler, deriver=deriver, config=config)
            futures[executor.submit(run_attempt, attempt_id=submitted, pack=pack, client_factory=client_factory, config=config)] = submitted
            write_progress_state(
                progress_path,
                config=config,
                submitted_attempts=submitted,
                completed_attempts=completed,
                accepted_attempts=accepted_attempts,
                raw_passes=raw_passes,
                overflow_passes=overflow_passes,
                resumed_from_submitted=resume_state.submitted_attempts,
                resumed_from_completed=resume_state.completed_attempts,
                resumed_from_accepted=resume_state.accepted_attempts,
            )

        while futures:
            done, _ = wait(set(futures), return_when=FIRST_COMPLETED)
            for future in done:
                futures.pop(future, None)
                result = future.result()
                completed += 1
                if result.passed:
                    raw_passes += 1
                    if accepted_attempts < config.target_successes:
                        accepted_attempts += 1
                        accepted_prompts.append(result.generated_prompt or "")
                        append_jsonl(
                            passed_path,
                            [
                                {
                                    "sample_id": f"sample-{accepted_attempts:04d}",
                                    "attempt_id": result.attempt_id,
                                    "generated_prompt": result.generated_prompt,
                                    "canonicalized_graph": result.canonicalized_graph,
                                    "anchor_pack": asdict(result.pack),
                                    "verification_reports": [asdict(report) for report in result.verification_reports],
                                    "model_metadata": {
                                        "model_version": config.model_version,
                                        "credential_name": config.credential_name,
                                        "base_url": os.environ.get("BASE_URL"),
                                    },
                                    "elapsed_seconds": result.elapsed_seconds,
                                }
                            ],
                        )
                    else:
                        overflow_passes += 1
                else:
                    append_jsonl(failed_path, [result.to_json()])
                write_progress_state(
                    progress_path,
                    config=config,
                    submitted_attempts=submitted,
                    completed_attempts=completed,
                    accepted_attempts=accepted_attempts,
                    raw_passes=raw_passes,
                    overflow_passes=overflow_passes,
                    resumed_from_submitted=resume_state.submitted_attempts,
                    resumed_from_completed=resume_state.completed_attempts,
                    resumed_from_accepted=resume_state.accepted_attempts,
                )
                if completed % 5 == 0 or result.passed:
                    print(
                        f"[progress] submitted={submitted} completed={completed} "
                        f"accepted={accepted_attempts}/{config.target_successes} raw_passes={raw_passes} "
                        f"last_passed={result.passed} attempt={result.attempt_id} elapsed={result.elapsed_seconds:.1f}s",
                        flush=True,
                    )
                should_submit_more = (
                    accepted_attempts < config.target_successes and submitted < config.max_attempts
                )
                if should_submit_more:
                    submitted += 1
                    pack = prepare_attempt_pack(attempt_id=submitted, sampler=sampler, deriver=deriver, config=config)
                    futures[executor.submit(run_attempt, attempt_id=submitted, pack=pack, client_factory=client_factory, config=config)] = submitted
                    write_progress_state(
                        progress_path,
                        config=config,
                        submitted_attempts=submitted,
                        completed_attempts=completed,
                        accepted_attempts=accepted_attempts,
                        raw_passes=raw_passes,
                        overflow_passes=overflow_passes,
                        resumed_from_submitted=resume_state.submitted_attempts,
                        resumed_from_completed=resume_state.completed_attempts,
                        resumed_from_accepted=resume_state.accepted_attempts,
                    )
            if accepted_attempts >= config.target_successes and not futures:
                break
            if accepted_attempts >= config.target_successes and submitted >= config.max_attempts:
                break
            if accepted_attempts >= config.target_successes and all(future.done() for future in futures):
                break

        for future in list(futures):
            result = future.result()
            completed += 1
            futures.pop(future, None)
            if result.passed:
                raw_passes += 1
                overflow_passes += 1
            else:
                append_jsonl(failed_path, [result.to_json()])
            write_progress_state(
                progress_path,
                config=config,
                submitted_attempts=submitted,
                completed_attempts=completed,
                accepted_attempts=accepted_attempts,
                raw_passes=raw_passes,
                overflow_passes=overflow_passes,
                resumed_from_submitted=resume_state.submitted_attempts,
                resumed_from_completed=resume_state.completed_attempts,
                resumed_from_accepted=resume_state.accepted_attempts,
            )

    duration = time.time() - start_time
    sample_examples = accepted_prompts[:8]
    run_summary = {
        "command_defaults": {
            "scene_graph_dir": str(config.scene_graph_dir),
            "output_dir": str(config.output_dir),
            "target_successes": config.target_successes,
            "max_attempts": config.max_attempts,
            "anchors_per_pack": config.anchors_per_pack,
            "model_version": config.model_version,
            "credential_name": config.credential_name,
            "num_workers": config.num_workers,
            "seed": config.seed,
            "novelty_mode": config.novelty_mode,
            "verification_policy": config.verification_policy,
            "analogy_retry_limit": config.analogy_retry_limit,
            "analogy_replace_count": config.analogy_replace_count,
            "resume": config.resume,
        },
        "resume": {
            "enabled": config.resume,
            "resumed": resume_state.resumed,
            "resumed_from_submitted_attempts": resume_state.submitted_attempts,
            "resumed_from_completed_attempts": resume_state.completed_attempts,
            "resumed_from_accepted_passes": resume_state.accepted_attempts,
        },
        "anchor_count_policy": {
            "max_anchors_per_pack": max(1, min(3, config.anchors_per_pack)),
            "distribution": [
                {"anchor_count": count, "weight": weight}
                for count, weight in anchor_count_distribution(config.anchors_per_pack)
            ],
        },
        "corpus_summary": asdict(corpus_summary),
        "anchor_summary": anchor_summary,
        "run_stats": {
            "submitted_attempts": submitted,
            "completed_attempts": completed,
            "accepted_passes": accepted_attempts,
            "raw_passes": raw_passes,
            "overflow_passes": overflow_passes,
            "failed_attempts": completed - raw_passes,
            "duration_seconds": duration,
        },
        "created_files": [
            str(schema_path),
            str(passed_path),
            str(failed_path),
            str(progress_path),
            str(run_summary_path),
        ],
        "sample_prompts": sample_examples,
    }
    write_json(run_summary_path, run_summary)
    print(json.dumps(run_summary["run_stats"], ensure_ascii=False, indent=2), flush=True)
    print("Sample passed prompts:", flush=True)
    for prompt in sample_examples:
        print(f"- {prompt}", flush=True)
    return run_summary
