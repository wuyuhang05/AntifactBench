from __future__ import annotations

import random
from dataclasses import replace
from typing import Any, Sequence

from counter_real_synth.pipeline import (
    AnchorPredicate,
    clean_sentence,
    edge_relation_options,
    keyword_hints_for_kind,
    text_tokens,
)

SUPPORTED_DERIVED_KINDS = {
    "replacement_swap",
    "material_swap",
    "embedded_feature",
    "transform_morph",
    "content_swap_inside",
    "attachment_connection",
    "comparative_scale",
    "structural_impossibility",
    "fusion_hybrid",
}

GENERIC_CONTEXT_TOKENS = {
    "plain",
    "simple",
    "neutral",
    "ordinary",
    "realistic",
    "studio",
    "setting",
    "background",
    "scene",
    "light",
    "gray",
    "white",
    "close",
    "up",
    "photo",
}

DERIVED_TEXT_TEMPLATES = {
    "replacement_swap": "{host} is replaced by {target}",
    "material_swap": "{host} is made of {target}",
    "embedded_feature": "{target} is embedded in {host}",
    "transform_morph": "{host} transforms into {target}",
    "content_swap_inside": "the inside of {host} is {target}",
    "attachment_connection": "{target} is directly attached to {host}",
    "comparative_scale": "{host} is much bigger than {target}",
    "structural_impossibility": "{host} has a {target} configuration",
    "fusion_hybrid": "{host} is fused with {target}",
}

RELATION_BY_KIND = {
    "replacement_swap": "relationship_edge",
    "material_swap": "relationship_edge",
    "embedded_feature": "relationship_edge",
    "transform_morph": "relationship_edge",
    "content_swap_inside": "relationship_edge",
    "attachment_connection": "relationship_edge",
    "comparative_scale": "relationship_edge",
    "structural_impossibility": "has_struct",
    "fusion_hybrid": "relationship_edge",
}


def normalize_context_fragment(text: str) -> str:
    tokens = [token for token in text_tokens(text) if token not in GENERIC_CONTEXT_TOKENS]
    if not tokens:
        tokens = list(text_tokens(text))
    return " ".join(tokens[:8])


def build_novelty_key(anchor_kind: str, host_context: str, target_context: str | None) -> str:
    host_key = normalize_context_fragment(host_context)
    target_key = normalize_context_fragment(target_context or "")
    return f"{anchor_kind}|{host_key}|{target_key}"


def build_coverage_keywords(
    *,
    anchor_kind: str,
    host_context: str,
    target_context: str | None,
    anchor_text: str,
    qualifiers: Sequence[str],
) -> tuple[str, ...]:
    keywords = set(keyword_hints_for_kind(anchor_kind))
    keywords.update(text_tokens(host_context))
    keywords.update(text_tokens(target_context or ""))
    keywords.update(text_tokens(anchor_text))
    for qualifier in qualifiers:
        keywords.update(text_tokens(qualifier))
    keywords = {token for token in keywords if token not in GENERIC_CONTEXT_TOKENS}
    return tuple(sorted(keywords))


def _derived_target_context(donor_anchor: Any) -> str:
    return clean_sentence(donor_anchor.target_context_label or donor_anchor.anchor_text or donor_anchor.host_context_label)


def _derived_target_label(donor_anchor: Any, target_context: str) -> str:
    return clean_sentence(donor_anchor.target_label or target_context)


def _build_predicates(*, base_anchor: Any, derived_kind: str, target_label: str) -> tuple[AnchorPredicate, ...]:
    relation = RELATION_BY_KIND[derived_kind]
    predicate_type = "edge"
    if relation == "has_attribute":
        predicate_type = "host_has_attribute"
    elif relation == "has_struct":
        predicate_type = "host_has_struct"
    predicate = AnchorPredicate(
        predicate_type=predicate_type,
        source_label=base_anchor.host_label,
        relation=relation,
        relation_options=edge_relation_options(derived_kind, relation),
        target_label=target_label,
        polarity=base_anchor.polarity,
        description_keywords=keyword_hints_for_kind(derived_kind),
    )
    return (predicate,)


def build_derived_anchor(base_anchor: Any, donor_anchor: Any, *, verification_mode: str) -> Any | None:
    derived_kind = donor_anchor.anchor_kind
    if derived_kind not in SUPPORTED_DERIVED_KINDS:
        return None
    target_context = _derived_target_context(donor_anchor)
    if not target_context:
        return None
    target_label = _derived_target_label(donor_anchor, target_context)
    template = DERIVED_TEXT_TEMPLATES.get(derived_kind)
    if not template:
        return None
    anchor_text = clean_sentence(template.format(host=base_anchor.host_context_label, target=target_context))
    novelty_key = build_novelty_key(derived_kind, base_anchor.host_context_label, target_context)
    qualifiers = tuple(dict.fromkeys((*base_anchor.qualifiers[:1], *donor_anchor.qualifiers[:2])))
    coverage_keywords = build_coverage_keywords(
        anchor_kind=derived_kind,
        host_context=base_anchor.host_context_label,
        target_context=target_context,
        anchor_text=anchor_text,
        qualifiers=qualifiers,
    )
    return replace(
        base_anchor,
        anchor_id=f"{base_anchor.anchor_id}-derived",
        anchor_kind=derived_kind,
        host_label=base_anchor.host_label,
        host_context_label=base_anchor.host_context_label,
        target_label=target_label,
        target_context_label=target_context,
        qualifiers=qualifiers,
        compatibility_tags=(
            f"kind:{derived_kind}",
            f"host:{clean_sentence(base_anchor.host_context_label).lower()}",
            f"polarity:{base_anchor.polarity}",
            "origin:derived",
        ),
        required_predicates=_build_predicates(base_anchor=base_anchor, derived_kind=derived_kind, target_label=target_label),
        anchor_text=anchor_text,
        source_caption="",
        sampling_weight=max(base_anchor.sampling_weight, donor_anchor.sampling_weight),
        anchor_origin="derived",
        verification_mode=verification_mode,
        base_anchor_id=base_anchor.anchor_id,
        donor_anchor_id=donor_anchor.anchor_id,
        novelty_key=novelty_key,
        coverage_keywords=coverage_keywords,
    )


class AnalogyDeriver:
    def __init__(
        self,
        *,
        primary_anchors: Sequence[Any],
        seed: int,
        retry_limit: int = 3,
        replace_count: int = 1,
    ) -> None:
        self.retry_limit = max(1, int(retry_limit))
        self.replace_count = max(0, int(replace_count))
        self.rng = random.Random(seed)
        self.donor_pool = [
            anchor
            for anchor in primary_anchors
            if anchor.primary and anchor.anchor_kind in SUPPORTED_DERIVED_KINDS and anchor.target_context_label
        ]
        self.seen_novelty_keys = {
            build_novelty_key(anchor.anchor_kind, anchor.host_context_label, anchor.target_context_label)
            for anchor in self.donor_pool
        }

    def _donor_candidates(self, *, base_anchor: Any, pack: Any) -> list[Any]:
        pack_anchor_ids = {anchor.anchor_id for anchor in pack.anchors}
        base_host = clean_sentence(base_anchor.host_context_label).lower()
        return [
            donor
            for donor in self.donor_pool
            if donor.anchor_id not in pack_anchor_ids
            and donor.source_graph_id != base_anchor.source_graph_id
            and clean_sentence(donor.host_context_label).lower() != base_host
        ]

    def derive_pack(self, pack: Any, *, verification_mode: str = "soft") -> Any:
        if self.replace_count <= 0 or not self.donor_pool:
            return pack
        primary_anchors = [anchor for anchor in pack.anchors if anchor.primary]
        if not primary_anchors:
            return pack
        base_anchor = self.rng.choice(primary_anchors)
        candidates = self._donor_candidates(base_anchor=base_anchor, pack=pack)
        if not candidates:
            raise RuntimeError(f"Failed to derive a novel anchor for pack {pack.pack_id}")
        self.rng.shuffle(candidates)
        attempts = 0
        while candidates and attempts < self.retry_limit:
            donor_anchor = candidates.pop()
            attempts += 1
            derived_anchor = build_derived_anchor(base_anchor, donor_anchor, verification_mode=verification_mode)
            if derived_anchor is None:
                continue
            if derived_anchor.novelty_key in self.seen_novelty_keys:
                continue
            self.seen_novelty_keys.add(derived_anchor.novelty_key)
            new_anchors = tuple(
                derived_anchor if anchor.anchor_id == base_anchor.anchor_id else anchor for anchor in pack.anchors
            )
            primary_anchor_ids = tuple(anchor.anchor_id for anchor in new_anchors if anchor.primary)
            secondary_anchor_ids = tuple(anchor.anchor_id for anchor in new_anchors if not anchor.primary)
            generation_brief = " | ".join(f"{anchor.anchor_id}: {anchor.anchor_text}" for anchor in new_anchors)
            return replace(
                pack,
                reference_graph_ids=tuple(anchor.source_graph_id for anchor in new_anchors),
                anchors=new_anchors,
                primary_anchor_ids=primary_anchor_ids,
                secondary_anchor_ids=secondary_anchor_ids,
                generation_brief=generation_brief,
            )
        raise RuntimeError(f"Failed to derive a novel anchor for pack {pack.pack_id}")
