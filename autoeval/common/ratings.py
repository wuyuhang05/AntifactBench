from __future__ import annotations

from typing import Any


CANONICAL_RATINGS = (4, 3, 2, 1)
UNJUDGEABLE_RATING = 0
UNJUDGEABLE_LABEL = "UNJUDGEABLE"

RATING_TO_LEGACY_LABEL = {
    4: "EXACT",
    3: "SLIGHT_DEVIATION",
    2: "CLEAR_DEVIATION",
    1: "MISSING_OR_OPPOSITE",
    0: UNJUDGEABLE_LABEL,
}

LEGACY_LABEL_TO_RATING = {label: rating for rating, label in RATING_TO_LEGACY_LABEL.items()}
PREDICTABLE_RATINGS = set(CANONICAL_RATINGS)
PREDICTABLE_LEGACY_LABELS = {RATING_TO_LEGACY_LABEL[rating] for rating in CANONICAL_RATINGS}


def normalize_rating(value: Any, *, allow_unjudgeable: bool = True) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if value in PREDICTABLE_RATINGS:
            return value
        if allow_unjudgeable and value == UNJUDGEABLE_RATING:
            return value
        return None
    if isinstance(value, float):
        if not value.is_integer():
            return None
        return normalize_rating(int(value), allow_unjudgeable=allow_unjudgeable)

    text = str(value).strip().upper()
    if not text:
        return None
    if text in LEGACY_LABEL_TO_RATING:
        rating = LEGACY_LABEL_TO_RATING[text]
        if rating == UNJUDGEABLE_RATING and not allow_unjudgeable:
            return None
        return rating
    try:
        numeric = int(text)
    except ValueError:
        return None
    return normalize_rating(numeric, allow_unjudgeable=allow_unjudgeable)


def normalize_legacy_label(value: Any, *, allow_unjudgeable: bool = True) -> str | None:
    rating = normalize_rating(value, allow_unjudgeable=allow_unjudgeable)
    if rating is None:
        return None
    return RATING_TO_LEGACY_LABEL.get(rating)


def rating_to_legacy_label(value: Any, *, allow_unjudgeable: bool = True) -> str | None:
    return normalize_legacy_label(value, allow_unjudgeable=allow_unjudgeable)


def legacy_label_to_rating(value: Any, *, allow_unjudgeable: bool = True) -> int | None:
    return normalize_rating(value, allow_unjudgeable=allow_unjudgeable)


def rating_display(value: Any) -> str | None:
    rating = normalize_rating(value)
    if rating is None:
        return None
    if rating == UNJUDGEABLE_RATING:
        return UNJUDGEABLE_LABEL
    return str(rating)

