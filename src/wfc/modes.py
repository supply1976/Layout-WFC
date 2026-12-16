"""Registered input preparation, compatibility rules, and output adapters."""

from dataclasses import dataclass
from typing import Callable

from .applications.squish import SquishOutputAdapter, SquishWildcardRule, extract_squish_png
from .compatibility import OverlapRule
from .outputs import PixelOutputAdapter
from .sources import extract_png


@dataclass(frozen=True)
class RuleSpec:
    extract: Callable
    rule_factory: Callable
    output_factory: Callable
    encoding: str


RULES = {
    "overlap": RuleSpec(extract_png, OverlapRule, PixelOutputAdapter, "pixels"),
    "squish-wildcard": RuleSpec(
        extract_squish_png, SquishWildcardRule, SquishOutputAdapter, "squish-geometry",
    ),
}


def get_rule_spec(name):
    try:
        return RULES[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"unknown rule {name!r}; choose {', '.join(RULES)}") from exc


def output_for(library, rule_name):
    spec = get_rule_spec(rule_name)
    encoding = library.metadata.get("encoding")
    if encoding is not None and encoding != spec.encoding:
        raise ValueError(f"rule {rule_name!r} does not match encoding {encoding!r}")
    return spec.output_factory()
