# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Citation data model, catalog discovery, and formatting utilities."""

import logging
import textwrap
from collections.abc import Mapping
from dataclasses import Field, dataclass, fields, is_dataclass
from importlib.metadata import entry_points
from typing import Any

from pydantic.fields import FieldInfo

logger = logging.getLogger(__name__)

ENTRY_POINT_GROUP = "jaqmc.citations"


@dataclass(frozen=True)
class Citation:
    """Metadata and BibTeX entry for a scientific paper.

    ``bibtex`` is automatically dedented and stripped on construction.

    Args:
        key: Canonical BibTeX key in lowercase ``snake_case`` following
            ``<firstauthor>_<topic>_<year>`` (for example ``ren_jaqmc_2023``).
        title: Paper title in plain-text sentence case (preserving proper
            nouns and acronyms), shown by ``jaqmc cite --list``.
        bibtex: Full BibTeX entry using standard bibliographic fields only
            (omitting reference-manager metadata such as ``langid``,
            ``copyright``, ``shorttitle``, ``bibsource``, and ``biburl``).
            Titles use Title Case with single braces ``{...}`` only around
            proper nouns, acronyms, or LaTeX accents rather than ``{{...}}``.
    """

    key: str
    title: str
    bibtex: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "bibtex", textwrap.dedent(self.bibtex).strip())


def load_citations() -> dict[str, Citation]:
    """Load core and entry-point citations into a catalog.

    Broken entry points are skipped with a warning so faulty third-party
    plugins never block workflows or CLI export.

    Returns:
        Mapping from canonical BibTeX key to :class:`Citation` in registration
        order.
    """
    from jaqmc import citations as core

    catalog = {c.key: c for c in vars(core).values() if isinstance(c, Citation)}
    for ep in entry_points(group=ENTRY_POINT_GROUP):
        try:
            for obj in vars(ep.load()).values():
                if not isinstance(obj, Citation):
                    continue
                if (existing := catalog.get(obj.key)) is not None:
                    if existing != obj:
                        logger.warning(
                            "Duplicate citation key %r; keeping existing entry", obj.key
                        )
                    continue
                catalog[obj.key] = obj
        except Exception as exc:
            logger.warning(
                "Failed to load %s entry point %r: %s", ENTRY_POINT_GROUP, ep.name, exc
            )
    return catalog


def _field_key(field: Field[Any]) -> str | None:
    if field.metadata.get("exclude"):
        return None
    if isinstance(field.default, FieldInfo):
        if field.default.exclude:
            return None
        return field.default.serialization_alias or field.default.alias or field.name
    return field.name


def collect_citations(
    root: Any, *, root_path: str = "workflow"
) -> dict[Citation, set[str]]:
    """Discover citations declared across a resolved object tree.

    Args:
        root: Root object (typically a resolved :class:`~jaqmc.workflow.Workflow`).
        root_path: Display path used for citations declared on ``root`` itself.

    Returns:
        Mapping from each discovered :class:`Citation` to the set of dotted
        config paths where it was found.
    """
    collected: dict[Citation, set[str]] = {}
    stack: list[tuple[Any, str]] = [(root, "")]
    while stack:
        obj, path = stack.pop()
        if obj is None or isinstance(obj, type):
            continue
        if getattr(type(obj), "citations", None) is not None:
            for citation in obj.citations:
                if isinstance(citation, Citation):
                    collected.setdefault(citation, set()).add(path or root_path)
        prefix = f"{path}." if path else ""
        if isinstance(obj, Mapping):
            stack.extend((v, f"{prefix}{k}") for k, v in obj.items())
        elif is_dataclass(obj):
            stack.extend(
                (getattr(obj, f.name), f"{prefix}{key}")
                for f in fields(obj)
                if (key := _field_key(f)) is not None
            )
        elif isinstance(obj, list | tuple):
            stack.extend((v, f"{path}[{i}]") for i, v in enumerate(obj))
    return collected


def format_citation_summary(collected: Mapping[Citation, set[str]]) -> str:
    """Format discovered citations with their config paths and CLI export command.

    Args:
        collected: Mapping from :class:`Citation` to the set of config paths.

    Returns:
        Multi-line human-readable summary, or an empty string if ``collected``
        is empty.
    """
    if not collected:
        return ""
    catalog = load_citations()
    order = {key: idx for idx, key in enumerate(catalog)}
    ordered = sorted(
        collected,
        key=lambda c: (order.get(c.key, len(order)), c.key),
    )
    width = max(len(c.key) for c in ordered)
    lines = ["Citations for this configuration:"]
    for citation in ordered:
        paths = ", ".join(sorted(collected[citation]))
        lines.append(f"  {citation.key:<{width}}  ({paths})")
    keys = " ".join(c.key for c in ordered)
    lines.append(f"Export BibTeX: jaqmc cite {keys}")
    return "\n".join(lines)
