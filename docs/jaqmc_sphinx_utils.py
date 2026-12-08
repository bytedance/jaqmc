# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Picklable typehints formatter for sphinx-autodoc-typehints."""

import importlib
from typing import TypeAliasType, TypeVar, get_args, get_origin

import jax.typing
import optax
from sphinx_autodoc_typehints import format_annotation

_NAMED_ALIASES: tuple[tuple[object, str], ...] = (
    (optax.ScalarOrSchedule, ":py:obj:`optax.ScalarOrSchedule`"),
    (
        optax.ScalarOrSchedule | None,
        ":py:obj:`optax.ScalarOrSchedule` | :py:obj:`None`",
    ),
    (jax.typing.DTypeLike, ":py:obj:`~jax.typing.DTypeLike`"),
    (jax.typing.DTypeLike | None, ":py:obj:`~jax.typing.DTypeLike` | :py:obj:`None`"),
    (jax.typing.ArrayLike, ":py:obj:`~jax.typing.ArrayLike`"),
    (jax.typing.ArrayLike | None, ":py:obj:`~jax.typing.ArrayLike` | :py:obj:`None`"),
)


def _public_type_alias_ref(alias: TypeAliasType) -> str:
    """Return the shortest public ``~module.name`` target for a ``TypeAliasType``."""
    mod_name = getattr(alias, "__module__", None)
    name = alias.__name__
    if not mod_name:
        return f":py:obj:`{name}`"

    candidates = [mod_name]
    cur = mod_name
    while "." in cur:
        cur = cur.rsplit(".", 1)[0]
        candidates.append(cur)

    best = mod_name
    for candidate in reversed(candidates):
        try:
            mod = importlib.import_module(candidate)
        except ImportError:
            continue
        if getattr(mod, name, None) is alias:
            best = candidate
            break
    return f":py:obj:`~{best}.{name}`"


class TypehintsFormatter:
    """Picklable callable so Sphinx can cache the config value."""

    def __call__(self, annotation, *args):
        for target, rendered in _NAMED_ALIASES:
            if annotation == target:
                return rendered
        if isinstance(annotation, TypeVar) and annotation.__bound__ is not None:
            return format_annotation(annotation.__bound__, *args)
        if isinstance(annotation, TypeAliasType):
            return _public_type_alias_ref(annotation)
        origin = get_origin(annotation)
        if isinstance(origin, TypeAliasType):
            formatted_origin = _public_type_alias_ref(origin)
            type_args = get_args(annotation)
            if not type_args:
                return formatted_origin
            formatted_args = ", ".join(
                format_annotation(arg, *args) for arg in type_args
            )
            return f"{formatted_origin}\\ \\[{formatted_args}]"
        return None

    def __reduce__(self):
        return (TypehintsFormatter, ())

    def __eq__(self, other):
        return isinstance(other, TypehintsFormatter)

    def __hash__(self):
        return hash(TypehintsFormatter)
