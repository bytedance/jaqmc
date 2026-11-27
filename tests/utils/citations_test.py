# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import logging
import re
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import pytest
from click.testing import CliRunner

from jaqmc import citations
from jaqmc.app.cli import cli
from jaqmc.app.molecule import MoleculeTrainWorkflow
from jaqmc.utils import citations as citation_utils


class _FakeEntryPoint:
    def __init__(self, name: str, loader: Any) -> None:
        self.name = name
        self._loader = loader

    def load(self) -> Any:
        return self._loader()


# ---------------------------------------------------------------------------
# Catalog integrity & entry-point loading
# ---------------------------------------------------------------------------


def test_core_catalog_integrity() -> None:
    catalog = citation_utils.load_citations()
    assert catalog

    for key, c in catalog.items():
        assert c.key == key
        assert c.key and c.title and c.bibtex
        first_line = c.bibtex.splitlines()[0]
        assert re.fullmatch(rf"@[a-z]+\{{{re.escape(c.key)},", first_line), (
            f"BibTeX header {first_line!r} does not match key {c.key!r}"
        )


def test_citation_dedents_bibtex_without_global_side_effects() -> None:
    indented = citation_utils.Citation(
        key="doe_test_2026",
        title="Test",
        bibtex="""
            @article{doe_test_2026,
              title = {Test},
            }
        """,
    )
    assert indented.bibtex == "@article{doe_test_2026,\n  title = {Test},\n}"
    assert "doe_test_2026" not in citation_utils.load_citations()


def test_load_citations_discovers_contrib_and_warns_on_errors(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    contrib_mod = ModuleType("fake_contrib_citations")
    setattr(
        contrib_mod,
        "extra",
        citation_utils.Citation(
            key="doe_extra_2026",
            title="Extra Method",
            bibtex="@article{doe_extra_2026,\n  title = {Extra Method},\n}",
        ),
    )
    setattr(
        contrib_mod,
        "conflict",
        citation_utils.Citation(
            key=citations.jaqmc.key,
            title="Conflicting Entry",
            bibtex="@article{ren_jaqmc_2023,\n  title = {Conflict},\n}",
        ),
    )

    def _broken_loader() -> Any:
        raise ImportError("missing dep")

    fake_eps = [
        _FakeEntryPoint("good", lambda: contrib_mod),
        _FakeEntryPoint("broken", _broken_loader),
    ]
    monkeypatch.setattr(citation_utils, "entry_points", lambda *, group: fake_eps)

    with caplog.at_level(logging.WARNING, logger=citation_utils.__name__):
        catalog = citation_utils.load_citations()

    assert catalog["doe_extra_2026"].title == "Extra Method"
    assert catalog[citations.jaqmc.key] == citations.jaqmc
    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "broken" in messages
    assert "Duplicate citation key" in messages


# ---------------------------------------------------------------------------
# Collection & formatting
# ---------------------------------------------------------------------------


def test_collect_citations_traverses_containers_and_shared_instances() -> None:
    @dataclass
    class Leaf:
        cite: citations.Citation

        @property
        def citations(self) -> set[citations.Citation]:
            return {self.cite}

    @dataclass
    class Root:
        shared_a: Any = None
        shared_b: Any = None
        mapping: dict[str, Any] | None = None
        items: list[Any] | None = None
        cls_ref: Any = None

        @property
        def citations(self) -> set[citations.Citation]:
            return {citations.jaqmc}

    shared = Leaf(citations.ferminet)
    root = Root(
        shared_a=shared,
        shared_b=shared,
        mapping={"sub": Leaf(citations.fwdlap)},
        items=[None, Leaf(citations.psiformer)],
        cls_ref=Leaf,
    )

    collected = citation_utils.collect_citations(root)
    assert collected == {
        citations.jaqmc: {"workflow"},
        citations.ferminet: {"shared_a", "shared_b"},
        citations.fwdlap: {"mapping.sub"},
        citations.psiformer: {"items[1]"},
    }


def test_collect_citations_from_workflow() -> None:
    wf = MoleculeTrainWorkflow.from_config({})
    collected = citation_utils.collect_citations(wf)
    assert collected[citations.jaqmc] == {"workflow"}
    assert len(collected) > 1


def test_format_citation_summary() -> None:
    assert citation_utils.format_citation_summary({}) == ""

    custom = citation_utils.Citation(
        key="zzz_custom_2026",
        title="Custom",
        bibtex="@misc{zzz_custom_2026,}",
    )
    summary = citation_utils.format_citation_summary(
        {
            custom: {"custom"},
            citations.fwdlap: {"wf", "estimators.energy.kinetic"},
            citations.jaqmc: {"workflow"},
        }
    )

    pos_jaqmc = summary.index(citations.jaqmc.key)
    pos_fwdlap = summary.index(citations.fwdlap.key)
    pos_custom = summary.index(custom.key)
    assert pos_jaqmc < pos_fwdlap < pos_custom
    assert "(estimators.energy.kinetic, wf)" in summary
    assert (
        f"jaqmc cite {citations.jaqmc.key} {citations.fwdlap.key} {custom.key}"
        in summary
    )


# ---------------------------------------------------------------------------
# CLI: jaqmc cite
# ---------------------------------------------------------------------------


def test_cli_cite_keys_dedup_and_order() -> None:
    runner = CliRunner()
    result = runner.invoke(
        cli, ["cite", "pfau_ferminet_2020", "ren_jaqmc_2023", "pfau_ferminet_2020"]
    )
    assert result.exit_code == 0, result.output
    # Catalog order puts ren_jaqmc_2023 before pfau_ferminet_2020, deduplicated.
    pos_jaqmc = result.output.index("@article{ren_jaqmc_2023,")
    pos_ferminet = result.output.index("@article{pfau_ferminet_2020,")
    assert pos_jaqmc < pos_ferminet
    assert result.output.count("@article{pfau_ferminet_2020,") == 1


def test_cli_cite_unknown_key() -> None:
    runner = CliRunner()
    result = runner.invoke(cli, ["cite", "nonexistent_2099"])
    assert result.exit_code != 0
    assert "nonexistent_2099" in result.output


def test_cli_cite_list_and_all() -> None:
    runner = CliRunner()
    res_list = runner.invoke(cli, ["cite", "--list"])
    assert res_list.exit_code == 0
    assert "ren_jaqmc_2023" in res_list.output
    assert "@article" not in res_list.output

    res_all = runner.invoke(cli, ["cite", "--all"])
    assert res_all.exit_code == 0
    assert "@article{ren_jaqmc_2023," in res_all.output
    assert "@article{qian_deephall_2025," in res_all.output


@pytest.mark.parametrize(
    "args",
    [
        ["cite"],
        ["cite", "--list", "--all"],
        ["cite", "--list", "ren_jaqmc_2023"],
        ["cite", "--all", "ren_jaqmc_2023"],
    ],
)
def test_cli_cite_invalid_flag_combinations(args: list[str]) -> None:
    runner = CliRunner()
    result = runner.invoke(cli, args)
    assert result.exit_code != 0
