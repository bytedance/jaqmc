# Copyright (c) 2025-2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import datetime as dt
import importlib
import inspect
import os
import sys
import warnings
from importlib.metadata import version as get_version
from pathlib import Path

from docutils import nodes
from docutils.utils import get_source_line
from sphinx.application import Sphinx
from sphinx.deprecation import RemovedInSphinx10Warning
from sphinx.util import logging as sphinx_logging
from sphinx.util.docutils import SphinxDirective, SphinxRole

sys.path.insert(0, os.path.abspath("."))
from config_reference import setup as config_reference_setup
from jaqmc_sphinx_utils import TypehintsFormatter

logger = sphinx_logging.getLogger(__name__)

warnings.filterwarnings("ignore", category=RemovedInSphinx10Warning)

project = "JaQMC"
copyright = f"2025–{dt.datetime.now().year}, ByteDance Seed"
author = "ByteDance Seed"
release = get_version("jaqmc")

# -- General configuration ---------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#general-configuration

extensions = [
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autodoc",
    "protocol_autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.linkcode",
    "myst_nb",
    "mathjax_in_paragraph",
    "sphinx_design",
    "sphinx_autodoc_typehints",
    "sphinx_copybutton",
    "sphinx_collections",
]
if os.environ.get("READTHEDOCS"):
    extensions.extend(
        [
            "notfound.extension",  # Require absolute URL available in RTD environments
            "sphinx_llm.txt",  # llms.txt generation is slow. Enabled only in production
        ]
    )
if os.environ.get("GITHUB_WORKFLOW"):
    extensions.append("sphinx_reredirects")
    redirects = {"*": "https://jaqmc.readthedocs.io/latest/$source.html"}

templates_path = ["_templates"]
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    ".jupyter_cache",
    "jupyter_execute",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTRIB_ROOT = REPO_ROOT / "contrib"
collections_target = "contrib/packages"
collections = {}
for docs_dir in sorted(CONTRIB_ROOT.glob("*/docs")):
    package_name = docs_dir.parent.name
    collections[f"contrib_{package_name}"] = {
        "driver": "copy_folder",
        "source": str(docs_dir),
        "target": package_name,
    }


# -- Options for HTML output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-html-output

html_copy_source = False
html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_favicon = "_static/jaqmc-light.svg"
html_css_files = ["custom.css"]
html_search_scorer = os.path.join(
    os.path.dirname(__file__), "_static", "search-scorer.js"
)
html_logo = "_static/jaqmc-light-large.svg"
html_baseurl = "https://jaqmc.readthedocs.io/latest/"
html_theme_options = {
    "repository_url": "https://github.com/bytedance/jaqmc",
    "use_source_button": True,
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_download_button": False,
    "use_edit_page_button": True,
    "use_issues_button": True,
    "search_as_you_type": True,
    "navbar_persistent": [],
}

# -- Options for LaTeX output -------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#options-for-latex-output

latex_engine = "xelatex"
latex_logo = "_static/jaqmc-light-large.pdf"

# -- Extensions configurations ------------------------------------------------

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "upath": ("https://universal-pathlib.readthedocs.io/en/latest/", None),
    "pyscf": ("https://pyscf.org/", None),
    "optax": ("https://optax.readthedocs.io/en/latest/", None),
    "jax": ("https://docs.jax.dev/en/latest/", None),
    "flax": ("https://flax-linen.readthedocs.io/en/latest/", None),
}
intersphinx_timeout = 10

myst_enable_extensions = ["colon_fence", "dollarmath", "fieldlist"]
myst_heading_anchors = 4
myst_dmath_allow_space = False
myst_dmath_double_inline = True
napoleon_custom_sections = [("Type Parameters", "params_style")]
nitpick_ignore = [
    ("py:class", "DataT"),
    ("py:class", "OutputT"),
]


def _resolve_source_file(module_name: str, fullname: str) -> Path | None:
    try:
        obj = importlib.import_module(module_name)
    except Exception:
        return None
    chain = [obj]
    for part in fullname.split("."):
        if not part:
            continue
        obj = getattr(obj, part, None)
        if obj is None:
            break
        chain.append(obj)
    for candidate in reversed(chain):
        try:
            target = inspect.unwrap(candidate) if callable(candidate) else candidate
            source_file = inspect.getsourcefile(target)
        except (TypeError, ValueError):
            source_file = None
        if source_file is not None:
            path = Path(source_file).resolve()
            if path.is_file():
                return path
    return None


def _resolve_app_target(target: str) -> tuple[str, str] | None:
    """Resolve a ``jaqmc.app.*`` target if the module or attribute exists.

    Returns:
        ``(module, fullname)`` when the module or attribute exists, else ``None``.
    """
    try:
        importlib.import_module(target)
        return target, ""
    except Exception:
        pass
    parts = target.split(".")
    for idx in range(len(parts) - 1, 0, -1):
        module_name = ".".join(parts[:idx])
        try:
            obj: object | None = importlib.import_module(module_name)
        except Exception:
            continue
        for attr in parts[idx:]:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            return module_name, ".".join(parts[idx:])
    return None


def linkcode_resolve(domain: str, info):
    if domain != "py" or not info["module"]:
        return None
    module_name = info["module"]
    source_path = _resolve_source_file(module_name, info.get("fullname", ""))
    if source_path is not None and source_path.is_relative_to(REPO_ROOT):
        rel = source_path.relative_to(REPO_ROOT).as_posix()
        return f"https://github.com/bytedance/jaqmc/blob/main/{rel}"

    filename = module_name.replace(".", "/")
    pkg_init = REPO_ROOT / "src" / filename / "__init__.py"
    fallback = pkg_init if pkg_init.is_file() else REPO_ROOT / "src" / f"{filename}.py"
    if not fallback.is_file():
        logger.warning(
            "linkcode target not found in repository for %s.%s",
            module_name,
            info.get("fullname", ""),
        )
        return None
    rel = fallback.relative_to(REPO_ROOT).as_posix()
    return f"https://github.com/bytedance/jaqmc/blob/main/{rel}"


def _link_missing_app_ref(app: Sphinx, env, node, contnode):
    target = node.get("reftarget", "")
    if node.get("refdomain") != "py" or not target.startswith("jaqmc.app."):
        return None
    resolved = _resolve_app_target(target)
    if resolved is None:
        return None
    module_name, fullname = resolved
    url = linkcode_resolve("py", {"module": module_name, "fullname": fullname})
    return (
        nodes.reference("", "", contnode, internal=False, refuri=url) if url else None
    )


def _warn_missing_authored_py_ref(app: Sphinx, env, node, contnode):
    """Warn on unresolved Python xrefs written in docs or docstrings.

    Skips synthetic nodes without a source location (such as type annotations
    injected by ``sphinx-autodoc-typehints``) so internal signature types and
    upstream private typing unions do not require global ``nitpicky``.
    """
    if node.get("refdomain") != "py":
        return None
    source, _ = get_source_line(node)
    if not source:
        return None
    reftype = f"py:{node.get('reftype', '')}"
    target = node.get("reftarget", "")
    if (reftype, target) in app.config.nitpick_ignore:
        return None
    node["refwarn"] = True
    return None


typehints_defaults = "comma"
always_use_bars_union = True
typehints_formatter = TypehintsFormatter()

nb_execution_mode = "cache"
nb_execution_in_temp = True
nb_execution_timeout = 360

llms_txt_suffix_mode = "replace"


def _remap_contrib_source_buttons(
    app: Sphinx, pagename: str, templatename, context, doctree
) -> None:
    """Point collected-page source buttons to package-owned documentation."""
    prefix = "contrib/packages/"
    if not pagename.startswith(prefix):
        return

    package_name, _, relative_docname = pagename.removeprefix(prefix).partition("/")
    source_suffix = context.get("page_source_suffix", "")
    generated_path = f"/docs/{pagename}{source_suffix}"
    source_path = f"/contrib/{package_name}/docs/{relative_docname}{source_suffix}"

    def remap(button):
        if button.get("label") in {"source-file-button", "source-edit-button"}:
            button["url"] = button["url"].replace(generated_path, source_path)
        for child in button.get("buttons", []):
            remap(child)

    for button in context["header_buttons"]:
        remap(button)


class GitHubSourceRole(SphinxRole):
    """Inline role that links a source path to its GitHub location.

    Usage in MyST: ``{ghsrc}`src/jaqmc/app/hydrogen_atom.py` ``

    Renders as ``<a href="https://github.com/..."><code>path</code></a>``.
    """

    base_url = "https://github.com/bytedance/jaqmc/blob/main/"

    def run(self):
        rel_path = self.text.split("#", 1)[0]
        if not (REPO_ROOT / rel_path).exists():
            msg = self.inliner.reporter.warning(
                f"ghsrc target not found in repository: {self.text}",
                line=self.lineno,
            )
            return [nodes.literal("", self.text)], [msg]
        url = self.base_url + self.text
        code_node = nodes.literal("", self.text)
        ref_node = nodes.reference("", "", code_node, refuri=url)
        return [ref_node], []


class BibtexDirective(SphinxDirective):
    """Render one or more BibTeX entries from :mod:`jaqmc.citations`.

    Usage in MyST::

        ```{bibtex} ren_jaqmc_2023
        ```
    """

    required_arguments = 1
    final_argument_whitespace = True

    def run(self) -> list[nodes.Node]:
        from jaqmc import citations as core_citations
        from jaqmc.utils.citations import Citation

        if core_citations.__file__ is not None:
            self.env.note_dependency(core_citations.__file__)
        by_key = {
            c.key: c for c in vars(core_citations).values() if isinstance(c, Citation)
        }
        keys = self.arguments[0].split()
        if missing := [k for k in keys if k not in by_key]:
            raise self.error(
                f"Unknown citation key(s) in jaqmc.citations: {', '.join(missing)}"
            )
        text = "\n\n".join(by_key[k].bibtex for k in keys)
        return [nodes.literal_block(text, text, language="bibtex")]


def setup(app: Sphinx):
    app.add_role("ghsrc", GitHubSourceRole())
    app.add_directive("bibtex", BibtexDirective)
    config_reference_setup(app)

    def configure_for_builder(app):
        if app.builder.name == "markdown":
            app.config.nb_execution_mode = "off"

    app.connect("builder-inited", configure_for_builder)
    app.connect("missing-reference", _link_missing_app_ref)
    app.connect("missing-reference", _warn_missing_authored_py_ref, priority=900)
    app.connect("html-page-context", _remap_contrib_source_buttons, priority=502)
