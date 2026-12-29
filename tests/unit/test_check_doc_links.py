"""Unit tests for scripts/check_doc_links.py MkDocs strict link hygiene gate."""

from __future__ import annotations

from pathlib import Path

from scripts.check_doc_links import DOCS_DIR, check_docs_directory


def test_check_docs_directory_flags_escaping_and_broken_links_but_ignores_fences(
    tmp_path: Path,
) -> None:
    docs = tmp_path / "docs"
    (docs / "sub").mkdir(parents=True)
    (docs / "legacy").mkdir(parents=True)
    (docs / "target.md").write_text("# Target\n", encoding="utf-8")

    # Valid links + fenced code block with escaping link (must be ignored)
    (docs / "sub" / "ok.md").write_text(
        "[Good](../target.md)\n"
        "[External](https://github.com/vfcarida/Enterprise-World-Model-Engine)\n"
        "```markdown\n"
        "[Ignored](../../src/foo.py)\n"
        "```\n",
        encoding="utf-8",
    )
    # Legacy archive is excluded
    (docs / "legacy" / "old.md").write_text("[Old](../../src/foo.py)\n", encoding="utf-8")
    assert check_docs_directory(docs) == []

    # Escaping relative link is flagged
    (docs / "sub" / "bad_escape.md").write_text(
        "[Escape](../../src/ewm_engine/core/state.py)\n", encoding="utf-8"
    )
    # Missing internal file is flagged
    (docs / "sub" / "bad_missing.md").write_text("[Missing](../nope.md)\n", encoding="utf-8")

    violations = check_docs_directory(docs)
    assert len(violations) == 2
    assert any("escapes docs/" in v for v in violations)
    assert any("broken relative target" in v for v in violations)


def test_repository_docs_have_zero_link_violations() -> None:
    """Repository docs/ directory must pass check_doc_links with zero violations."""
    violations = check_docs_directory(DOCS_DIR)
    assert violations == [], f"Unexpected doc link violations: {violations}"
