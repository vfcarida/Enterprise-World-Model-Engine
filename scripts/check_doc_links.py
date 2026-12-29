"""Automated Markdown link hygiene gate for MkDocs strict documentation builds.

Scans all non-excluded Markdown files under `docs/` (excluding `docs/legacy/**`,
matching `mkdocs.yml` `exclude_docs`) and fails if any relative link:
1. Resolves outside `docs/` (which causes `mkdocs build --strict` warnings/failures;
   links to `src/`, `tests/`, `examples/`, or root files must use canonical GitHub URLs).
2. Points to a non-existent file inside `docs/`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
INLINE_CODE_RE = re.compile(r"`[^`]*`")
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)")
EXCLUDED_TOP_DIRS = frozenset({"legacy"})


def _strip_fenced_code_blocks(text: str) -> list[tuple[int, str]]:
    """Return `(line_no, line_text)` pairs excluding fenced code blocks."""
    out: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append((idx, line))
    return out


def check_docs_directory(docs_dir: Path) -> list[str]:
    """Return a list of link violation diagnostics across all non-excluded docs."""
    docs_root = docs_dir.resolve()
    violations: list[str] = []

    for md_file in sorted(docs_root.rglob("*.md")):
        rel_parts = md_file.relative_to(docs_root).parts
        if rel_parts and rel_parts[0] in EXCLUDED_TOP_DIRS:
            continue

        text = md_file.read_text(encoding="utf-8")
        for line_no, line in _strip_fenced_code_blocks(text):
            cleaned_line = INLINE_CODE_RE.sub("", line)
            for match in LINK_RE.finditer(cleaned_line):
                raw_url = match.group(1).strip()
                if not raw_url or raw_url.startswith(
                    ("http://", "https://", "mailto:", "#", "data:")
                ):
                    continue
                # Strip optional anchor / query
                path_part = raw_url.split("#", 1)[0].split("?", 1)[0].strip()
                if not path_part:
                    continue

                resolved = (md_file.parent / path_part).resolve()
                rel_doc = md_file.relative_to(docs_root).as_posix()
                try:
                    resolved.relative_to(docs_root)
                except ValueError:
                    violations.append(
                        f"{rel_doc}:{line_no}: relative link '{raw_url}' escapes docs/ "
                        "(use a canonical GitHub blob URL for files outside docs/)."
                    )
                    continue

                if not resolved.exists():
                    # Allow MkDocs directory URLs (e.g. `foo/` -> `foo/index.md`)
                    if not (resolved / "index.md").exists():
                        violations.append(
                            f"{rel_doc}:{line_no}: broken relative target '{raw_url}'."
                        )

    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify MkDocs strict relative link hygiene.")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=DOCS_DIR,
        help="Path to the MkDocs docs directory.",
    )
    args = parser.parse_args()
    violations = check_docs_directory(args.docs_dir)
    if violations:
        print(
            f"[FAIL] Found {len(violations)} documentation link violation(s):",
            file=sys.stderr,
        )
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    md_count = sum(
        1
        for p in args.docs_dir.resolve().rglob("*.md")
        if p.relative_to(args.docs_dir.resolve()).parts[0] not in EXCLUDED_TOP_DIRS
    )
    print(f"[OK] Verified {md_count} documentation Markdown files: 0 broken or escaping links.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
