"""Bilingual docs check (WP8): warn, never fail.

Scope ruling (Agent工作指令 2026-12-03, WP8): only external top-level docs
must be bilingual — Chinese `xxx.md` plus English `xxx.en.md` with
cross-linked headers. `docs/archive/**`, `docs/tutorials/**` and internal
review records are exempt.

Rules:
- scan the TOP LEVEL of docs/ only (no recursion; archive/ and tutorials/
  subdirectories are excluded by construction and by name below);
- skip `*.en.md` (they are the English counterparts themselves);
- skip non-Chinese docs (detected via CJK in the file name or a meaningful
  CJK ratio in the body, so English notes like perf_notes.md stay quiet);
- print one warning per Chinese doc missing its same-name `.en.md`;
- ALWAYS return 0 — advisory only; the CI step runs with continue-on-error.

Terminology for translations: docs/术语表.md.

Usage: python3 scripts/check_bilingual_docs.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

CJK = re.compile(r"[\u4e00-\u9fff]")
# Excluded by the WP8 scope ruling; only docs/ top level is scanned today,
# but the names are kept so a future recursive scan stays correct.
EXCLUDED_DIR_NAMES = {"archive", "tutorials"}
GLOSSARY = "docs/术语表.md"

# Windows consoles default to GBK and would raise UnicodeEncodeError on the
# Chinese doc names printed below; force UTF-8 like check_doc_links.py.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):      # pragma: no cover - py<3.7/redirected
        pass


def is_chinese_doc(path: Path) -> bool:
    """Chinese doc = CJK in the file name, or a meaningful CJK count in the
    body (first 4000 chars). English documents with stray CJK terms stay
    English: the threshold (20 chars) is far below any real Chinese doc and
    far above incidental borrowing."""
    if CJK.search(path.name):
        return True
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:4000]
    except OSError:
        return False
    return len(CJK.findall(head)) >= 20


def main() -> int:
    if not DOCS.is_dir():
        print(f"bilingual docs check: {DOCS} not found, nothing to check")
        return 0
    missing = []
    for md in sorted(DOCS.glob("*.md")):
        if md.name.endswith(".en.md"):
            continue
        if any(part in EXCLUDED_DIR_NAMES for part in md.relative_to(ROOT).parts):
            continue
        if not is_chinese_doc(md):
            continue
        en = md.with_name(md.stem + ".en.md")
        if not en.exists():
            missing.append(md.relative_to(ROOT).as_posix())
    if missing:
        print(
            f"[bilingual-docs] {len(missing)} top-level Chinese doc(s) in docs/ "
            "have no same-name .en.md counterpart (warning only, not blocking):"
        )
        for rel in missing:
            print(f"[bilingual-docs]   warning: {rel} -> {rel[:-3]}.en.md missing")
        print(f"[bilingual-docs] terminology reference for translations: {GLOSSARY}")
    else:
        print("bilingual docs OK: every top-level Chinese doc in docs/ has an .en.md counterpart")
    return 0  # advisory check: never blocks CI


if __name__ == "__main__":
    sys.exit(main())
