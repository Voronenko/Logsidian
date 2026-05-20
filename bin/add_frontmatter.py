#!/usr/bin/env python3
"""
Add frontmatter to sine vault Obsidian pages that don't have it.

Features:
  - category: derived from immediate parent directory name (lowercased)
  - tags: proposed by semantic embedding (ollama + nomic-embed-text) with
    path-based heuristics as fallback
  - input-links: backlinks discovered across the vault
"""

import re
import sys
from pathlib import Path
from collections import defaultdict

# Auto-detect vault path from script location
SCRIPT_PATH = Path(__file__).resolve()
BIN_PATH = SCRIPT_PATH.parent          # .../KB/bin
VAULT_PATH = BIN_PATH.parent           # .../KB
PAGES_PATH = VAULT_PATH / "pages"

# Import the tag proposer from the same bin directory
sys.path.insert(0, str(BIN_PATH))
from tag_proposer import propose_tags  # noqa: E402

# ---------------------------------------------------------------------------
# Backlinks index
# ---------------------------------------------------------------------------

def build_backlinks_index() -> defaultdict:
    """
    Build backlinks index by finding all [[...]] wikilinks across the vault.

    Returns: dict[linked_page -> list[source_page]] where source_page is the
    relative path (without .md) of the page containing the link.
    """
    backlinks: defaultdict[str, list[str]] = defaultdict(list)

    for md_file in PAGES_PATH.rglob("*.md"):
        # Skip files with encoded paths and the script itself
        if "%2F" in str(md_file):
            continue

        try:
            content = md_file.read_text(encoding="utf-8", errors="replace")
            links = re.findall(r"\[\[([^\]]+)\]\]", content)
            rel_path = str(md_file.relative_to(PAGES_PATH)).replace(".md", "")

            for link in links:
                link_clean = link.lstrip("/")
                if rel_path not in backlinks[link_clean]:
                    backlinks[link_clean].append(rel_path)
        except Exception as e:
            print(f"  ⚠ Error reading {md_file.name}: {e}")

    return backlinks

# ---------------------------------------------------------------------------
# Category detection
# ---------------------------------------------------------------------------

def get_category(file_path: Path) -> str:
    """
    Determine category from the immediate parent directory name (lowercased).

    For files directly in pages/ (no meaningful subdirectory), falls back
    to 'general'.
    """
    parent = file_path.parent

    # If the immediate parent IS the pages root, the file sits at top level
    if parent == PAGES_PATH:
        return "general"

    return parent.name.lower()

# ---------------------------------------------------------------------------
# Frontmatter helpers
# ---------------------------------------------------------------------------

def has_frontmatter(file_path: Path) -> bool:
    """Check if file already has frontmatter (starts with ---)."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.readline().strip() == "---"
    except Exception:
        return False


def add_frontmatter_to_file(file_path: Path, backlinks: dict) -> bool:
    """Add frontmatter to a single file. Returns True if updated."""
    if has_frontmatter(file_path):
        return False

    rel_path = str(file_path.relative_to(PAGES_PATH).with_suffix(""))

    # --- Input links (backlinks pointing to this page) ---
    input_links = backlinks.get(rel_path, [])
    # Also match by bare filename
    filename_only = file_path.stem
    if filename_only in backlinks:
        input_links.extend(backlinks[filename_only])
    input_links = sorted(set(input_links))

    # --- Category ---
    category = get_category(file_path)

    # --- Tags (semantic + heuristic) ---
    tags = propose_tags(file_path, PAGES_PATH)

    # Read existing content
    content = file_path.read_text(encoding="utf-8", errors="replace")

    # --- Build frontmatter block ---
    lines: list[str] = ["---"]

    if input_links:
        lines.append("input-links:")
        for link in input_links:
            lines.append(f"  - [[{link}]]")

    lines.append(f"category: {category}")

    if tags:
        # Obsidian-style tags list (YAML list format)
        tags_obsidian = str(tags).replace("'", "")
        lines.append(f"tags: {tags_obsidian}")

        # Logseq-style comma-separated Tags property
        tags_logseq = ", ".join(tags)
        lines.append(f"Tags: {tags_logseq}")

    lines.append("---")
    lines.append("")  # blank line separator

    # Write back with frontmatter prepended
    file_path.write_text("\n".join(lines) + content, encoding="utf-8")
    return True

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print(f"KB vault frontmatter tool")
    print(f"  Pages path : {PAGES_PATH}")
    print(f"  Tag model  : ollama / nomic-embed-text:latest")


    # 1. Build backlinks index
    print(f"\nBuilding backlinks index...")
    backlinks = build_backlinks_index()
    print(f"  Found backlinks for {len(backlinks)} linked pages")

    # 2. Discover markdown files
    md_files = sorted(
        f for f in PAGES_PATH.rglob("*.md")
        if "%2F" not in str(f)
    )
    print(f"\nProcessing {len(md_files)} markdown files...\n")

    # 3. Process each file
    updated_count = 0
    skipped_count = 0

    for md_file in md_files:
        rel = md_file.relative_to(PAGES_PATH)

        if has_frontmatter(md_file):
            skipped_count += 1
            continue

        if add_frontmatter_to_file(md_file, backlinks):
            print(f"  ✓ {rel}")
            updated_count += 1
        else:
            skipped_count += 1

    print(f"\nDone!")
    print(f"  Updated : {updated_count}")
    print(f"  Skipped : {skipped_count} (already had frontmatter)")


if __name__ == "__main__":
    main()
