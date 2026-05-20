#!/usr/bin/env python3
"""
Tag proposer for KB vault using local ollama with nomic-embed-text model.

Uses semantic embeddings to find the most relevant tags for a markdown page.
Works by:
  1. Extracting meaningful text from the markdown file (title + body)
  2. Embedding the content with nomic-embed-text via ollama
  3. Computing cosine similarity against pre-embedded tag vocabulary
  4. Returning top-k tags above a similarity threshold
"""

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
from urllib.error import URLError

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_URL = "http://localhost:11434/api/embeddings"
MODEL_NAME = "nomic-embed-text:latest"
TOP_K = 5                   # max tags to return
SIMILARITY_THRESHOLD = 0.20  # minimum cosine similarity to consider
MAX_CONTENT_CHARS = 2000     # truncate content for embedding to stay fast

# ---------------------------------------------------------------------------
# Tag vocabulary  (name -> description used for semantic matching)
# ---------------------------------------------------------------------------

TAG_VOCABULARY: dict[str, str] = {
    # --- databases ---
    "postgresql": "PostgreSQL relational database administration queries management",
    "redis": "Redis in-memory key-value cache data store",
    "database": "databases SQL relational data storage schema indexing",
    "temporal-database": "temporal databases time-based versioned data",

    # --- cloud / infra ---
    "aws": "Amazon Web Services cloud infrastructure EC2 S3 RDS ECS Lambda SAM",
    "gcloud": "Google Cloud Platform GCP cloud services",
    "terraform": "Terraform infrastructure as code IaC provisioning",
    "kubernetes": "Kubernetes K8s container orchestration pods deployments services",
    "docker": "Docker containers images compose dockerfile containerization",
    "linux": "Linux operating system administration server management",
    "devops": "DevOps CI/CD deployment automation operations infrastructure",
    "ansible": "Ansible configuration management automation playbook",
    "circleci": "CircleCI continuous integration pipeline",
    "jenkins": "Jenkins CI/CD automation server",
    "sentry": "Sentry error tracking monitoring observability",
    "makefile": "Makefile build automation GNU make targets",

    # --- development ---
    "python": "Python programming language scripting packages pip django",
    "django": "Django Python web framework ORM views templates",
    "nodejs": "Node.js JavaScript runtime server-side npm",
    "nginx": "NGINX web server reverse proxy load balancer",
    "git": "Git version control branching merging commits",
    "github": "GitHub repositories actions CI/CD pull requests code hosting",
    "gitlab": "GitLab repositories CI/CD pipelines runners",
    "development": "software development programming coding engineering",
    "ide": "IDE integrated development environment editor coding tools",
    "jetbrains": "JetBrains IntelliJ PyCharm IDE tools",
    "vscode": "VS Code Visual Studio Code editor extensions",
    "devcontainer": "Dev Container development containerized environments",
    "plantuml": "PlantUML diagrams UML code-generated diagrams",
    "pdf": "PDF documents generation manipulation processing",

    # --- AI / ML / LLM ---
    "ai": "artificial intelligence machine learning AI models",
    "llm": "large language models LLM GPT Claude OpenAI generative AI",
    "machine-learning": "machine learning ML training models data science",
    "datascience": "data science analytics statistics pandas numpy",
    "ollama": "ollama local LLM inference server models",
    "claude": "Claude Anthropic AI assistant coding assistant",
    "prompts": "prompts prompt engineering LLM instructions system prompts",
    "llm-instructions": "LLM instructions system prompts AI configuration",

    # --- dotfiles / workstation ---
    "dotfiles": "dotfiles configuration workstation setup shell environment",
    "shell": "shell bash zsh scripting terminal command line",
    "hardware": "hardware computer hardware drivers GPU Intel Arc graphics",
    "windows": "Windows OS Microsoft Windows tips configuration",

    # --- homatorium / homelab ---
    "homatorium": "homatorium homelab self-hosted home server infrastructure",
    "self-hosted": "self-hosted services selfhosted docker applications",
    "mikrotik": "MikroTik RouterOS networking router firewall",
    "proxmox": "Proxmox virtualization hypervisor VE virtual machines",
    "homeassistant": "Home Assistant home automation smart home",
    "nas": "NAS network attached storage file server",
    "torrents": "torrents downloading P2P file sharing",
    "traefik": "Traefik reverse proxy load balancer docker applications",
    "dns": "DNS domain name system pi-hole ad blocking failover",

    # --- networking ---
    "networking": "networking VPN routing firewall connectivity",
    "vpn": "VPN virtual private network WireGuard OpenVPN",

    # --- security ---
    "security": "security authentication encryption GPG SSL TLS certificates",
    "gpg": "GPG GNU Privacy Guard encryption keys yubikey nitrokey",
    "yubikey": "YubiKey NitroKey hardware security key authentication",
    "ssl": "SSL TLS certificates HTTPS encryption secure connections",

    # --- learning / education ---
    "elearning": "e-learning education online courses training study",
    "algorithms": "algorithms data structures computer science theory",
    "cv": "CV curriculum vitae resume career job",

    # --- misc ---
    "bookmarks": "bookmarks links resources references curated lists",
    "black-book": "black book contacts messengers communication",
    "crm": "CRM customer relationship management",
    "rss": "RSS feeds syndication news aggregator YouTube RSS",
    "postmortem": "postmortem incident analysis retrospective lessons learned",
    "templates": "templates boilerplate reusable patterns",
    "android": "Android mobile OS apps development",
    "logseq": "Logseq knowledge base note-taking Obsidian",
    "obsidian": "Obsidian knowledge management note-taking markdown",
    "misc": "miscellaneous uncategorized general notes",
}

# ---------------------------------------------------------------------------
# Model availability
# ---------------------------------------------------------------------------

def _ensure_model_available() -> None:
    """Verify the required model is available in ollama; pull it if missing."""
    model_name = MODEL_NAME.rstrip(":latest")  # strip :latest for list check
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, timeout=10,
        )
        if model_name in result.stdout:
            return  # already present
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass  # ollama not on PATH — continue anyway; embedding call will fail with clear error

    print(f"Model '{MODEL_NAME}' not found in ollama. Pulling...", file=sys.stderr)
    try:
        subprocess.run(
            ["ollama", "pull", MODEL_NAME],
            check=True, timeout=300,
        )
        print(f"Model '{MODEL_NAME}' pulled successfully.", file=sys.stderr)
    except subprocess.CalledProcessError as e:
        print(f"ERROR: Failed to pull model '{MODEL_NAME}': {e}", file=sys.stderr)
        sys.exit(1)
    except FileNotFoundError:
        print("ERROR: ollama command not found. Is ollama installed and on PATH?", file=sys.stderr)
        sys.exit(1)

# ---------------------------------------------------------------------------
# OLLAMA embedding helpers
# ---------------------------------------------------------------------------

def _embed_text(text: str) -> list[float]:
    """Get embedding vector for a text via ollama."""
    data = json.dumps({"model": MODEL_NAME, "prompt": text}).encode("utf-8")
    req = Request(OLLAMA_URL, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=30) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body["embedding"]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(ai * bi for ai, bi in zip(a, b))
    norm_a = math.sqrt(sum(ai * ai for ai in a))
    norm_b = math.sqrt(sum(bi * bi for bi in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

# ---------------------------------------------------------------------------
# Content extraction
# ---------------------------------------------------------------------------

def _extract_content(file_path: Path, vault_pages_path: Path) -> str:
    """
    Extract meaningful text from a markdown file for embedding.

    Includes filename stem, relative path context, headings, and body text.
    Short code-only files still get good signal from path + stem.
    """
    stem = file_path.stem.lower().replace("-", " ").replace("_", " ")

    # Relative path from vault pages root (gives directory context)
    try:
        rel = file_path.relative_to(vault_pages_path)
    except ValueError:
        rel = file_path
    rel_str = str(rel.parent).lower().replace("/", " ").replace("_", " ").replace("-", " ")

    try:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        raw = ""

    # Remove YAML frontmatter if present
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) >= 3:
            raw = parts[2]

    # Grab the first heading as title
    title = ""
    body = raw.strip()
    m = re.match(r"^#\s+(.+)$", body, re.MULTILINE)
    if m:
        title = m.group(1).strip().lower()
        body = body[m.end():].strip()

    # Strip code blocks and markdown formatting from body
    body_text = re.sub(r"```[\s\S]*?```", " ", body)     # fenced code blocks
    body_text = re.sub(r"`[^`]+`", " ", body_text)         # inline code
    body_text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", body_text)  # links -> text
    body_text = re.sub(r"[*_#>|]", " ", body_text)          # markdown noise

    # Build weighted content: stem + dir context repeated for emphasis, then title, then body
    parts_list = [stem, stem, rel_str, rel_str, title, title, body_text]
    combined = " ".join(parts_list)[:MAX_CONTENT_CHARS]
    return combined.strip()

# ---------------------------------------------------------------------------
# Caching (in-memory, per-session)
# ---------------------------------------------------------------------------

_embedding_cache: dict[str, list[float]] = {}
_model_verified: bool = False

def _cached_embed(text: str) -> list[float]:
    global _model_verified
    if not _model_verified:
        _ensure_model_available()
        _model_verified = True

    if text not in _embedding_cache:
        _embedding_cache[text] = _embed_text(text)
        time.sleep(0.05)  # gentle rate-limiting for ollama
    return _embedding_cache[text]

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _path_heuristic_tags(file_path: Path, vault_pages_path: Path) -> list[str]:
    """
    Derive tags from file path patterns when there is too little text content.
    These are deterministic and serve as a fallback.
    """
    try:
        rel = file_path.relative_to(vault_pages_path)
    except ValueError:
        rel = file_path
    parts_lower = [p.lower() for p in rel.parts]
    stem_lower = file_path.stem.lower()
    tags: list[str] = []

    # Path-based keyword lookups
    path_map = {
        "postgresql": ["postgresql", "postgres"],
        "redis": ["redis"],
        "database": ["database", "sql"],
        "aws": ["aws", "ecs", "rds", "s3", "ec2", "lambda", "cloudformation", "sam"],
        "terraform": ["terraform", "tf-"],
        "kubernetes": ["kubernetes", "k8s", "kube"],
        "docker": ["docker", "compose", "container"],
        "linux": ["linux"],
        "devops": ["devops", "ci/cd", "ci", "cd"],
        "ansible": ["ansible"],
        "circleci": ["circleci"],
        "jenkins": ["jenkins"],
        "github": ["github"],
        "gitlab": ["gitlab"],
        "git": ["git"],
        "python": ["python", "django", "pip", "pyenv", "poetry"],
        "nodejs": ["nodejs", "node", "npm", "javascript"],
        "nginx": ["nginx"],
        "development": ["development", "devcontainer", "ide"],
        "vscode": ["vscode", "visual-studio"],
        "jetbrains": ["jetbrains", "intellij", "pycharm"],
        "plantuml": ["plantuml"],
        "ai": ["ai-", "ai_", "machine-learning", "ml-", "datascience"],
        "llm": ["llm", "llm_instructions", "openai", "claude"],
        "prompts": ["prompts", "prompt-engineering"],
        "ollama": ["ollama"],
        "dotfiles": ["dotfiles"],
        "shell": ["shell", "bash", "zsh"],
        "hardware": ["hardware", "k9-"],
        "windows": ["windows"],
        "homatorium": ["homatorium"],
        "self-hosted": ["self-hosted", "self_hosted"],
        "mikrotik": ["mikrotik"],
        "proxmox": ["proxmox"],
        "homeassistant": ["homeassistant", "home-assistant"],
        "nas": ["nas"],
        "traefik": ["traefik"],
        "networking": ["vpn", "dns", "nat", "routing"],
        "security": ["gpg", "ssl", "tls", "yubikey", "nitrokey"],
        "elearning": ["elearning", "cv-", "algo"],
        "algorithms": ["algorithms", "data-structures"],
        "bookmarks": ["bookmarks", "bkm-"],
        "black-book": ["black_book", "black-book"],
        "crm": ["crm"],
        "rss": ["rss"],
        "postmortem": ["post-mortem", "postmortem"],
        "templates": ["templates"],
        "android": ["android"],
        "logseq": ["logseq"],
        "obsidian": ["obsidian"],
        "gcloud": ["gcloud"],
        "pdf": ["pdf"],
    }

    # Check each path part and stem against keyword map
    for tag, keywords in path_map.items():
        for kw in keywords:
            if any(kw in part for part in parts_lower) or kw in stem_lower:
                if tag not in tags:
                    tags.append(tag)
                break

    return tags


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def propose_tags(
    file_path: Path,
    vault_pages_path: Path,
    top_k: int = TOP_K,
    threshold: float = SIMILARITY_THRESHOLD,
    *,
    _candidate_tags: Optional[dict[str, str]] = None,
) -> list[str]:
    """
    Propose tags for a markdown file using semantic embedding similarity,
    with path-based heuristics as fallback for short/code-only files.

    Parameters
    ----------
    file_path : Path
        Path to the .md file.
    vault_pages_path : Path
        Path to the vault's pages root directory.
    top_k : int
        Maximum number of tags to return.
    threshold : float
        Minimum cosine similarity (0-1) for a candidate to be included.
    _candidate_tags : dict | None
        Override the default TAG_VOCABULARY (useful for testing).

    Returns
    -------
    list[str]
        Proposed tags, sorted by relevance (most relevant first).
    """
    candidate_tags = _candidate_tags if _candidate_tags is not None else TAG_VOCABULARY

    content = _extract_content(file_path, vault_pages_path)
    if not content:
        return _path_heuristic_tags(file_path, vault_pages_path)[:top_k]

    # --- Semantic tags via embedding ---
    content_embedding = _cached_embed(content)

    scores: list[tuple[str, float]] = []
    for tag, description in candidate_tags.items():
        tag_embedding = _cached_embed(description)
        sim = _cosine_similarity(content_embedding, tag_embedding)
        scores.append((tag, sim))

    scores.sort(key=lambda x: x[1], reverse=True)

    # Adaptive threshold: use absolute threshold OR relative (85% of top score),
    # whichever is higher. This filters noise for files with strong matches while
    # allowing more tags for files with weaker signals.
    if scores:
        adaptive_threshold = max(threshold, 0.85 * scores[0][1])
    else:
        adaptive_threshold = threshold

    semantic_tags = [tag for tag, sim in scores if sim >= adaptive_threshold]

    # --- Path-based heuristic tags ---
    path_tags = _path_heuristic_tags(file_path, vault_pages_path)

    # Merge: path tags first (deterministic), then semantic (fill remaining slots)
    merged: list[str] = []
    seen: set[str] = set()
    for t in path_tags:
        if t not in seen:
            merged.append(t)
            seen.add(t)
    for t in semantic_tags:
        if t not in seen and len(merged) < top_k:
            merged.append(t)
            seen.add(t)

    return merged[:top_k]


# ---------------------------------------------------------------------------
# CLI for testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    # Auto-detect vault pages path from script location
    SCRIPT_PATH = Path(__file__).resolve()
    VAULT_PAGES_PATH = SCRIPT_PATH.parent.parent / "pages"

    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <markdown_file> [markdown_file ...]")
        sys.exit(1)

    for fpath in sys.argv[1:]:
        p = Path(fpath)
        if not p.exists():
            print(f"[SKIP] not found: {fpath}")
            continue

        tags = propose_tags(p, VAULT_PAGES_PATH)
        print(f"\n📄 {p.name}")
        print(f"   Tags: {', '.join(tags) if tags else '(none)'}")
