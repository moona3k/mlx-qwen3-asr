"""Documentation integrity checks for artifact-backed claims."""

from __future__ import annotations

import json
import re
from pathlib import Path


def _expand_brace_suffix(path: str) -> list[str]:
    """Expand simple suffix braces like foo.{json,md}."""
    match = re.search(r"\{([^{}]+)\}", path)
    if match is None:
        return [path]
    opts = [opt.strip() for opt in match.group(1).split(",") if opt.strip()]
    return [path[: match.start()] + opt + path[match.end() :] for opt in opts]


def test_readme_dated_benchmark_artifact_refs_exist():
    readme = Path("README.md").read_text(encoding="utf-8")
    backticked = re.findall(r"(?<!`)`([^`\n]+)`(?!`)", readme)
    markdown_links = re.findall(r"\]\((docs/benchmarks/[^)\s]+)\)", readme)

    # Validate concrete dated benchmark artifacts in either Markdown syntax.
    refs = [
        path
        for path in [*backticked, *markdown_links]
        if re.match(r"docs/benchmarks/\d{4}-\d{2}-\d{2}-", path)
    ]
    assert refs, "No dated benchmark artifact references found in README.md"

    missing: list[str] = []
    for ref in refs:
        for expanded in _expand_brace_suffix(ref):
            if not Path(expanded).exists():
                missing.append(expanded)

    assert not missing, (
        "README references missing benchmark artifacts: "
        + ", ".join(sorted(set(missing)))
    )

    for ref in refs:
        for expanded in _expand_brace_suffix(ref):
            if expanded.endswith(".json"):
                json.loads(Path(expanded).read_text(encoding="utf-8"))
