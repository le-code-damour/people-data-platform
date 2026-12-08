"""Write the dbt lineage diagram (Mermaid) into README.md from dbt's manifest.

The diagram is generated, not drawn, so it always matches the dbt project.
CI regenerates it and fails if README.md changes.

Usage (after `dbt parse` has written transform/target/manifest.json):
    uv run python scripts/generate_lineage_diagram.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "transform" / "target" / "manifest.json"
README_PATH = REPO_ROOT / "README.md"
START_MARKER = "<!-- lineage:start -->"
END_MARKER = "<!-- lineage:end -->"

# Display order and titles for each layer (the folder under models/, or the resource type).
LAYERS = {
    "source": "Raw (BigQuery)",
    "seed": "Mapping seeds",
    "staging": "Staging",
    "intermediate": "Intermediate",
    "marts": "Marts",
}


def node_layer(node: dict[str, Any]) -> str:
    if node["resource_type"] in ("source", "seed"):
        return node["resource_type"]
    return node["fqn"][1]  # e.g. ["people_data_platform", "staging", ...]


def node_label(node: dict[str, Any]) -> str:
    if node["resource_type"] == "source":
        return f"{node['schema']}.{node['name']}"
    if node.get("config", {}).get("materialized") == "ephemeral":
        return f"{node['name']} (ephemeral)"
    return node["name"]


def mermaid_id(node: dict[str, Any]) -> str:
    """Short, readable node ID: the model or seed name, or src_<source>_<table>."""
    if node["resource_type"] == "source":
        return f"src_{node['source_name']}_{node['name']}"
    return node["name"]


def build_mermaid(manifest: dict[str, Any]) -> str:
    """Return a Mermaid flowchart of sources, seeds and models with their dependencies."""
    nodes = {
        unique_id: node
        for unique_id, node in {**manifest["nodes"], **manifest["sources"]}.items()
        if node["resource_type"] in ("model", "seed", "source")
    }
    lines = ["flowchart LR"]
    for layer, title in LAYERS.items():
        layer_nodes = sorted(
            (uid for uid, node in nodes.items() if node_layer(node) == layer),
            key=lambda uid: nodes[uid]["name"],
        )
        if not layer_nodes:
            continue
        lines.append(f'  subgraph {layer}["{title}"]')
        for uid in layer_nodes:
            shape_open, shape_close = ('[("', '")]') if layer == "source" else ('["', '"]')
            lines.append(f"    {mermaid_id(nodes[uid])}{shape_open}{node_label(nodes[uid])}{shape_close}")
        lines.append("  end")
    edges = sorted(
        (parent, child)
        for child, node in nodes.items()
        for parent in node.get("depends_on", {}).get("nodes", [])
        if parent in nodes
    )
    lines.extend(
        f"  {mermaid_id(nodes[parent])} --> {mermaid_id(nodes[child])}" for parent, child in edges
    )
    return "\n".join(lines)


def replace_between_markers(text: str, content: str) -> str:
    start = text.index(START_MARKER) + len(START_MARKER)
    end = text.index(END_MARKER)
    return f"{text[:start]}\n```mermaid\n{content}\n```\n{text[end:]}"


def main() -> None:
    subprocess.run(["dbt", "parse", "--quiet"], cwd=REPO_ROOT / "transform", check=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    readme = README_PATH.read_text()
    README_PATH.write_text(replace_between_markers(readme, build_mermaid(manifest)))


if __name__ == "__main__":
    main()
