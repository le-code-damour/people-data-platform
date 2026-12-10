"""Write the README's Mermaid diagrams from dbt's manifest.

- Lineage: sources, seeds and models, with an arrow from each input to the model
  that uses it.
- Entity-relationship diagram of the marts: tables from the marts folder, primary
  keys from `unique` tests, foreign keys and relationship lines from
  `relationships` tests, column types from `data_type` in the model YAML.

The diagrams are generated, not drawn, so they always match the dbt project.
CI regenerates them and fails if README.md changes.

Usage:
    uv run python scripts/generate_readme_diagrams.py
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "transform" / "target" / "manifest.json"
README_PATH = REPO_ROOT / "README.md"
LINEAGE_MARKERS = ("<!-- lineage:start -->", "<!-- lineage:end -->")
ERD_MARKERS = ("<!-- erd:start -->", "<!-- erd:end -->")

# Display order and titles for each layer (the folder under models/, or the resource type).
LAYERS = {
    "source": "Raw (BigQuery)",
    "seed": "Mapping seeds",
    "staging": "Staging",
    "intermediate": "Intermediate",
    "marts": "Marts",
}


def node_layer(node: dict[str, Any]) -> str:
    """Return the node's layer: source, seed, or its folder under models/."""
    if node["resource_type"] in ("source", "seed"):
        return str(node["resource_type"])
    return str(node["fqn"][1])  # e.g. ["people_data_platform", "staging", ...]


def node_label(node: dict[str, Any]) -> str:
    """Return the text shown in the diagram: dataset.table for sources, flagging ephemeral models."""
    if node["resource_type"] == "source":
        return f"{node['schema']}.{node['name']}"
    if node.get("config", {}).get("materialized") == "ephemeral":
        return f"{node['name']} (ephemeral)"
    return str(node["name"])


def mermaid_id(node: dict[str, Any]) -> str:
    """Short, readable node ID: the model or seed name, or src_<source>_<table>."""
    if node["resource_type"] == "source":
        return f"src_{node['source_name']}_{node['name']}"
    return str(node["name"])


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


def build_mart_erd(manifest: dict[str, Any]) -> str:
    """Return a Mermaid ER diagram of the marts, keyed by the models' dbt tests.

    A `unique` test marks a key: the first unique column in a model is its primary
    key (PK), any other is an alternate key (UK). A `relationships` test between two
    marts marks a foreign key (FK) and draws the line. Only columns with a
    `data_type` in the YAML are listed, so the diagram shows the important columns.
    """
    nodes = manifest["nodes"]
    marts = {
        uid: node for uid, node in nodes.items()
        if node["resource_type"] == "model" and node_layer(node) == "marts"
    }
    primary_keys: set[tuple[str, str]] = set()
    foreign_keys: dict[tuple[str, str], str] = {}  # (child model, column) -> parent model
    for node in nodes.values():
        if node["resource_type"] != "test" or node.get("attached_node") not in marts:
            continue
        test_name = node.get("test_metadata", {}).get("name")
        child, column = node["attached_node"], node.get("column_name")
        if test_name == "unique":
            primary_keys.add((child, column))
        elif test_name == "relationships":
            parents = [uid for uid in node["depends_on"]["nodes"] if uid != child and uid in marts]
            if parents:
                foreign_keys[(child, column)] = parents[0]

    lines = ["erDiagram"]
    for (child, column), parent in sorted(foreign_keys.items()):
        child_side = "||" if (child, column) in primary_keys else "o{"
        lines.append(
            f'  {marts[parent]["name"]} ||--{child_side} {marts[child]["name"]} : "{column}"'
        )
    for uid in sorted(marts, key=lambda uid: marts[uid]["name"]):
        typed_columns = [
            column for column in marts[uid]["columns"].values() if column.get("data_type")
        ]
        if not typed_columns:
            continue
        unique_columns = [
            name for name in marts[uid]["columns"] if (uid, name) in primary_keys
        ]
        lines.append(f'  {marts[uid]["name"]} {{')
        for column in typed_columns:
            # The first unique column is the primary key; any other is an alternate key.
            is_unique = (uid, column["name"]) in primary_keys
            is_primary = is_unique and column["name"] == unique_columns[0]
            keys = [
                label for label, is_key in (
                    ("PK", is_primary),
                    ("UK", is_unique and not is_primary),
                    ("FK", (uid, column["name"]) in foreign_keys),
                ) if is_key
            ]
            suffix = f" {', '.join(keys)}" if keys else ""
            lines.append(f"    {column['data_type']} {column['name']}{suffix}")
        lines.append("  }")
    return "\n".join(lines)


def replace_between_markers(text: str, content: str, markers: tuple[str, str]) -> str:
    """Replace everything between the two HTML comment markers with a Mermaid block."""
    start_marker, end_marker = markers
    start = text.index(start_marker) + len(start_marker)
    end = text.index(end_marker)
    return f"{text[:start]}\n```mermaid\n{content}\n```\n{text[end:]}"


def main() -> None:
    """Parse the dbt project and rewrite both diagrams in README.md."""
    subprocess.run(["dbt", "parse", "--quiet"], cwd=REPO_ROOT / "transform", check=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    readme = README_PATH.read_text()
    readme = replace_between_markers(readme, build_mermaid(manifest), LINEAGE_MARKERS)
    readme = replace_between_markers(readme, build_mart_erd(manifest), ERD_MARKERS)
    README_PATH.write_text(readme)


if __name__ == "__main__":
    main()
