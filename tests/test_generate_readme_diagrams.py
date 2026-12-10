from typing import Any

from scripts.generate_readme_diagrams import (
    LINEAGE_MARKERS,
    build_mart_erd,
    build_mermaid,
    replace_between_markers,
)


def test_build_mermaid_groups_layers_and_draws_edges() -> None:
    manifest = {
        "sources": {
            "source.p.usajobs.postings": {
                "resource_type": "source", "name": "postings", "schema": "raw", "fqn": [],
                "source_name": "usajobs",
            },
        },
        "nodes": {
            "model.p.stg_postings": {
                "resource_type": "model", "name": "stg_postings",
                "fqn": ["p", "staging", "stg_postings"], "config": {"materialized": "table"},
                "depends_on": {"nodes": ["source.p.usajobs.postings"]},
            },
            "test.p.unique_x": {"resource_type": "test", "name": "unique_x", "fqn": []},
        },
    }
    diagram = build_mermaid(manifest)
    assert 'subgraph source["Raw (BigQuery)"]' in diagram
    assert 'stg_postings["stg_postings"]' in diagram
    assert "src_usajobs_postings --> stg_postings" in diagram
    assert "unique_x" not in diagram  # tests are not drawn


def test_replace_between_markers_keeps_surrounding_text() -> None:
    text = "before\n<!-- lineage:start -->\nold\n<!-- lineage:end -->\nafter"
    result = replace_between_markers(text, "flowchart LR", LINEAGE_MARKERS)
    assert result.startswith("before\n<!-- lineage:start -->\n```mermaid\nflowchart LR\n```\n")
    assert result.endswith("<!-- lineage:end -->\nafter")
    assert "old" not in result


def test_build_mart_erd_uses_tests_for_keys_and_relationships() -> None:
    fact, dim = "model.p.fct_orders", "model.p.dim_customer"

    def model(name: str, columns: dict[str, str | None]) -> dict[str, Any]:
        return {"resource_type": "model", "name": name, "fqn": ["p", "marts", name],
                "columns": {c: {"name": c, "data_type": t} for c, t in columns.items()}}
    manifest = {"nodes": {
        fact: model("fct_orders", {"order_id": "int64", "customer_id": "int64", "amount": None}),
        dim: model("dim_customer", {"customer_id": "int64"}),
        "test.p.u1": {"resource_type": "test", "attached_node": dim, "column_name": "customer_id",
                      "test_metadata": {"name": "unique"}, "depends_on": {"nodes": [dim]}},
        "test.p.u2": {"resource_type": "test", "attached_node": fact, "column_name": "order_id",
                      "test_metadata": {"name": "unique"}, "depends_on": {"nodes": [fact]}},
        "test.p.r1": {"resource_type": "test", "attached_node": fact, "column_name": "customer_id",
                      "test_metadata": {"name": "relationships"},
                      "depends_on": {"nodes": [dim, fact]}},
    }}
    erd = build_mart_erd(manifest)
    assert 'dim_customer ||--o{ fct_orders : "customer_id"' in erd
    assert "int64 order_id PK" in erd
    assert "int64 customer_id FK" in erd
    assert "amount" not in erd  # columns without a declared type are left out
