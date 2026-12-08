from scripts.generate_lineage_diagram import build_mermaid, replace_between_markers


def test_build_mermaid_groups_layers_and_draws_edges():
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


def test_replace_between_markers_keeps_surrounding_text():
    text = "before\n<!-- lineage:start -->\nold\n<!-- lineage:end -->\nafter"
    result = replace_between_markers(text, "flowchart LR")
    assert result.startswith("before\n<!-- lineage:start -->\n```mermaid\nflowchart LR\n```\n")
    assert result.endswith("<!-- lineage:end -->\nafter")
    assert "old" not in result
