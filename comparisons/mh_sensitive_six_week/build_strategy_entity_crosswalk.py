"""Build a cited, resolution-aware mapping from trial arms into Food4HealthKG."""
import csv
import hashlib
import json
import sqlite3
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parent / "food4healthkg/reconstruction-v2/graph.sqlite"
OUT = HERE / "dataset/foodkg_extension"
SPECIES = "<http://nlp_microbe.ccnu.edu.cn/entity/216816>"
SPECIES_ID = "http://nlp_microbe.ccnu.edu.cn/entity/216816"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as db:
        label = db.execute(
            "SELECT object FROM triples WHERE subject=? AND predicate=? LIMIT 1",
            (SPECIES, "<http://www.w3.org/2000/01/rdf-schema#label>")).fetchone()
        assert label and "Bifidobacterium longum" in label[0]
        triples = db.execute(
            "SELECT source, subject, predicate, object FROM triples WHERE object=? AND source=?",
            (SPECIES, "MENDA_Depression.jsonld")).fetchall()
        metabolites = db.execute(
            "SELECT COUNT(*) FROM triples WHERE subject=? AND predicate=? AND source=?",
            (SPECIES, "<http://nlp_microbe.ccnu.edu.cn/pop/qualifier#hasMetabolites>",
             "KEGG_Compound_Bacteria.jsonld")).fetchone()[0]
    assert len(triples) == 1 and "hasPositiveAssociation" in triples[0][2]
    rows = [
        {
            "strategy_id": "usual_care",
            "strategy_description": "usual care arm in the synthetic six-week benchmark",
            "food4healthkg_entity_uri": "",
            "mapping_type": "unmapped comparator",
            "resolution": "no specific food or diet regimen in the dataset",
            "graph_evidence": "none",
            "valid_candidate_score": "no",
            "source": "dataset protocol; usual care is not established as equivalent to the cited sham diet",
        },
        {
            "strategy_id": "low_fodmap_6w",
            "strategy_description": "low-FODMAP diet program for six weeks",
            "food4healthkg_entity_uri": "",
            "mapping_type": "trial-intervention concept only",
            "resolution": "Food4HealthKG has no low-FODMAP strategy entity or specified menu-to-food crosswalk",
            "graph_evidence": "external randomized low-FODMAP versus sham-diet trial; no FDC food IDs supplied by this dataset",
            "valid_candidate_score": "no",
            "source": "https://doi.org/10.1053/j.gastro.2017.06.010",
        },
        {
            "strategy_id": "bl_ncc3001_6w",
            "strategy_description": "daily Bifidobacterium longum NCC3001 for six weeks",
            "food4healthkg_entity_uri": SPECIES_ID,
            "mapping_type": "strain-to-species taxonomic roll-up",
            "resolution": "Bifidobacterium longum species; NCC3001 strain-specific properties are not represented",
            "graph_evidence": f"one MENDA positive-association edge; {metabolites} KEGG metabolite edges",
            "valid_candidate_score": "partial graph lookup only; not a strain-specific treatment effect",
            "source": "https://doi.org/10.1053/j.gastro.2017.05.003; https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=216816",
        },
    ]
    path = OUT / "strategy_entity_crosswalk.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "crosswalk_scope": "Source-linked arm-to-graph mapping; does not impute food menus or causal score values.",
        "foodkg_commit": "eae4c2124d65c40fb92910c3bb1ecf524272baed",
        "graph_database_sha256": sha(DB),
        "species_entity_uri": SPECIES_ID,
        "species_label": label[0],
        "species_depression_edge": {"source": triples[0][0], "subject": triples[0][1],
                                     "predicate": triples[0][2], "object": triples[0][3]},
        "species_kegg_metabolite_edge_count": int(metabolites),
        "strategy_rows": rows,
        "sources": [
            "https://doi.org/10.1053/j.gastro.2017.05.003",
            "https://doi.org/10.1053/j.gastro.2017.06.010",
            "https://www.ncbi.nlm.nih.gov/Taxonomy/Browser/wwwtax.cgi?id=216816",
            "https://github.com/ccszbd/Food4healthKG/tree/eae4c2124d65c40fb92910c3bb1ecf524272baed",
        ],
        "crosswalk_csv_sha256": sha(path),
    }
    (OUT / "strategy_entity_crosswalk.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"species_label": label[0], "depression_edge": triples[0],
                      "metabolite_edges": metabolites, "strategy_rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
