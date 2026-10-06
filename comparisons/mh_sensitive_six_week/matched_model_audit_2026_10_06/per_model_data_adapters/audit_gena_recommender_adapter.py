"""Audit whether released GENA entities can support the shared arm recommender."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict, deque
from pathlib import Path


ARMS = {
    "usual_care": ["usual care", "standard care"],
    "low_fodmap_6w": ["fodmap", "low fodmap"],
    "bl_ncc3001_6w": ["ncc3001", "bifidobacterium longum"],
}
GENERIC_BL = "bifidobacterium longum strains"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True,
                        help="Pinned clone of https://github.com/ddlinh/gena-db")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = args.upstream / "gena_data/gena_data_final.zip"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with zipfile.ZipFile(archive) as zf:
        with zf.open("gena_data_final.csv") as raw:
            rows = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")))

    labels = defaultdict(set)
    adjacency = defaultdict(set)
    for row in rows:
        for i in (1, 2):
            labels[row[f"E{i}"].strip().lower()].add(row[f"Type_E{i}"])
        a, b = row["E1"].strip().lower(), row["E2"].strip().lower()
        adjacency[a].add(b)
        adjacency[b].add(a)

    arm_matches = {}
    for arm, terms in ARMS.items():
        matched = sorted(label for label in labels
                         if any(term in label for term in terms))
        arm_matches[arm] = {
            "search_terms": terms,
            "exact_or_substring_entity_labels": matched,
            "label_count": len(matched),
        }
    generic_edges = [
        {"entity": r["E1"], "entity_type": r["Type_E1"],
         "relation": r["Relation"], "neighbor": r["E2"],
         "neighbor_type": r["Type_E2"], "pmid": r["PMID"],
         "sentence": r["Sentence"]}
        for r in rows if r["E1"].strip().lower() == GENERIC_BL
    ]
    mh_targets = {name for name, types in labels.items()
                  if "MENTAL_HEALTH" in types and
                  ("depress" in name or "mood" in name)}
    ibs_targets = {name for name in labels if "irritable bowel" in name}
    reachable = {GENERIC_BL}
    frontier = {GENERIC_BL}
    reachability = []
    for depth in range(1, 4):
        frontier = {v for u in frontier for v in adjacency[u] if v not in reachable}
        reachable.update(frontier)
        reachability.append({
            "hops": depth,
            "depression_or_mood_target_count": len(frontier & mh_targets),
            "ibs_target_count": len(frontier & ibs_targets),
        })

    report = {
        "source": "https://github.com/ddlinh/gena-db",
        "source_archive": "gena_data/gena_data_final.zip",
        "source_archive_sha256": digest,
        "source_relation_rows": len(rows),
        "candidate_arm_entity_matches": arm_matches,
        "generic_bifidobacterium_entity": GENERIC_BL,
        "generic_bifidobacterium_types": sorted(labels.get(GENERIC_BL, set())),
        "generic_bifidobacterium_incident_edges": generic_edges,
        "generic_bifidobacterium_to_depression_or_mood_or_ibs_reachability": reachability,
        "common_recommender": "recommend_scores; requires a candidate utility score for each eligible arm",
        "adapter_status": "not scoreable",
        "reason": "GENA has no entity match for usual care or low-FODMAP, and NCC3001 only substring-matches one generic B. longum strains entity. That entity has one recorded edge to folic acid derivatives and no path within three undirected hops to a GENA depression/mood or IBS node. The graph supplies no patient-specific counterfactual GI/MH utility scores; filling missing-arm graph scores with zero would treat missing evidence as no effect.",
        "recommendation": "Do not call the shared recommender with GENA-only arm scores until all three intervention arms have defensible candidate mappings and a validated mapping from KG evidence to the benchmark utility scale.",
        "sources": [
            "https://doi.org/10.1016/j.jbi.2023.104460",
            "https://github.com/ddlinh/gena-db",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"relation_rows": len(rows),
                      "candidate_arm_match_counts": {
                          k: v["label_count"] for k, v in arm_matches.items()},
                      "generic_bl_incident_edges": len(generic_edges),
                      "reachability": reachability,
                      "adapter_status": report["adapter_status"]}, indent=2))


if __name__ == "__main__":
    main()
