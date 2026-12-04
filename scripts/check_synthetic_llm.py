"""Run real LLM selections on three saved validation prefixes without retraining."""
import argparse
import json
from pathlib import Path
from digest.model import JointSymptomRiskModel
from digest.recommender import DigestRecommender
from digest.schemas import PatientTrajectory
from digest.synthetic.adaptation import fit_prior, adapt
from digest.synthetic.foods import food_library
from digest.synthetic.simulator import load_observed
from digest.synthetic.llm import FrozenLocalHFRecommendationClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    client = FrozenLocalHFRecommendationClient(args.llm_model)
    if not client.available():
        raise RuntimeError(client.error)
    model = JointSymptomRiskModel.load(args.input / "model.json")
    observed = {t.patient_id: t for t in load_observed(args.input / "observed.json")}
    splits = json.loads((args.input / "split_manifest.json").read_text())
    prior = fit_prior(model, [observed[pid] for pid in splits["train"]])
    trajectory = observed[splits["validation"][0]]
    rows = []
    for index in sorted({1, min(15, len(trajectory.observations)-1), len(trajectory.observations)-1}):
        history = trajectory.observations[:index]
        personalized = adapt(model, PatientTrajectory(trajectory.patient_id, history), prior)
        recommender = DigestRecommender(personalized, llm_top_k=6)
        recommendation = recommender.recommend(food_library(), history[-1].symptoms,
            history[-1].context, history=history, llm_client=client)
        if recommendation.selection_source != "llm":
            raise RuntimeError("LLM selection fell back to model")
        rows.append({"patient_id": trajectory.patient_id, "target_index": index,
            "selection_source": recommendation.selection_source,
            "chosen_food_id": recommendation.chosen_food.food_id,
            "rationale": recommendation.llm_rationale,
            "candidate_predictions": [{"food_id": s.food.food_id, "gi": s.risk.aggregate()[0],
                                       "mh": s.risk.aggregate()[1], "objective": s.objective}
                                      for s in recommendation.ranked_candidates]})
        print(json.dumps(rows[-1]), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"model": args.llm_model, "backend": client.gptq_backend,
            "note": "Three validation-prefix generation smoke checks; not a full LLM accuracy evaluation.",
            "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
