from __future__ import annotations

from dataclasses import dataclass, field, replace
import json

from .llm_client import FrozenHuggingFaceRecommendationClient
from .model import JointSymptomRiskModel
from .schemas import CandidateFoodScore, ContextFeatures, FoodItem, FoodSubstitution, PatientObservation, Recommendation, SymptomState


@dataclass(slots=True)
class DigestRecommender:
    """
    Rank candidate foods by weighted joint GI and neurobehavioral risk.
    """

    model: JointSymptomRiskModel
    alpha: float = 0.5
    family_risk_threshold: float = 0.05
    food_risk_threshold: float = 0.6
    safe_risk_threshold: float = 0.35
    high_risk_families_gi: set[str] = field(default_factory=set)
    high_risk_families_mh: set[str] = field(default_factory=set)
    high_risk_families_cross_domain: set[str] = field(default_factory=set)
    high_risk_foods: set[str] = field(default_factory=set)
    likely_safe_foods: set[str] = field(default_factory=set)
    preferred_safe_foods: set[str] = field(default_factory=set)
    rollout_horizon: int = 1
    llm_top_k: int = 5
    temporal_proxy_min_range: float = 0.03
    temporal_proxy_max_weight: float = 0.35
    anchor_family_retention_weight: float = 0.2
    use_anchor_delta_objective: bool = True

    @staticmethod
    def _clip01(value: float) -> float:
        return max(0.0, min(1.0, value))

    def _temporal_proxy_objective(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
    ) -> float | None:
        context_values = context.values if context is not None else {}
        if context_values.get("cohort_ai4fooddb_temporal", 0.0) < 0.5:
            return None
        compounds = food.compounds

        def normalized(value: float, denominator: float) -> float:
            return self._clip01(value / max(denominator, 1e-9))

        water_norm = normalized(
            compounds.get("water_ml", 0.0)
            + 1000.0 * compounds.get("water", 0.0)
            + 0.5 * compounds.get("other_beverages_ml", 0.0),
            3000.0,
        )
        activity_norm = normalized(
            compounds.get("avg_daily_steps", context_values.get("avg_daily_steps", 0.0)),
            10000.0,
        )
        calories_norm = normalized(compounds.get("avg_daily_calories", 0.0), 2500.0)
        meals_norm = normalized(compounds.get("meals_per_day", 0.0), 4.0)
        appetite_norm = normalized(compounds.get("appetite_score", 0.0), 5.0)
        alcohol_norm = normalized(
            compounds.get("alcohol_units_midpoint", compounds.get("alcohol", 0.0)),
            10.0,
        )
        sugar_norm = normalized(compounds.get("sugar", 0.0), 5.0)
        fat_norm = normalized(compounds.get("total_fat", 0.0), 4.0)
        caffeine_norm = normalized(compounds.get("caffeine", 0.0), 2.0)
        fiber_norm = normalized(compounds.get("fiber", 0.0), 5.0)
        stress_norm = normalized(context_values.get("daily_stress_score", 0.0), 100.0)
        sleep_quality = context_values.get("sleep_quality_score", 0.0)
        poor_sleep = 1.0 - normalized(sleep_quality, 100.0) if sleep_quality > 0.0 else 0.6
        sleep_debt = self._clip01((420.0 - context_values.get("minutes_asleep", 420.0)) / 180.0)

        constipation = self._clip01(
            0.20 * previous_symptoms.gi.get("constipation", 0.0)
            + 0.22 * (1.0 - water_norm)
            + 0.16 * (1.0 - activity_norm)
            + 0.14 * (1.0 - fiber_norm)
            + 0.10 * poor_sleep
            + 0.08 * sleep_debt
            + 0.05 * stress_norm
            + 0.05 * (1.0 - meals_norm)
        )
        diarrhea = self._clip01(
            0.20 * previous_symptoms.gi.get("diarrhea", 0.0)
            + 0.18 * stress_norm
            + 0.12 * sugar_norm
            + 0.10 * fat_norm
            + 0.10 * alcohol_norm
            + 0.07 * caffeine_norm
            + 0.08 * calories_norm
            + 0.05 * appetite_norm
        )
        urgency = self._clip01(0.65 * diarrhea + 0.15 * stress_norm + 0.10 * caffeine_norm + 0.10 * appetite_norm)
        abnormal = max(constipation, diarrhea)
        irregularity = max(
            0.20 * previous_symptoms.gi.get("bowel_frequency_irregular", 0.0),
            constipation,
            diarrhea,
            abs(constipation - diarrhea),
            0.15 * (1.0 - meals_norm),
        )
        return sum((constipation, diarrhea, urgency, abnormal, irregularity)) / 5.0

    def score_candidate(
        self,
        food: FoodItem,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
    ) -> CandidateFoodScore:
        rollout = self.model.rollout_do_risk(
            [food] * max(self.rollout_horizon, 1),
            previous_symptoms,
            context,
            history=history,
        )
        risk = rollout[0]
        gi_total = sum(step.aggregate()[0] for step in rollout) / len(rollout)
        mh_total = sum(step.aggregate()[1] for step in rollout) / len(rollout)
        objective = self.alpha * gi_total + (1.0 - self.alpha) * mh_total
        family_exposures = self.model.knowledge_graph.family_exposures(food)
        pathway_activations = self.model.knowledge_graph.pathway_activations(food)
        return CandidateFoodScore(
            food=food,
            risk=risk,
            objective=objective,
            family_exposures=family_exposures,
            pathway_activations=pathway_activations,
        )

    def _apply_temporal_proxy_backstop(
        self,
        ranked_all: list[CandidateFoodScore],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
    ) -> list[CandidateFoodScore]:
        if not ranked_all:
            return ranked_all
        proxy_values = {
            score.food.food_id: self._temporal_proxy_objective(score.food, previous_symptoms, context)
            for score in ranked_all
        }
        usable_proxy_values = [value for value in proxy_values.values() if value is not None]
        if not usable_proxy_values:
            return ranked_all
        model_values = [score.objective for score in ranked_all]
        model_range = max(model_values) - min(model_values)
        if model_range >= self.temporal_proxy_min_range:
            return ranked_all
        collapse_ratio = 1.0 - (model_range / max(self.temporal_proxy_min_range, 1e-9))
        proxy_weight = self.temporal_proxy_max_weight * self._clip01(collapse_ratio)
        if proxy_weight <= 0.0:
            return ranked_all
        adjusted = []
        for score in ranked_all:
            proxy_objective = proxy_values.get(score.food.food_id)
            if proxy_objective is None:
                adjusted.append(score)
                continue
            adjusted.append(
                replace(
                    score,
                    objective=(1.0 - proxy_weight) * score.objective + proxy_weight * proxy_objective,
                )
            )
        return adjusted

    def _apply_anchor_delta_objective(
        self,
        ranked_all: list[CandidateFoodScore],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        history: list[PatientObservation] | None = None,
    ) -> list[CandidateFoodScore]:
        if not self.use_anchor_delta_objective or not ranked_all or not history:
            return ranked_all
        anchor_food = history[-1].food
        anchor_score = self.score_candidate(
            anchor_food,
            previous_symptoms,
            context,
            history=history,
        )
        anchor_contributions = self.model.estimate_family_contributions(
            anchor_food,
            previous_symptoms,
            context,
            history=history,
        )
        previous_joint_burden = (
            sum(previous_symptoms.gi.values()) / max(len(previous_symptoms.gi), 1)
            + sum(previous_symptoms.mh.values()) / max(len(previous_symptoms.mh), 1)
        )
        adjusted: list[CandidateFoodScore] = []
        for score in ranked_all:
            retained_anchor_risk = sum(
                max(gi_delta, mh_delta) * score.family_exposures.get(family, 0.0)
                for family, (gi_delta, mh_delta) in anchor_contributions.items()
            )
            adjusted.append(
                replace(
                    score,
                    objective=(
                        (score.objective - anchor_score.objective)
                        + self.anchor_family_retention_weight * previous_joint_burden * retained_anchor_risk
                    ),
                )
            )
        return adjusted

    def recommend(
        self,
        candidate_foods: list[FoodItem],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        llm_client: FrozenHuggingFaceRecommendationClient | None = None,
    ) -> Recommendation:
        ranked_all = sorted(
            (self.score_candidate(food, previous_symptoms, context, history=history) for food in candidate_foods),
            key=lambda score: score.objective,
        )
        ranked_all = sorted(
            self._apply_temporal_proxy_backstop(ranked_all, previous_symptoms, context),
            key=lambda score: score.objective,
        )
        ranked_all = sorted(
            self._apply_anchor_delta_objective(ranked_all, previous_symptoms, context, history=history),
            key=lambda score: score.objective,
        )
        disallowed_families = (
            self.high_risk_families_gi
            | self.high_risk_families_mh
            | self.high_risk_families_cross_domain
        )
        ranked = [
            score
            for score in ranked_all
            if not (set(score.family_exposures) & disallowed_families)
        ] or ranked_all
        for score in ranked:
            self.update_memory(score, previous_symptoms, context, history=history)
        substitutions = self.suggest_substitutions(ranked, previous_symptoms, context, history=history)
        chosen = ranked[0]
        selection_source = "model"
        llm_rationale: str | None = None
        if llm_client is not None and llm_client.available():
            llm_choice, llm_rationale = self._choose_with_llm(
                ranked,
                previous_symptoms,
                context,
                substitutions,
                llm_client,
                history=history,
            )
            if llm_choice is not None:
                chosen = llm_choice
                selection_source = "llm"
        explanation = self._build_explanation(chosen, previous_symptoms, context, history=history)
        return Recommendation(
            chosen_food=chosen.food,
            ranked_candidates=ranked,
            explanation=explanation,
            substitutions=substitutions,
            selection_source=selection_source,
            llm_rationale=llm_rationale,
        )

    def _habitual_foods(self, history: list[PatientObservation] | None) -> list[str]:
        if not history:
            return []
        counts: dict[str, int] = {}
        for observation in history:
            counts[observation.food.name] = counts.get(observation.food.name, 0) + 1
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        return [name for name, _count in ranked[:5]]

    def _llm_selection_payload(
        self,
        ranked_candidates: list[CandidateFoodScore],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        substitutions: list[FoodSubstitution],
        history: list[PatientObservation] | None = None,
        top_k: int | None = None,
    ) -> dict[str, object]:
        candidates = ranked_candidates[:max(self.llm_top_k if top_k is None else top_k, 1)]
        candidate_payload = []
        for rank, score in enumerate(candidates, start=1):
            gi_risk, mh_risk = score.risk.aggregate()
            family_contributions = self.model.estimate_family_contributions(score.food, previous_symptoms, context, history=history)
            candidate_payload.append(
                {
                    "rank": rank,
                    "food_id": score.food.food_id,
                    "food_name": score.food.name,
                    "objective": round(score.objective, 6),
                    "gi_risk": round(gi_risk, 6),
                    "mh_risk": round(mh_risk, 6),
                    "family_exposures": score.family_exposures,
                    "pathway_activations": score.pathway_activations,
                    "family_contributions": {
                        family: {"gi_delta": round(gi_delta, 6), "mh_delta": round(mh_delta, 6)}
                        for family, (gi_delta, mh_delta) in family_contributions.items()
                    },
                }
            )
        return {
            "recent_gi_history": previous_symptoms.gi,
            "recent_mh_history": previous_symptoms.mh,
            "habitual_foods": self._habitual_foods(history),
            "memory": {
                "high_risk_families_gi": sorted(self.high_risk_families_gi),
                "high_risk_families_mh": sorted(self.high_risk_families_mh),
                "high_risk_families_cross_domain": sorted(self.high_risk_families_cross_domain),
                "high_risk_foods": sorted(self.high_risk_foods),
                "likely_safe_foods": sorted(self.likely_safe_foods),
                "preferred_safe_foods": sorted(self.preferred_safe_foods),
            },
            "substitutions": [
                {
                    "source_food": item.source_food.name,
                    "alternative_food": item.alternative_food.name,
                    "removed_families": item.removed_families,
                    "gi_risk_delta": round(item.gi_risk_delta, 6),
                    "mh_risk_delta": round(item.mh_risk_delta, 6),
                    "rationale": item.rationale,
                }
                for item in substitutions
            ],
            "candidates": candidate_payload,
            "selection_rules": [
                "Prefer lower joint GI and stress risk.",
                "Avoid foods that match high-risk families or previously high-risk foods when possible.",
                "Prefer foods compatible with the patient's habitual foods only when risk is comparable.",
                "Return valid JSON with keys chosen_food_id and rationale.",
            ],
            "context": context.values if context is not None else {},
        }

    def build_llm_selection_prompt(
        self,
        ranked_candidates: list[CandidateFoodScore],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        substitutions: list[FoodSubstitution],
        history: list[PatientObservation] | None = None,
    ) -> str:
        payload = self._llm_selection_payload(
            ranked_candidates,
            previous_symptoms,
            context,
            substitutions,
            history=history,
        )
        return "\n".join(
            [
                "Choose the best food recommendation from the candidate set.",
                "Use the candidate risks, risky/safe memory, habitual foods, and substitutions.",
                "Respond with JSON only: {\"chosen_food_id\": \"...\", \"rationale\": \"...\"}",
                json.dumps(payload, indent=2, sort_keys=True),
            ]
        )

    def _choose_with_llm(
        self,
        ranked_candidates: list[CandidateFoodScore],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None,
        substitutions: list[FoodSubstitution],
        llm_client: FrozenHuggingFaceRecommendationClient,
        history: list[PatientObservation] | None = None,
    ) -> tuple[CandidateFoodScore | None, str | None]:
        prompt = self.build_llm_selection_prompt(
            ranked_candidates,
            previous_symptoms,
            context,
            substitutions,
            history=history,
        )
        chosen_food_id, rationale = llm_client.choose_food(
            prompt,
            [score.food.food_id for score in ranked_candidates[:max(self.llm_top_k, 1)]],
        )
        if chosen_food_id is None:
            return None, rationale or None
        for score in ranked_candidates:
            if score.food.food_id == chosen_food_id:
                return score, rationale or None
        return None, rationale or None

    def update_memory(
        self,
        score: CandidateFoodScore,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
    ) -> None:
        gi_total, mh_total = score.risk.aggregate()
        if max(gi_total, mh_total) >= self.food_risk_threshold:
            self.high_risk_foods.add(score.food.food_id)
        if max(gi_total, mh_total) <= self.safe_risk_threshold:
            self.likely_safe_foods.add(score.food.food_id)
            self.preferred_safe_foods.add(score.food.food_id)

        contributions = self.model.estimate_family_contributions(
            score.food,
            previous_symptoms,
            context,
            history=history,
        )
        for family, (gi_delta, mh_delta) in contributions.items():
            if gi_delta >= self.family_risk_threshold:
                self.high_risk_families_gi.add(family)
            if mh_delta >= self.family_risk_threshold:
                self.high_risk_families_mh.add(family)
            if gi_delta >= self.family_risk_threshold and mh_delta >= self.family_risk_threshold / 2:
                self.high_risk_families_cross_domain.add(family)

    def build_llm_payload(
        self,
        score: CandidateFoodScore,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
    ) -> dict[str, object]:
        gi_total, mh_total = score.risk.aggregate()
        family_contributions = self.model.estimate_family_contributions(score.food, previous_symptoms, context)
        return {
            "food_id": score.food.food_id,
            "food_name": score.food.name,
            "gi_risk": gi_total,
            "mh_risk": mh_total,
            "family_exposures": score.family_exposures,
            "pathway_activations": score.pathway_activations,
            "family_contributions": {
                family: {"gi_delta": gi_delta, "mh_delta": mh_delta}
                for family, (gi_delta, mh_delta) in family_contributions.items()
            },
            "recent_gi_history": previous_symptoms.gi,
            "recent_mh_history": previous_symptoms.mh,
            "memory": {
                "high_risk_families_gi": sorted(self.high_risk_families_gi),
                "high_risk_families_mh": sorted(self.high_risk_families_mh),
                "high_risk_families_cross_domain": sorted(self.high_risk_families_cross_domain),
                "high_risk_foods": sorted(self.high_risk_foods),
                "likely_safe_foods": sorted(self.likely_safe_foods),
                "preferred_safe_foods": sorted(self.preferred_safe_foods),
            },
        }

    def suggest_substitutions(
        self,
        ranked_candidates: list[CandidateFoodScore],
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
        top_k: int = 3,
    ) -> list[FoodSubstitution]:
        if not ranked_candidates:
            return []
        best = ranked_candidates[0]
        substitutions: list[FoodSubstitution] = []
        best_gi, best_mh = best.risk.aggregate()
        for candidate in ranked_candidates[1:]:
            candidate_gi, candidate_mh = candidate.risk.aggregate()
            contributions = self.model.estimate_family_contributions(candidate.food, previous_symptoms, context, history=history)
            removed_families = [
                family
                for family, (gi_delta, mh_delta) in contributions.items()
                if gi_delta >= self.family_risk_threshold or mh_delta >= self.family_risk_threshold
            ]
            if not removed_families:
                continue
            substitutions.append(
                FoodSubstitution(
                    source_food=candidate.food,
                    alternative_food=best.food,
                    removed_families=sorted(removed_families),
                    gi_risk_delta=candidate_gi - best_gi,
                    mh_risk_delta=candidate_mh - best_mh,
                    rationale=(
                        f"Replace {candidate.food.name} with {best.food.name} to avoid "
                        f"{', '.join(sorted(removed_families)[:3])} while lowering joint risk."
                    ),
                )
            )
            if len(substitutions) >= top_k:
                break
        return substitutions

    def build_llm_prompt(
        self,
        recommendation: Recommendation,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
    ) -> str:
        chosen_score = next(
            (
                score
                for score in recommendation.ranked_candidates
                if score.food.food_id == recommendation.chosen_food.food_id
            ),
            recommendation.ranked_candidates[0],
        )
        payload = self.build_llm_payload(chosen_score, previous_symptoms, context)
        substitution_lines = [
            f"- swap {item.source_food.name} -> {item.alternative_food.name}: {item.rationale}"
            for item in recommendation.substitutions
        ] or ["- no higher-risk candidates required substitution"]
        return "\n".join(
            [
                "You are generating a patient-facing gut-brain dietary recommendation.",
                f"Recommended food: {payload['food_name']}",
                f"Predicted GI risk: {payload['gi_risk']:.3f}",
                f"Predicted stress risk: {payload['mh_risk']:.3f}",
                f"Recent GI history: {payload['recent_gi_history']}",
                f"Recent stress history: {payload['recent_mh_history']}",
                f"High-risk GI families: {', '.join(payload['memory']['high_risk_families_gi']) or 'none'}",
                f"High-risk stress-linked families: {', '.join(payload['memory']['high_risk_families_mh']) or 'none'}",
                "Substitutions:",
                *substitution_lines,
                "Write a concise explanation covering both GI and stress risk.",
            ]
        )

    def _build_explanation(
        self,
        score: CandidateFoodScore,
        previous_symptoms: SymptomState,
        context: ContextFeatures | None = None,
        history: list[PatientObservation] | None = None,
    ) -> str:
        top_families = sorted(
            score.family_exposures.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:3]
        top_pathways = sorted(
            score.pathway_activations.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:2]
        family_summary = ", ".join(
            f"{family}={value:.2f}" for family, value in top_families
        ) or "no mapped compound families"
        pathway_summary = ", ".join(
            f"{pathway}={value:.2f}" for pathway, value in top_pathways
        ) or "no pathway signal"

        gi_total, mh_total = score.risk.aggregate()
        contributions = self.model.estimate_family_contributions(score.food, previous_symptoms, context, history=history)
        cross_domain = [
            family
            for family, (gi_delta, mh_delta) in contributions.items()
            if gi_delta >= self.family_risk_threshold and mh_delta >= self.family_risk_threshold / 2
        ]
        coupling_text = (
            f" Cross-domain risk families: {', '.join(sorted(cross_domain)[:3])}."
            if cross_domain
            else ""
        )

        return (
            f"{score.food.name} has the lowest weighted joint risk among the candidates. "
            f"Estimated GI risk={gi_total:.3f}, stress risk={mh_total:.3f}. "
            f"Dominant mapped families: {family_summary}. "
            f"Top pathways: {pathway_summary}.{coupling_text}"
        )
