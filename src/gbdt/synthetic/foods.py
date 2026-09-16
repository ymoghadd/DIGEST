"""Small, deliberately non-biological C -> G -> P graph."""
from ..knowledge_graph import MechanisticKnowledgeGraph
from ..schemas import FoodItem


def food_graph() -> MechanisticKnowledgeGraph:
    return MechanisticKnowledgeGraph(
        compound_to_family={"synthetic_c1": {"synthetic_g1": 1.0},
                            "synthetic_c2": {"synthetic_g2": 1.0}},
        family_to_pathway={"synthetic_g1": {"synthetic_p1": 1.0},
                           "synthetic_g2": {"synthetic_p2": 1.0}},
        pathway_to_domain={"synthetic_p1": {"gi": 1.0, "mh": 0.0},
                           "synthetic_p2": {"gi": 0.0, "mh": 1.0}},
    )


def food_library() -> list[FoodItem]:
    # Include mixed-support candidates with distinct GI/MH tradeoffs; avoid a zero-exposure control,
    # which would alias a direct term with the sum of mediated terms.
    doses = [(0.5, 0.5), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (0.3, 0.7), (0.7, 0.3)]
    return [FoodItem(f"synthetic_food_{i}", f"Synthetic food {i}",
                     {"synthetic_c1": a, "synthetic_c2": b})
            for i, (a, b) in enumerate(doses)]
