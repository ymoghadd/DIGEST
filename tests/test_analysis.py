import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gbdt.analysis import (
    _build_test_recommendation_report,
    _plot_losses,
    _write_epoch_loss_log,
    split_by_patient,
    train_with_curves,
)
from gbdt.knowledge_graph import MechanisticKnowledgeGraph
from gbdt.schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState


def _trajectories() -> list[PatientTrajectory]:
    items: list[PatientTrajectory] = []
    for index in range(10):
        high_risk = index % 2 == 0
        items.append(
            PatientTrajectory(
                patient_id=f"u{index}",
                observations=[
                    PatientObservation(
                        time_index=1,
                        food=FoodItem(f"f{index}a", "meal1", {"lactose": 2.0 if high_risk else 0.2, "epa": 0.2 if high_risk else 1.0}),
                        symptoms=SymptomState(
                            gi={"bloating": 1.0 if high_risk else 0.0},
                            mh={"anxiety": 1.0 if high_risk else 0.0},
                        ),
                        context=ContextFeatures(values={"stress": 1.0 if high_risk else 0.1}),
                    ),
                    PatientObservation(
                        time_index=2,
                        food=FoodItem(f"f{index}b", "meal2", {"lactose": 1.8 if high_risk else 0.1, "epa": 0.1 if high_risk else 1.2}),
                        symptoms=SymptomState(
                            gi={"bloating": 1.0 if high_risk else 0.0},
                            mh={"anxiety": 1.0 if high_risk else 0.0},
                        ),
                        context=ContextFeatures(values={"stress": 1.0 if high_risk else 0.1}),
                    ),
                ],
            )
        )
    return items


def _knowledge_graph() -> MechanisticKnowledgeGraph:
    return MechanisticKnowledgeGraph(
        compound_to_family={"lactose": {"fodmap": 1.0}, "epa": {"omega3": 1.0}},
        family_to_pathway={"fodmap": {"osmotic_load": 1.0}, "omega3": {"anti_inflammatory": 1.0}},
    )


class AnalysisTest(unittest.TestCase):
    def test_split_by_patient_uses_70_20_10(self) -> None:
        split = split_by_patient(_trajectories())
        self.assertEqual(len(split.train), 7)
        self.assertEqual(len(split.validation), 2)
        self.assertEqual(len(split.test), 1)

    def test_train_with_curves_and_artifacts(self) -> None:
        trajectories = _trajectories()
        split = split_by_patient(trajectories)
        model, curve = train_with_curves(split.train, split.validation, split.test, _knowledge_graph(), epochs=4)

        self.assertGreaterEqual(len(curve.epochs), 1)
        self.assertLessEqual(len(curve.epochs), 4)
        self.assertEqual(len(curve.train_loss), len(curve.epochs))
        self.assertGreaterEqual(curve.best_epoch, 1)
        self.assertTrue(
            all(
                later <= earlier + 1e-9
                for earlier, later in zip(curve.validation_loss, curve.validation_loss[1:], strict=False)
            )
        )
        if curve.stopped_early:
            self.assertLess(len(curve.epochs), 4)

        with tempfile.TemporaryDirectory() as tmpdir:
            loss_plot = _plot_losses(curve, Path(tmpdir))
            loss_log = _write_epoch_loss_log(curve, Path(tmpdir))
            report = _build_test_recommendation_report(model, split.test, Path(tmpdir), llm_client=None, max_patients=1)

            self.assertTrue(loss_plot.exists())
            self.assertTrue(loss_log.exists())
            self.assertIn("epoch\ttrain_loss\tvalidation_loss\ttest_loss\tis_best_epoch", loss_log.read_text())
            self.assertTrue(report.exists())


if __name__ == "__main__":
    unittest.main()
