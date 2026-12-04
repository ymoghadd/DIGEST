import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from digest.data_sources import (  # noqa: E402
    AccessMode,
    default_data_root,
    download_dataset,
    extract_ibs_multi_omics_patient_ids,
    get_dataset,
    list_datasets,
    load_ai4fooddb_population_dataset,
    load_ai4fooddb_temporal_population_dataset,
    load_augmented_population_dataset,
    load_flaredown_population_dataset,
    load_ibs_multi_omics_population_dataset,
    public_downloadable_datasets,
    render_download_guide,
    stage_dataset,
    write_catalog_json,
    write_ibs_multi_omics_split_manifest,
)
from digest.schemas import ContextFeatures, FoodItem, PatientObservation, PatientTrajectory, SymptomState  # noqa: E402


class DataSourcesTest(unittest.TestCase):
    def _write_minimal_xlsx(self, path: Path, sheet_name: str, rows: list[list[str]]) -> None:
        shared_strings: list[str] = []
        shared_index: dict[str, int] = {}

        def shared_id(value: str) -> int:
            if value not in shared_index:
                shared_index[value] = len(shared_strings)
                shared_strings.append(value)
            return shared_index[value]

        sheet_rows: list[str] = []
        for row_number, row in enumerate(rows, start=1):
            cells: list[str] = []
            for column_number, value in enumerate(row, start=1):
                column_letter = chr(ord("A") + column_number - 1)
                if value == "":
                    continue
                index = shared_id(str(value))
                cells.append(f'<c r="{column_letter}{row_number}" t="s"><v>{index}</v></c>')
            sheet_rows.append(f'<row r="{row_number}">{"".join(cells)}</row>')

        workbook_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets>'
            "</workbook>"
        )
        workbook_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/>'
            "</Relationships>"
        )
        content_types_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '<Override PartName="/xl/sharedStrings.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
            "</Types>"
        )
        root_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/>'
            "</Relationships>"
        )
        shared_strings_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            f'count="{len(shared_strings)}" uniqueCount="{len(shared_strings)}">'
            + "".join(f"<si><t>{value}</t></si>" for value in shared_strings)
            + "</sst>"
        )
        sheet_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(sheet_rows)}</sheetData>'
            "</worksheet>"
        )

        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("[Content_Types].xml", content_types_xml)
            archive.writestr("_rels/.rels", root_rels_xml)
            archive.writestr("xl/workbook.xml", workbook_xml)
            archive.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
            archive.writestr("xl/sharedStrings.xml", shared_strings_xml)
            archive.writestr("xl/worksheets/sheet1.xml", sheet_xml)

    def _write_ai4fooddb_fixture(self, root: Path) -> None:
        (root / "DS1_AnthropometricMeasurements").mkdir(parents=True, exist_ok=True)
        (root / "DS2_LifestyleHealth").mkdir(parents=True, exist_ok=True)
        (root / "DS4_Biomarkers").mkdir(parents=True, exist_ok=True)
        (root / "DS7_PhysicalActivity" / "additional_physical_activity_data").mkdir(parents=True, exist_ok=True)
        (root / "DS8_SleepActivity").mkdir(parents=True, exist_ok=True)
        (root / "DS9_EmotionalState").mkdir(parents=True, exist_ok=True)

        (root / "participant_information.csv").write_text(
            "\n".join(
                [
                    "id,group,age,sex,usual_weight_kg,weight_5years_kg,height_cm,intervention_diet_kcal,finished_intervention",
                    "A4F_00001,1,52,Female,84,79,165,1800,1",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "DS1_AnthropometricMeasurements" / "anthropometrics.csv").write_text(
            "\n".join(
                [
                    "id,visit,period,current_weight_kg,bmi_kg_m2,fat_mass_perc,muscle_mass_perc,visceral_fat_level,basal_metabolism,waist_cm,hip_cm",
                    "A4F_00001,0,0,84,30,0.30,0.31,12,1500,98,105",
                    "A4F_00001,2,0,80,29,0.28,0.33,10,1490,94,102",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "DS2_LifestyleHealth" / "health.csv").write_text(
            "\n".join(
                [
                    "id,oral_contraceptive,ring_contraceptive,antidepressants,antiacids,antihistamines,antiinflamatory,iron,calcium,antihypertensives,thyroid_hormone,antibiotics,other_medication,no_medication,hyperthyroidism,hypothyroidism,hypercholesterolemia,triglyceridemia,hypertension,depression,diabetes,lactose_intolerance,other_illness,no_illness,menopause",
                    "A4F_00001,0,0,1,1,0,0,0,0,0,0,0,0,0,0,0,1,0,1,1,0,0,0,0,1",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "DS2_LifestyleHealth" / "lifestyle.csv").write_text(
            "\n".join(
                [
                    "id,appetite,daily_meals,meals_weekdays_out,meals_weekdays_home,meals_weekend_out,meals_weekend_home,defecation,urination,water_ml,others_ml,cigarettes_day,cigars_day,pipe_day,alcohol,fermented_perc,distilled_perc,exercise,stress,anxiety,depression,eating_disorder,others_psychological,no_psychological,sleep_weekdays,sleep_weekend,insomnia,somnolence",
                    "A4F_00001,4,3,1,2,1,2,every_two,>5,1500,250,0,0,0,5-10,1,0,3,1,1,1,0,0,0,6,7,1,1",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "DS4_Biomarkers" / "biomarkers.csv").write_text(
            "\n".join(
                [
                    "id,visit,leukocytes_10e3_ul,plats_10e3_ul,lympho_10e3_ul,mono_10e3_ul,seg_10e3_ul,eos_10e3_ul,baso_10e3_ul,erythrocytes_10e6_ul,hgb_g_dl,hematocrit_perc,mcv_fl,mpv_fl,mch_pg,mchc_g_dl,rdw_perc,lympho_perc,mono_perc,seg_perc,eos_perc,baso_perc,hba1c_perc,hba1ifcc_mmol_mol,insulin_uui_ml,homa,glu_mg_dl,chol_mg_dl,tri_mg_dl,hdl_mg_dl,ldl_mg_dl,homocysteine_umol_l,alb_g_dl,prealbumin_mg_dl,crp_mg_dl,igg_mg_dl,iga_mg_dl,igm_mg_dl,ige_ui_ml,tnf_a_ui_ml,adiponectin_ug_ml",
                    "A4F_00001,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,5.9,0,0,0,102,210,150,55,120,0,0,0,0.4,0,0,0,0,0,0",
                    "A4F_00001,3,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,5.5,0,0,0,94,190,120,60,110,0,0,0,0.2,0,0,0,0,0,0",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "DS7_PhysicalActivity" / "additional_physical_activity_data" / "A4F_00001_additional_physical_activity_data.csv").write_text(
            "\n".join(
                [
                    "timestamp,resting_heart_rate,altitude,calories,steps,distance,minutes_below_default_zone_1,minutes_in_default_zone_1,minutes_in_default_zone_2,minutes_in_default_zone_3",
                    "2022-06-01 00:00:00+02:00,60,0,2000,5000,400000,500,90,10,2",
                    "2022-06-02 00:00:00+02:00,58,0,2200,7000,500000,450,100,20,5",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "DS8_SleepActivity" / "OviedoSleepQuestionnaire.csv").write_text(
            "\n".join(
                [
                    "id,visit,1_satisfaction_sleep,2_1_initiate_sleep,2_2_remain_asleep,2_3_restorative_sleep,2_4_usual_waking_up,2_5_excessive_somnolence,3_fall_asleep,4_wake_up_night,5_wake_up_earlier,6a_hours_sleep,6b_hours_bed,6c_sleep_efficiency,7_tiredness_not_sleep,8_somnolence_days,9_somnolence_effects,10a_snoring,10b_snoring_suffocation,10c_leg_movements,10d_nightmares,10e_others,11_sleep_aids,sleep_satisfaction_score,insomnia_score,somnolence_score,total_score",
                    "A4F_00001,1,3,2,2,3,3,2,1,2,1,6,7,1,2,1,1,0,0,0,0,0,0,3,14,4,21",
                    "A4F_00001,2,4,1,1,2,2,1,1,1,1,7,7,1,1,1,1,0,0,0,0,0,0,4,10,2,16",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "DS9_EmotionalState" / "DASS-21.csv").write_text(
            "\n".join(
                [
                    "id,visit,1_wind_down,2_mouth_dryness,3_no_positive_feelings,4_difficulty_breathing,5_no_initiative,6_overreact,7_trembling,8_nervous_energy,9_panic,10_no_prospects,11_agitation,12_no_relax,13_downhearted,14_intolerance,15_close_to_panic,16_no_enthusiasm,17_selfworth,18_touchy,19_heart,20_scared,21_meaningless,depression_score,stress_score,anxiety_score,total_score",
                    "A4F_00001,1,0,0,1,0,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,0,1,8,7,3,18",
                    "A4F_00001,2,0,0,1,0,1,0,0,1,0,1,1,0,1,0,0,1,1,0,0,0,1,5,4,2,11",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    def _write_foodnextdb_fixture(self, root: Path) -> None:
        participant_root = root / "A4F_00001"
        participant_root.mkdir(parents=True, exist_ok=True)
        (participant_root / "A4F_00001_timestamps.csv").write_text(
            "\n".join(
                [
                    "id,timestamp,original_timestamp_validity",
                    "A4F_00001_0000.jpg,2022-06-01 08:00:00+02:00,True",
                    "A4F_00001_0001.jpg,2022-06-01 13:00:00+02:00,True",
                    "A4F_00001_0002.jpg,2022-06-02 19:00:00+02:00,True",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (participant_root / "A4F_00001_labeled_data.csv").write_text(
            "\n".join(
                [
                    "id,id_labeler,category,subcategory,cooking_style",
                    "A4F_00001_0000.jpg,1,Vegetables and Fruits,Fruits,Fresh",
                    "A4F_00001_0001.jpg,1,Cereals and Legumes,Whole Grains,None",
                    "A4F_00001_0002.jpg,1,Beverages,Alcoholic Beverages,None",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    def _write_flaredown_fixture(self, path: Path) -> None:
        path.write_text(
            "\n".join(
                [
                    "user_id,age,sex,country,checkin_date,trackable_id,trackable_type,trackable_name,trackable_value",
                    "u_gi,32,female,US,2024-01-01,1,Condition,IBS,0",
                    "u_gi,32,female,US,2024-01-01,2,Food,Coffee,1",
                    "u_gi,32,female,US,2024-01-01,3,Tag,stressed,1",
                    "u_gi,32,female,US,2024-01-01,4,Symptom,diarrhea,3",
                    "u_gi,32,female,US,2024-01-01,5,Symptom,anxiety,2",
                    "u_gi,32,female,US,2024-01-02,6,Food,Banana,1",
                    "u_gi,32,female,US,2024-01-02,7,Tag,good sleep,1",
                    "u_gi,32,female,US,2024-01-02,8,Symptom,constipation,1",
                    "u_gi,32,female,US,2024-01-02,9,Symptom,depression,4",
                    "u_other,29,male,US,2024-01-01,10,Condition,Depression,0",
                    "u_other,29,male,US,2024-01-01,11,Food,Tea,1",
                    "u_other,29,male,US,2024-01-02,12,Symptom,anxiety,1",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    def test_catalog_contains_expected_dataset(self) -> None:
        record = get_dataset("uk_biobank")
        self.assertEqual(record.access_mode, AccessMode.APPLICATION_REQUIRED)
        self.assertIn("apply-for-access", record.source_url)

    def test_public_downloadables_include_open_food_facts(self) -> None:
        slugs = {record.slug for record in public_downloadable_datasets()}
        self.assertIn("open_food_facts", slugs)
        self.assertIn("ai4fooddb", slugs)
        self.assertIn("foodon", slugs)

    def test_render_download_guide_mentions_manual_mode(self) -> None:
        guide = render_download_guide("nhanes_diet_bowel_health")
        self.assertIn("public_manual", guide)
        self.assertIn("BHQ", guide)

    def test_catalog_reflects_consolidated_scope(self) -> None:
        slugs = {record.slug for record in list_datasets()}
        self.assertIn("foodatlas", slugs)
        self.assertIn("foodb", slugs)
        self.assertIn("ai4fooddb", slugs)
        self.assertNotIn("ctd", slugs)
        self.assertNotIn("hmdb", slugs)
        self.assertNotIn("usda_fooddata_central", slugs)
        self.assertNotIn("phenol_explorer", slugs)
        self.assertNotIn("adhd_diet_ema", slugs)
        self.assertNotIn("match_ema", slugs)
        self.assertNotIn("foodnextdb", slugs)
        self.assertNotIn("ai4fooddb_gut_microbiome", slugs)
        self.assertNotIn("bile_acid_ibs_2021", slugs)

    def test_write_catalog_json_creates_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = write_catalog_json(Path(tmpdir) / "catalog.json")
            self.assertTrue(path.exists())
            self.assertIn("catalog.json", str(path))

    def test_download_dataset_uses_urlretrieve_for_public_direct_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_file = Path(tmpdir) / "foodon.owl"

            def fake_urlretrieve(url: str, destination: Path) -> tuple[str, None]:
                Path(destination).write_text(f"downloaded from {url}\n")
                return str(destination), None

            with patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve):
                result = download_dataset("foodon", tmpdir)

            self.assertEqual(result, output_file)
            self.assertTrue(result.exists())

    def test_download_dataset_rejects_manual_sources(self) -> None:
        with self.assertRaises(ValueError):
            download_dataset("uk_biobank", "data")

    def test_stage_dataset_downloads_public_direct_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            expected = Path(tmpdir) / "foodon" / "foodon.owl"

            def fake_urlretrieve(url: str, destination: Path) -> tuple[str, None]:
                Path(destination).write_text(f"downloaded from {url}\n")
                return str(destination), None

            with patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve):
                result = stage_dataset("foodon", tmpdir)

            self.assertTrue(result.downloaded)
            self.assertEqual(result.destination, expected)

    def test_extract_ibs_multi_omics_patient_ids_resolves_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._write_minimal_xlsx(
                root / "metadata.xlsx",
                "meta",
                [
                    ["SubjectID", "ID_on_tube", "SampleID"],
                    ["10007539", "41", "41.T.0"],
                    ["10007540", "42", "42.T.0"],
                ],
            )
            self._write_minimal_xlsx(
                root / "microbiome.xlsx",
                "taxa",
                [
                    ["#OTUID", "41.T.0", "42.T.0", "43.T.0"],
                    ["otu1", "1", "2", "3"],
                ],
            )

            patient_ids = extract_ibs_multi_omics_patient_ids(root)

            self.assertEqual(patient_ids, ["10007539", "10007540", "43"])

    def test_write_ibs_multi_omics_split_manifest_uses_patient_level_holdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "ibs"
            root.mkdir(parents=True, exist_ok=True)
            trajectories = [
                PatientTrajectory(
                    patient_id=f"ibs_multi_omics::{patient_id}",
                    observations=[
                        PatientObservation(
                            time_index=1,
                            food=FoodItem(f"{patient_id}-0", "baseline", {"marker": 1.0}),
                            symptoms=SymptomState(gi={"bloating": 0.0}, mh={"stress_level": 0.0}),
                            context=ContextFeatures(values={"ibs_healthy": 1.0 if patient_id == '10007539' else 0.0}),
                        ),
                        PatientObservation(
                            time_index=2,
                            food=FoodItem(f"{patient_id}-1", "followup", {"marker": 1.0}),
                            symptoms=SymptomState(gi={"bloating": 1.0 if patient_id != '10007539' else 0.0}, mh={"stress_level": 1.0 if patient_id == '10007541' else 0.0}),
                            context=ContextFeatures(values={"ibs_flare": 1.0 if patient_id == '10007541' else 0.0}),
                        ),
                    ],
                )
                for patient_id in ("10007539", "10007540", "10007541")
            ]

            with patch("digest.data_sources.load_ibs_multi_omics_population_dataset", return_value=trajectories):
                manifest_path = write_ibs_multi_omics_split_manifest(
                    Path(tmpdir) / "ibs_split.json",
                    root_dir=root,
                    train_ratio=0.7,
                    validation_ratio=0.2,
                    seed=0,
                )

            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            all_patients = set(payload["patient_ids"])
            self.assertEqual(all_patients, {"10007539", "10007540", "10007541"})
            self.assertEqual(set(payload["train_patients"]) | set(payload["validation_patients"]) | set(payload["test_patients"]), all_patients)
            self.assertTrue(set(payload["train_patients"]).isdisjoint(payload["validation_patients"]))
            self.assertTrue(set(payload["train_patients"]).isdisjoint(payload["test_patients"]))
            self.assertTrue(set(payload["validation_patients"]).isdisjoint(payload["test_patients"]))

    def test_load_ibs_multi_omics_population_dataset_builds_patient_trajectories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._write_minimal_xlsx(
                root / "Supplementary data IV source data Tryptophan metabolomics.xlsx",
                "IBS_fecal_tryp_metabolites",
                [
                    ["Kynurenine (no IS)", "Serotonin", "Cohort", "SubjectID", "time_point", "ID_on_tube", "SampleID"],
                    ["0.2", "0.8", "Healthy", "10007539", "0", "41", "41.T.0"],
                    ["0.8", "0.2", "IBS-D", "10007539", "1", "41", "41.T.1"],
                ],
            )
            self._write_minimal_xlsx(
                root / "Supplementary data V source data bile acid metabolomics.xlsx",
                "Bile acid_TICnorm",
                [
                    ["ID_on_tube", "Time point", "Flare", "Age", "BMI", "Gender", "Group", "SampleID", "Deoxycholic acid"],
                    ["41", "0", "non-flare", "30", "22", "F", "Healthy", "41.T.0", "10"],
                    ["41", "1", "flare", "30", "22", "F", "IBS-D", "41.T.1", "20"],
                ],
            )

            trajectories = load_ibs_multi_omics_population_dataset(root)

            self.assertEqual(len(trajectories), 1)
            trajectory = trajectories[0]
            self.assertEqual(trajectory.patient_id, "ibs_multi_omics::10007539")
            self.assertEqual(len(trajectory.observations), 2)
            self.assertLess(
                trajectory.observations[0].symptoms.mh["stress_level"],
                trajectory.observations[1].symptoms.mh["stress_level"],
            )
            self.assertIn("deoxycholic_acid", trajectory.observations[0].food.compounds)

    def test_stage_dataset_writes_guide_for_manual_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = stage_dataset("uk_biobank", tmpdir)

            self.assertFalse(result.downloaded)
            self.assertEqual(result.destination, Path(tmpdir) / "uk_biobank" / "README.txt")
            self.assertTrue(result.destination.exists())
            self.assertIn("application_required", result.destination.read_text())

    def test_default_data_root_uses_home_data_directory(self) -> None:
        self.assertEqual(default_data_root(), Path("~/data").expanduser())

    def test_load_ai4fooddb_population_dataset_harmonizes_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            self._write_ai4fooddb_fixture(root)

            trajectories = load_ai4fooddb_population_dataset(root)

            self.assertEqual(len(trajectories), 1)
            trajectory = trajectories[0]
            self.assertEqual(trajectory.patient_id, "ai4fooddb::A4F_00001")
            self.assertEqual(len(trajectory.observations), 2)
            self.assertEqual(trajectory.observations[0].context.values["female"], 1.0)
            self.assertEqual(trajectory.observations[1].context.values["bmi_kg_m2"], 29.0)
            self.assertGreater(trajectory.observations[1].context.values["avg_daily_steps"], 0.0)
            self.assertEqual(trajectory.observations[1].symptoms.gi["constipation"], 1.0)
            self.assertGreater(trajectory.observations[1].symptoms.mh["depressed_mood"], 0.0)
            self.assertIn("prescribed_kcal", trajectory.observations[0].food.compounds)

    def test_load_ai4fooddb_population_dataset_extracts_existing_archive(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            source = root / "source"
            source.mkdir()
            self._write_ai4fooddb_fixture(source)
            archive_path = root / "AI4FoodDB.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for path in source.rglob("*"):
                    if path.is_file():
                        archive.write(path, path.relative_to(source))

            trajectories = load_ai4fooddb_population_dataset(root)

            self.assertEqual(len(trajectories), 1)
            self.assertTrue((root / "participant_information.csv").exists())

    def test_load_augmented_population_dataset_concatenates_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            ai4food_root = Path(tmpdir) / "ai4fooddb"
            ai4food_root.mkdir()
            self._write_ai4fooddb_fixture(ai4food_root)

            with patch("digest.data_sources.load_nhanes_population_dataset", return_value=["nhanes"]):
                combined = load_augmented_population_dataset(
                    nhanes_root_dir="ignored",
                    ai4fooddb_root_dir=ai4food_root,
                )

            self.assertEqual(combined[0], "nhanes")
            self.assertEqual(combined[1].patient_id, "ai4fooddb::A4F_00001")

    def test_load_ai4fooddb_temporal_population_dataset_builds_daily_trajectories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "ai4fooddb"
            foodnext = Path(tmpdir) / "foodnextdb"
            root.mkdir()
            foodnext.mkdir()
            self._write_ai4fooddb_fixture(root)
            self._write_foodnextdb_fixture(foodnext)
            stress_dir = root / "DS9_EmotionalState" / "stress_score"
            stress_dir.mkdir(parents=True, exist_ok=True)
            (stress_dir / "A4F_00001_stress_score.csv").write_text(
                "\n".join(
                    [
                        "timestamp,stress_score,sleep_points,responsiveness_points,exertion_points",
                        "2022-06-01 00:00:00+02:00,80,20,20,20",
                        "2022-06-02 00:00:00+02:00,40,30,30,30",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            glucose_dir = root / "DS4_Biomarkers" / "glucose_levels"
            glucose_dir.mkdir(parents=True, exist_ok=True)
            (glucose_dir / "A4F_00001_glucose_levels.csv").write_text(
                "\n".join(
                    [
                        "timestamp,glucose_value_in_mg_dl",
                        "2022-06-01 10:00:00+02:00,90",
                        "2022-06-01 11:00:00+02:00,140",
                        "2022-06-02 10:00:00+02:00,95",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            trajectories = load_ai4fooddb_temporal_population_dataset(root, foodnext, min_observations=2)

            self.assertEqual(len(trajectories), 1)
            trajectory = trajectories[0]
            self.assertEqual(trajectory.patient_id, "ai4fooddb-temporal::A4F_00001")
            self.assertEqual(len(trajectory.observations), 2)
            self.assertGreater(trajectory.observations[0].food.compounds["fiber"], 0.0)
            self.assertGreater(trajectory.observations[1].food.compounds["alcohol"], 0.0)
            self.assertGreater(trajectory.observations[0].symptoms.gi["constipation"], 0.0)
            self.assertLess(trajectory.observations[0].symptoms.gi["constipation"], 1.0)
            self.assertGreaterEqual(trajectory.observations[0].context.values["daily_stress_score"], 80.0)

    def test_load_flaredown_population_dataset_builds_observed_trajectories(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "FlareDown.csv"
            self._write_flaredown_fixture(csv_path)

            trajectories = load_flaredown_population_dataset(csv_path)

            self.assertEqual(len(trajectories), 1)
            trajectory = trajectories[0]
            self.assertEqual(trajectory.patient_id, "flaredown::u_gi")
            self.assertEqual(len(trajectory.observations), 2)
            first = trajectory.observations[0]
            second = trajectory.observations[1]
            self.assertEqual(first.context.values["cohort_flaredown"], 1.0)
            self.assertEqual(first.context.values["gi_labels_observed"], 1.0)
            self.assertEqual(first.context.values["mh_labels_observed"], 1.0)
            self.assertEqual(first.context.values["flaredown_stress_tag"], 1.0)
            self.assertGreater(first.food.compounds["caffeine"], 0.0)
            self.assertIn("trigger_coffee", first.food.compounds)
            self.assertAlmostEqual(first.symptoms.gi["diarrhea"], 0.75)
            self.assertAlmostEqual(second.symptoms.mh["depressed_mood"], 1.0)


if __name__ == "__main__":
    unittest.main()
