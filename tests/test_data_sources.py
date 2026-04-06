import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from gbdt.data_sources import (  # noqa: E402
    AccessMode,
    default_data_root,
    download_dataset,
    get_dataset,
    list_datasets,
    public_downloadable_datasets,
    render_download_guide,
    stage_dataset,
    write_catalog_json,
)


class DataSourcesTest(unittest.TestCase):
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
            self.assertTrue(expected.exists())

    def test_stage_dataset_writes_guide_for_manual_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            result = stage_dataset("uk_biobank", tmpdir)

            self.assertFalse(result.downloaded)
            self.assertEqual(result.destination, Path(tmpdir) / "uk_biobank" / "README.txt")
            self.assertTrue(result.destination.exists())
            self.assertIn("application_required", result.destination.read_text())

    def test_default_data_root_uses_home_data_directory(self) -> None:
        self.assertEqual(default_data_root(), Path("~/data").expanduser())


if __name__ == "__main__":
    unittest.main()
