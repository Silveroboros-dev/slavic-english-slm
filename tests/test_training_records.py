"""Keep the offline NLLB lesson and the redacted Gemma run traceable."""

import ast
import contextlib
from hashlib import sha256
import io
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "training/runs"
LESSON = "nllb-r4-t4.ipynb"
ARCHIVE = "gemma-300k-l4.ipynb"


def cells(name):
    return json.loads((RUNS / name).read_bytes())["cells"]


class TrainingRecords(unittest.TestCase):
    def test_links_and_file_identities(self):
        ledger = json.loads((RUNS / "lineage.json").read_bytes())
        self.assertEqual(set(ledger["notebooks"]), {LESSON, ARCHIVE})
        for name, info in ledger["notebooks"].items():
            file = RUNS / name
            self.assertEqual(
                sha256(file.read_bytes()).hexdigest(), info["reading_copy_sha256"]
            )
            for folder in [ROOT, ROOT / "notebooks", ROOT / "training", RUNS]:
                relative = {
                    ROOT: "training/runs/",
                    ROOT / "notebooks": "../training/runs/",
                    ROOT / "training": "runs/",
                    RUNS: "",
                }[folder]
                self.assertIn(
                    f"]({relative}{name})", (folder / "README.md").read_text()
                )
        history = json.loads((ROOT / "results/r4_training_archive.json").read_bytes())
        self.assertEqual(
            ledger["R4_result_zip_sha256"], history["source_archive_sha256"]
        )
        self.assertEqual(
            ledger["NLLB"]["R4_digits"]["updates"],
            len(history["loss_history"]["digits"]),
        )

    def test_nllb_offline_lesson(self):
        code = [c for c in cells(LESSON) if c["cell_type"] == "code"]
        self.assertEqual(
            [c["id"] for c in code], ["lesson-budget", "lesson-loss", "lesson-bridge"]
        )
        allowed = {"print": print, "sum": sum, "abs": abs, "all": all, "zip": zip}
        scope = {"__builtins__": allowed}
        for c in code:
            tree = ast.parse("".join(c["source"]))
            for node in ast.walk(tree):
                self.assertNotIsInstance(
                    node, (ast.Import, ast.ImportFrom, ast.Attribute)
                )
                if isinstance(node, ast.Call):
                    self.assertIsInstance(node.func, ast.Name)
                    self.assertIn(node.func.id, allowed)
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                exec(compile(tree, LESSON, "exec"), scope)
            self.assertEqual(capture.getvalue(), "".join(c["outputs"][0]["text"]))
        cases = {
            row["variant"]: row
            for row in map(
                json.loads,
                (ROOT / "results/norm64_cases.jsonl").read_text().splitlines(),
            )
            if row["pair_id"] == "R4H-RU-01"
        }
        self.assertEqual(scope["expected"], [cases[v]["expected_24h"] for v in "AB"])
        for key, model in [("original", "r4_spoken"), ("normalized", "r4_normalized")]:
            readings = [cases[v]["outputs"][model]["label"]["times_24h"] for v in "AB"]
            self.assertEqual(readings, [[t] for t in scope[key]])

    def test_gemma_sources_without_running_training(self):
        ledger = json.loads((RUNS / "lineage.json").read_bytes())
        record = {c["id"]: "".join(c["source"]) for c in cells(ARCHIVE)}
        self.assertIn("kagglehub.model_download(MODEL_ID)", record["gemma"])
        self.assertNotIn("kagglehub.model_download", record["setup-model"])
        originals = ledger["notebooks"][ARCHIVE]["original_code_cells"]
        self.assertEqual([x["cell"] for x in originals], [5, 9, 11, 13, 20])
        for entry in originals:
            number = entry["cell"]
            source = record[f"colab-cell-{number:02}"]
            if number == 20:
                source += record["gpu-cleanup"].split("```python\n")[1].split("```")[0]
            ast.parse(source)
            self.assertEqual(
                sha256(source.encode()).hexdigest(), entry["source_sha256"]
            )
