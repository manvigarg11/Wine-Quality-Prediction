import csv
import io
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from backend.features import KEYS, COLUMNS
from backend.train import ARTIFACT_DIR


class WineIQTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "history.sqlite3"
        self.client = TestClient(create_app(ARTIFACT_DIR, self.db))
        self.info = self.client.get("/api/overview").json()
        self.features = {f["key"]: f["median"] for f in self.info["features"]}

    def tearDown(self):
        self.client.close()
        self.temp.cleanup()

    def test_health_metadata(self):
        self.assertEqual(self.client.get("/api/health").json()["status"], "ready")
        self.assertEqual(self.info["source_rows"], 1599)
        self.assertEqual(self.info["duplicates_excluded"], 240)
        self.assertEqual(self.info["rows"], self.info["train_rows"] + self.info["test_rows"])
        self.assertEqual(len(self.info["features"]), 11)
        self.assertEqual(self.info["selected_model"], max(self.info["metrics"], key=lambda x: x["cv_balanced_accuracy"])["name"])

    def test_single_prediction_history_and_export(self):
        response = self.client.post("/api/predict", json={"features": self.features})
        self.assertEqual(response.status_code, 201, response.text)
        r = response.json()
        self.assertIn(r["label"], ["Good rating", "Lower rating"])
        self.assertTrue(0 <= r["good_probability"] <= 1)
        self.assertEqual(len(r["sensitivity"]), 11)
        self.assertEqual(self.client.get("/api/history").json()["total"], 1)
        with TestClient(create_app(ARTIFACT_DIR, self.db)) as recreated:
            self.assertEqual(recreated.get("/api/history").json()["items"][0]["id"], r["id"])
        rows = list(csv.DictReader(io.StringIO(self.client.get("/api/history.csv").text)))
        self.assertEqual(rows[0]["id"], str(r["id"]))
        self.assertEqual(self.client.delete(f"/api/history/{r['id']}").status_code, 204)
        self.assertEqual(self.client.delete(f"/api/history/{r['id']}").status_code, 404)
        self.assertEqual(self.client.get("/api/history").json()["total"], 0)

    def test_bad_inputs_not_saved(self):
        bad = [self.features | {"alcohol": 100},
               self.features | {"ph": -1},
               self.features | {"alcohol": "12"},
               self.features | {"alcohol": True},
               self.features | {"unknown": 1},
               {k: v for k, v in self.features.items() if k != "ph"}]
        for values in bad:
            with self.subTest(values=values):
                r = self.client.post("/api/predict", json={"features": values})
                self.assertEqual(r.status_code, 422, r.text)
        self.assertEqual(self.client.get("/api/history").json()["total"], 0)

    def test_template_and_bulk(self):
        template = self.client.get("/api/template.csv")
        self.assertEqual(template.status_code, 200)
        rows = list(csv.reader(io.StringIO(template.text)))
        self.assertEqual(rows[0], COLUMNS)
        payload = template.text + ",".join(rows[1]) + "\n"
        response = self.client.post("/api/bulk", content=payload, headers={"Content-Type": "text/csv"})
        self.assertEqual(response.status_code, 201, response.text)
        self.assertEqual(response.json()["count"], 2)
        self.assertEqual(self.client.get("/api/history").json()["total"], 2)
        self.assertEqual(len(self.client.get("/api/history?limit=1&offset=1").json()["items"]), 1)
        # Optional actual score is not used in prediction.
        labelled = ",".join(rows[0] + ["quality"]) + "\n" + ",".join(rows[1] + ["5"]) + "\n"
        second = self.client.post("/api/bulk", content=labelled)
        self.assertEqual(second.status_code, 201)
        self.assertAlmostEqual(second.json()["items"][0]["good_probability"], response.json()["items"][0]["good_probability"])

    def test_bulk_validation_is_atomic(self):
        template = self.client.get("/api/template.csv").text
        rows = list(csv.reader(io.StringIO(template)))
        malformed = template + ",".join(["999"] + rows[1][1:]) + "\n"
        for payload in (malformed, "foo,bar\n1,2\n", ",".join(rows[0])+"\n",
                        template + (",".join(rows[1])+"\n")*500):
            self.assertEqual(self.client.post("/api/bulk", content=payload).status_code, 422)
        self.assertEqual(self.client.post("/api/bulk", content=b"x"*1000001).status_code, 413)
        self.assertEqual(self.client.get("/api/history").json()["total"], 0)

    def test_no_trained_model(self):
        with TestClient(create_app(Path(self.temp.name)/"missing", self.db)) as client:
            self.assertEqual(client.get("/api/health").json()["status"], "model_not_ready")
            self.assertEqual(client.get("/api/overview").status_code, 503)
            self.assertEqual(client.post("/api/predict", json={"features": self.features}).status_code, 503)

if __name__ == "__main__":
    unittest.main()
