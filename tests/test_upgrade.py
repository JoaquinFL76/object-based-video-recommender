"""Pruebas de riesgos reales: duplicados, máscaras, persistencia y procedencia."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from video_recommender import data, settings
from video_recommender import experiments, vision
from video_recommender.vision import ImageClassifier, InstanceSegmenter, mobilenet_vectors
from video_recommender.experiments import load_features
from video_recommender.modeling import load_model, group_bootstrap, metrics, predict_operational
from video_recommender.core import aggregate, neighbors


class UpgradeTests(unittest.TestCase):
    """Riesgos de duplicados, máscaras, persistencia y procedencia."""

    def test_zero_objects_abstention_is_not_a_prior_based_success(self):
        """Un vídeo sin objetos se abstiene en vez de acertar por la clase más frecuente."""
        model = SimpleNamespace(predict=lambda x: np.array(["Rowing", "Biking"]))
        predictions = predict_operational(model, np.array([[0.0, 0.0], [1.0, 0.0]]))
        result = metrics(["Rowing", "Biking"], predictions)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["abstentions_by_true_class"]["Rowing"], 1)

    def test_non_integer_classes_cannot_be_silently_truncated(self):
        """Clases no enteras se rechazan en vez de truncarse."""
        with self.assertRaises(ValueError):
            aggregate([0.8], [0.9], 3)
        with self.assertRaises(ValueError):
            aggregate([True], [0.9], 3)

    def test_neighbors_validate_alignment_and_finite_inputs(self):
        """Los vecinos exigen dimensiones alineadas y valores finitos."""
        meta = pd.DataFrame(dict(video_id=["a", "b"], group=["g1", "g2"]))
        with self.assertRaises(ValueError):
            neighbors([1, 0], np.eye(3), meta, k=1)
        with self.assertRaises(ValueError):
            neighbors([np.nan, 0], np.eye(2), meta, k=1)
        with self.assertRaises(ValueError):
            neighbors([1, 0], np.eye(2), meta, k=0)

    def test_prepare_isolated_and_reusable(self):
        """Cada ejecución queda aislada y puede reanudarse."""
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            settings, "ROOT", Path(temporary)
        ):
            meta = pd.DataFrame(
                dict(video_id=["a"], category=["Biking"], group=["g1"], split=["train"])
            )
            with patch.object(
                experiments, "build_manifest", return_value=(meta, pd.DataFrame())
            ) as builder:
                path = experiments.prepare("pilot-v2", pilot=True)
                builder.assert_called_once_with(limit=10, minimum=10)
                self.assertEqual(path.name, "pilot-v2")
                self.assertTrue((path / "run.json").is_file())
                self.assertEqual(experiments.prepare("pilot-v2", pilot=True), path)
                with self.assertRaises(ValueError):
                    experiments.prepare("pilot-v2", pilot=False)

    def test_duplicate_sources_merge_groups_before_split(self):
        """Los vídeos duplicados unen sus grupos antes de la partición."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for category in settings.CATEGORIES:
                folder = root / "data/raw" / category
                folder.mkdir(parents=True)
                for group in range(1, 7):
                    for clip in [1, 2]:
                        identity = f"{category}-{group}-{clip}"
                        if category == "Biking" and group == 2 and clip == 1:
                            identity = "Biking-1-1"
                        (folder / f"v_{category}_g{group:02d}_c{clip:02d}.avi").write_bytes(
                            identity.encode()
                        )
            with patch.object(data, "ROOT", root), patch.object(
                data.subprocess,
                "run",
                return_value=SimpleNamespace(stdout='{"format":{"duration":"2.0"}}'),
            ):
                meta, duplicates = data.build_manifest(minimum=1)
            self.assertEqual(len(duplicates), 1)
            self.assertTrue(meta.sha256.is_unique)
            a = meta.loc[meta.video_id == "v_Biking_g01_c02"].iloc[0]
            b = meta.loc[meta.video_id == "v_Biking_g02_c02"].iloc[0]
            self.assertEqual(a.group, b.group)
            self.assertEqual(a.split, b.split)

    def test_directory_preserves_actual_frame_numbers(self):
        """La API conserva los números reales de los fotogramas."""
        with tempfile.TemporaryDirectory() as temporary:
            for name in ["000010.jpg", "000005.jpg"]:
                (Path(temporary) / name).touch()
            detector = object.__new__(ImageClassifier)
            detector.labels = ["a", "b"]
            detector.probabilities = lambda files: np.array([[0.2, 0.8], [0.9, 0.1]])
            result = detector.predict_directory(temporary)
            self.assertEqual(result.frame.tolist(), [5, 10])
            self.assertEqual(result.columns.tolist(), ["frame", "class", "confidence"])

    def test_empty_frame_counts_and_overlapping_masks_use_union(self):
        """Los fotogramas vacíos cuentan y las máscaras solapadas usan su unión."""
        with tempfile.TemporaryDirectory() as temporary:
            for name in ["000001.jpg", "000002.jpg"]:
                (Path(temporary) / name).touch()
            detector = object.__new__(InstanceSegmenter)
            detector.labels = ["background", "horse"]
            mask = np.array([[[[1.0, 0.0], [0.0, 0.0]]], [[[1.0, 0.0], [0.0, 0.0]]]])
            predictions = [
                dict(
                    masks=mask,
                    labels=np.array([1, 1]),
                    scores=np.array([0.9, 0.8]),
                    boxes=np.ones((2, 4)),
                ),
                dict(
                    masks=np.empty((0, 1, 2, 2)),
                    labels=np.array([], dtype=int),
                    scores=np.array([]),
                    boxes=np.empty((0, 4)),
                ),
            ]
            detector.infer_image = lambda file: predictions[int(file.stem) - 1]
            objects, index, confidence, area = detector.predict_directory(temporary)
            self.assertEqual(index.n_instances.tolist(), [2, 0])
            self.assertEqual(objects.area_percent.tolist(), [25.0, 25.0])
            self.assertAlmostEqual(confidence[1], 0.85)
            self.assertAlmostEqual(area[1], 0.1125, places=6)

    def test_ablation_frequency_ignores_confidence(self):
        """La representación por frecuencia ignora la confianza."""
        p = np.array([[0.9, 0.1], [0.4, 0.6], [0.7, 0.3]])
        vectors = mobilenet_vectors(p)
        np.testing.assert_allclose(vectors["frequency"], [2 / 3, 1 / 3])
        np.testing.assert_allclose(vectors["confidence"], [1.6 / 3, 0.6 / 3])
        np.testing.assert_allclose(vectors["probabilities"], p.mean(0))
        np.testing.assert_allclose(vectors["confidence_1fps"], [0.8, 0])

    def test_feature_and_model_fingerprints_reject_stale_artifacts(self):
        """Las huellas rechazan vectores y modelos obsoletos."""
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            settings, "ROOT", Path(temporary)
        ):
            path = settings.run_path("test")
            (path / "features").mkdir(parents=True)
            (path / "models").mkdir()
            meta = pd.DataFrame(
                dict(
                    video_id=["a", "b", "c"],
                    category=settings.CATEGORIES,
                    group=["a", "b", "c"],
                    split=["train"] * 3,
                )
            )
            meta.to_csv(path / "manifest.csv", index=False)
            config = dict(
                run_id="test",
                schema=settings.SCHEMA,
                vision=settings.VISION_CONFIG,
                manifest_sha256=settings.digest_file(path / "manifest.csv"),
                extractor_sha256=settings.digest_file(Path(vision.__file__)),
            )
            settings.write_json(path / "run.json", config)
            file = path / "features/frequency.npz"
            x = np.eye(3, dtype=np.float32)
            labels = ["x", "y", "z"]
            np.savez_compressed(
                file, X=x, video_ids=meta.video_id.to_numpy(dtype=str), labels=np.array(labels)
            )
            marker = dict(
                run_id="test",
                method="frequency",
                manifest_sha256=config["manifest_sha256"],
                feature_sha256=settings.digest_file(file),
                vision_signature=settings.digest_json(config["vision"]),
            )
            settings.write_json(path / "features/frequency.json", marker)
            estimator = LogisticRegression().fit(x, meta.category)
            bundle = dict(
                run_id="test",
                method="frequency",
                estimator=estimator,
                labels=labels,
                n_features=3,
                manifest_sha256=config["manifest_sha256"],
                feature_sha256=marker["feature_sha256"],
                vision_signature=marker["vision_signature"],
            )
            joblib.dump(bundle, path / "models/frequency.joblib")
            loaded, _, _ = load_model("test", "frequency")
            np.testing.assert_array_equal(loaded["estimator"].predict(x), estimator.predict(x))
            np.savez_compressed(
                file,
                X=x * 0.5,
                video_ids=meta.video_id.to_numpy(dtype=str),
                labels=np.array(labels),
            )
            with self.assertRaises(ValueError):
                load_features("test", "frequency")
            marker["feature_sha256"] = settings.digest_file(file)
            settings.write_json(path / "features/frequency.json", marker)
            with self.assertRaises(ValueError):
                load_model("test", "frequency")

    def test_group_bootstrap_is_seeded(self):
        """El bootstrap por grupos es reproducible con su semilla."""
        meta = pd.DataFrame(dict(category=["a", "a", "b", "b"], group=["g1", "g2", "g3", "g4"]))
        self.assertEqual(
            group_bootstrap(meta, [1, 0, 1, 1], 30), group_bootstrap(meta, [1, 0, 1, 1], 30)
        )

    def test_run_names_cannot_escape_workspace(self):
        """Un nombre de ejecución no puede salir de la carpeta runs/."""
        with self.assertRaises(ValueError):
            settings.run_path("../full")


if __name__ == "__main__":
    unittest.main()
