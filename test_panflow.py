"""Run with python -m unittest -v. Inputs are generated entirely in memory."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from cyst_fluid import exact_rank_sum
from evaluate import evaluate
from feature_sets import SCORE_FEATURES, panel
from panflow import DIAGNOSES, choose_threshold, fit, predict
from readers import analyze


def simulated():
    rng = np.random.default_rng(35)
    dx = np.tile(DIAGNOSES, 32)
    names = sorted(set().union(*SCORE_FEATURES.values()))
    data = {}
    for name in names:
        data[name] = (3 * (dx == "PDAC") + 2 * (dx == "IPMN") +
                      (dx == "MCN") - (dx == "SPN") + rng.normal(0, .3, len(dx)))
    return pd.DataFrame(dict(case_id=np.arange(len(dx)).astype(str), dx=dx,
                             cohort=np.repeat(["train", "val", "test1"], [100, 30, 30]), **data))


class TestPanFlow(unittest.TestCase):
    def test_threshold_tie(self):
        # Both interior maxima have J=0.5. Choose the more sensitive one.
        self.assertAlmostEqual(choose_threshold([0, 1, 0, 1], [.1, .3, .5, .7]), .2)

    def test_panel_sizes(self):
        self.assertEqual([len(panel(t, "attribution")) for t in range(1, 5)], [25, 18, 19, 15])

    def test_train_and_predict(self):
        d = simulated()
        d.loc[0, SCORE_FEATURES[1][0]] = np.nan
        model = fit(d[d.cohort != "test1"])
        x = d[d.cohort == "test1"].drop(columns=["cohort", "dx"])
        pred = predict(x, model)
        self.assertTrue(pred.final.isin(DIAGNOSES).all())
        self.assertTrue((pred.show2.ne("") == pred.p1.eq(0)).all())
        self.assertTrue((pred.show3.ne("") == (pred.p1.eq(0) & pred.p2.eq(1))).all())
        self.assertTrue((pred.show4.ne("") == (pred.p1.eq(0) & pred.p2.eq(0))).all())
        results = evaluate(d[["case_id", "dx"]].merge(pred, on="case_id"), n_boot=20)
        self.assertEqual(results["tasks"].eligible.tolist(), [30, 24, 12, 12])
        self.assertEqual(results["tasks"].first_error.sum(), 30-results["overview"].accuracy_num[0])

    def test_invalid_id(self):
        d = simulated()
        d.loc[0, "case_id"] = d.loc[1, "case_id"]
        with self.assertRaises(ValueError):
            fit(d)

    def test_reader_pairs(self):
        records = []
        for i in range(4):
            for j in range(4):
                aid = (i+j) % 2
                records.append(dict(case_id=i, reader=j, experience=j//2, cohort="test1",
                                    pair=(i//2)*2 + j//2, assisted=aid, dx="IPMN", model="IPMN",
                                    initial="MCN", final="IPMN" if aid else "MCN",
                                    initial_workup=0, final_workup=0))
        frame = pd.DataFrame(records)
        table = analyze(frame, n_boot=30, n_random=50)
        self.assertEqual(table.iloc[0].pp, 100)
        with self.assertRaises(ValueError):
            analyze(frame.iloc[1:], n_boot=20, n_random=50)

    def test_exact_rank_sum_with_ties(self):
        self.assertAlmostEqual(exact_rank_sum([1, 1], [1, 1]), 1)
        self.assertAlmostEqual(exact_rank_sum([1, 2], [3, 4]), 1/3)

    def test_physical_rim_and_ordered_clusters(self):
        try:
            import SimpleITK as sitk
        except ImportError:
            self.skipTest("SimpleITK is optional for tabular analysis")
        from habitat_pipeline import make_peritumoral_mask
        from habitat_pipeline_av import fit_model, predict as labels
        image = np.zeros((9, 9, 9), dtype=np.uint8)
        image[4, 4, 4] = 1
        mask = sitk.GetImageFromArray(image)
        mask.SetSpacing((1.0, 1.0, 3.0))
        rim = sitk.GetArrayFromImage(make_peritumoral_mask(mask, 1))
        self.assertEqual(rim.sum(), 4)
        x = np.array([[70, 100], [80, 110], [10, 30], [20, 40]], float)
        args = SimpleNamespace(k=2, random_state=42, n_init=3, batch_size=16, algorithm="minibatch")
        with threadpool_limits(1):
            mapping = fit_model(np.tile(x, (15, 1)), args, "example")
            self.assertEqual(labels(x, mapping).tolist(), [2, 2, 1, 1])


if __name__ == "__main__":
    unittest.main()
