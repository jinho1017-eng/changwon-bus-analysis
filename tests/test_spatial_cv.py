"""공간 분할과 누수 검사. 실행: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import spatial_cv as cv

DATA = pd.read_csv("data/model_features.csv")
XY = DATA[["X좌표", "Y좌표"]].values
Y = np.log1p(DATA["총탑승인원"]).values
X = DATA[["인구_1km", "종사자_1km", "정류장수_1km", "거리_가까운도심"]].values.astype(float)
SURE = np.flatnonzero(DATA["연결수준"] == "확실")


class SplitTest(unittest.TestCase):
    def test_zones_match_features_file(self):
        self.assertTrue((cv.zone_ids(XY) == DATA["구역"]).all())

    def check(self, pool, zone_m):
        """폴드마다 구역이 겹치지 않고, 학습–평가 거리가 2km를 넘고, 내부 분할이 외부 학습 안에 있는지"""
        zones = cv.zone_ids(XY, zone_m)
        for seed in range(5):
            tested = []
            for fold, (train, test) in enumerate(cv.spatial_splits(XY, pool, cv.OUTER_FOLDS, seed, zone_m)):
                tested += list(test)
                self.assertTrue(set(train) | set(test) <= set(pool))
                self.assertFalse(set(zones[train]) & set(zones[test]))
                self.assertGreater(cv.nearest_gap(XY, train, test).min(), 2000)
                inner_tested = []
                for a, b in cv.spatial_splits(XY, train, cv.INNER_FOLDS, cv.inner_seed(seed, fold), zone_m):
                    inner_tested += list(b)
                    self.assertTrue(set(a) | set(b) <= set(train))
                    self.assertFalse((set(a) | set(b)) & set(test))
                    self.assertFalse(set(zones[a]) & set(zones[b]))
                    self.assertGreater(cv.nearest_gap(XY, a, b).min(), 2000)
                self.assertEqual(sorted(inner_tested), sorted(train))
            self.assertEqual(sorted(tested), sorted(pool))      # 모든 정류장이 한 번씩 평가된다

    def test_all_stations(self):
        self.check(np.arange(len(DATA)), 3000)

    def test_6km(self):
        self.check(np.arange(len(DATA)), 6000)

    def test_filtered_stations(self):
        self.assertLess(len(SURE), len(DATA))
        self.check(SURE, 3000)

    def test_clear_errors(self):
        with self.assertRaisesRegex(ValueError, "겹으로 나눌 수 없습니다"):
            cv.spatial_splits(np.zeros((300, 2)), np.arange(300), 5, 0)
        with self.assertRaisesRegex(ValueError, "너무 적습니다"):
            cv.spatial_splits(XY, SURE[:60], 5, 0)


class LeakTest(unittest.TestCase):
    def setUp(self):
        self.train, self.test = cv.spatial_splits(XY, np.arange(len(Y)), cv.OUTER_FOLDS, 0)[0]
        self.how = dict(zone_m=cv.ZONE_M, buffer_m=cv.BUFFER_M)

    def test_outer_answers_never_used(self):
        """평가 정류장의 정답을 엉터리로 바꿔도 예측, 선택, 규제 강도가 그대로여야 한다."""
        fake = Y.copy()
        fake[self.test] = np.random.default_rng(0).normal(100, 50, len(self.test))
        sets = {"전체": X, "일부": X[:, :2]}
        a, b = (cv.run_fold(sets, y, XY, self.train, self.test, 7, self.how, cv.MEMBERS, True) for y in (Y, fake))
        for key in a[0]:
            np.testing.assert_array_equal(a[0][key], b[0][key])
        self.assertEqual(a[1:], b[1:])

    def test_preprocessing_fits_on_training_only(self):
        inner = cv.spatial_splits(XY, self.train, cv.INNER_FOLDS, 7)
        best = cv.tune_ridge(X, Y, self.train, inner).best_estimator_
        np.testing.assert_allclose(best["scale"].mean_, np.log1p(X[self.train]).mean(axis=0))

    def test_filtered_rows_keep_positions(self):
        """일부 정류장만 쓸 때 예측이 제자리에 들어가고 나머지는 비어 있어야 한다."""
        runs = cv.cross_validate({"전체": X}, Y, XY, [0], pool=SURE, names=[cv.RIDGE], n_jobs=1)["pred"]["전체", cv.RIDGE][0]
        self.assertTrue(np.isfinite(runs[SURE]).all())
        self.assertTrue(np.isnan(np.delete(runs, SURE)).all())
        direct = cv.cross_validate({"전체": X[SURE]}, Y[SURE], XY[SURE], [0], names=[cv.RIDGE], n_jobs=1)
        np.testing.assert_allclose(runs[SURE], direct["pred"]["전체", cv.RIDGE][0])


class BootstrapTest(unittest.TestCase):
    def test_same_sample_for_both_models(self):
        runs = np.tile(Y * 0.9, (2, 1))
        boot = cv.paired_zone_bootstrap(Y, cv.zone_ids(XY), runs, runs, n_boot=20)
        self.assertTrue((boot[:, 2] == 0).all())
        self.assertGreater(boot[:, 0].std(), 0)


if __name__ == "__main__":
    unittest.main()
