"""데이터 처리 검사. 실행: python -m unittest discover tests

원본(data/station20261109.csv, data/sgis_grid.zip)이 없으면 원본이 필요한 검사만 건너뛴다.
"""
import io
import os
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import build_features as bf
import bus_data as bd
import match_stations as ms

HAS_RAW = os.path.exists(ms.LOCATION_FILE) and os.path.exists(bf.GRID_FILE)


def points(rows):
    """(위도, 경도, 단축번호) 목록을 locate()가 받는 표로 만든다."""
    t = pd.DataFrame(rows, columns=["위도", "경도", "모바일단축번호"])
    t["x"], t["y"] = ms.TO_XY.transform(t["경도"].values, t["위도"].values)
    return t


class MatchTest(unittest.TestCase):
    def test_locate_levels(self):
        near, far = (35.2352, 128.6920), (35.2510, 128.9090)
        self.assertEqual(ms.locate(points([(*near, "11001"), (*near, "11002")]))["위치수준"], "확실")
        filtered = ms.locate(points([(*near, "11001"), (*far, "64001")]))
        self.assertEqual((filtered["위치수준"], filtered["위치근거"]), ("추정", "단축번호 64 제외"))
        self.assertAlmostEqual(filtered["위도"], near[0])
        # 이름만 같고 위치가 다르면 합치지 않는다
        split = ms.locate(points([(*near, "11001"), (*far, "30001")]))
        self.assertEqual(split["위치수준"], "여러 장소")
        self.assertTrue(np.isnan(split["위도"]))

    @unittest.skipUnless(HAS_RAW, "원본 없음")
    def test_six_filtered_names_are_guesses(self):
        stops = pd.read_csv(ms.OUTPUT_FILE).set_index("정류장명")
        names = ["국민은행", "동신아파트", "명동", "부영2차아파트", "진동", "화인아파트"]
        self.assertEqual(set(stops.loc[names, "연결수준"]), {"추정"})
        self.assertTrue(stops.loc[names, "연결근거"].str.contains("64").all())

    @unittest.skipUnless(HAS_RAW, "원본 없음")
    def test_riders_do_not_change_names_or_features(self):
        """탑승인원만 바꿔도 대표 이름, 위치, 입력 변수가 그대로인지 확인한다 (누수 방지)."""
        boarding, _ = bd.load_boarding()
        mapping, location = pd.read_csv(ms.MAPPING_FILE, encoding="utf-8-sig"), ms.read_location()
        other = boarding.copy()
        rng = np.random.default_rng(1)
        other["비환승"], other["환승"] = rng.integers(0, 50000, len(other)), rng.integers(0, 50000, len(other))
        riders = ["비환승", "환승", "총탑승인원"]
        a, b = (ms.link(t, mapping, location) for t in (boarding, other))
        self.assertFalse(a["총탑승인원"].equals(b["총탑승인원"]))
        pd.testing.assert_frame_equal(a.drop(columns=riders), b.drop(columns=riders))
        fa, fb = (bf.build(t, location).drop(columns=riders) for t in (a, b))
        pd.testing.assert_frame_equal(fa, fb)


class NameTest(unittest.TestCase):
    def check(self, flag, yes=(), no=()):
        names = pd.Series([*yes, *no])
        self.assertEqual(bf.name_flags(names)[flag].tolist(), [1] * len(yes) + [0] * len(no), flag)

    def test_flags(self):
        self.check("이름_역", ["창원중앙역A", "창원중앙역B", "마산역앞.동마산병원", "마산역종점", "창원역", "성주사역환승센터"],
                   ["자유무역지역2공구", "자유무역지역정문", "진영역사공원", "역전치안센터", "진원무역", "한국농어촌공사경남지역본부"])
        self.check("이름_학교", ["명서초등학교", "마산여고", "창원대학교입구"], ["창원경상대학병원"])
        self.check("이름_병원", ["창원경상대학병원", "마산합포구청.의료원"], ["명서동"])
        self.check("이름_시장상가", ["상남시장", "롯데마트", "정우상가"], ["창원스마트업파크"])
        self.check("이름_종점터미널", ["창원종합터미널", "마산역종점"], ["창원역"])
        self.check("이름_아파트", ["유니시티2단지", "STX아파트"], ["천선일반산업단지", "신동이주단지"])
        # 합쳐진 정류장은 이름 중 하나만 맞아도 1
        self.check("이름_역", ["성주동행정복지센터|성주동행정복지센터.성주사역"])

    def test_station_rule_is_shared(self):
        self.assertEqual(bf.NAME_FLAGS["이름_역"], bf.FACILITIES["역"])


class GridTest(unittest.TestCase):
    """작은 ZIP으로 SGIS 격자 처리를 확인한다."""

    def read(self, change=lambda tables: tables, codes=("마라0000",)):
        items = {"인구": [], "종사자": []}
        for kind, names in bf.GRID_ITEMS.values():
            items[kind] += names
        tables = change({k: pd.DataFrame({"격자코드": "마라0000", "통계항목": v, "통계값": 10}) for k, v in items.items()})
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "grid.zip")
            with zipfile.ZipFile(path, "w") as z:
                for kind, t in tables.items():
                    z.writestr(f"2024년_{kind}_마라_1K.csv", t.to_csv(index=False).encode("cp949"))
            with mock.patch.object(bf, "GRID_FILE", path), mock.patch("sys.stdout", io.StringIO()):
                return bf.read_grid(set(codes))

    def test_normal(self):
        grid = self.read()
        self.assertEqual(grid.loc["마라0000", "인구"], 10)
        self.assertEqual(grid.loc["마라0000", "청소년"], 20)
        self.assertFalse(grid.loc["마라0000", "인구_격자없음"])

    def test_missing_file_names_the_file(self):
        with self.assertRaisesRegex(FileNotFoundError, "종사자_마라"):
            self.read(lambda t: {"인구": t["인구"]})

    def test_missing_cell_is_marked(self):
        grid = self.read(codes=("마라0000", "마라0101"))
        self.assertTrue(grid.loc["마라0101", "인구_격자없음"])
        self.assertEqual(grid.loc["마라0101", "인구"], 0)

    def test_missing_item(self):
        # 한 격자에만 없으면 0, 파일 전체에 없으면 중단
        def one_cell(t):
            extra = t["인구"][t["인구"]["통계항목"] == "to_in_001"].assign(격자코드="마라0101")
            return t | {"인구": pd.concat([t["인구"], extra])}
        grid = self.read(one_cell, ("마라0000", "마라0101"))
        self.assertEqual((grid.loc["마라0101", "청소년"], grid.loc["마라0101", "인구"]), (0, 10))
        self.assertFalse(grid.loc["마라0101", "인구_격자없음"])
        with self.assertRaisesRegex(ValueError, "in_age_003"):
            self.read(lambda t: t | {"인구": t["인구"][t["인구"]["통계항목"] != "in_age_003"]})

    def test_suppressed_value_stops(self):
        with self.assertRaisesRegex(ValueError, "N/A"):
            self.read(lambda t: t | {"인구": t["인구"].assign(통계값="N/A")})


class WorkbookTest(unittest.TestCase):
    def sheet(self, **change):
        return pd.DataFrame({"시간대(1시간)": bd.HOURS, "비환승": 1, "환승": 0} | change)

    def test_route_sheet_errors(self):
        self.assertEqual(len(bd.read_route_sheet(self.sheet(), "100(테스트)")), 24)
        cases = {
            "필요한 열이 없음": self.sheet().drop(columns="환승"),
            "시간대 중복": self.sheet(**{"시간대(1시간)": [bd.HOURS[0]] * 2 + bd.HOURS[2:]}),
            "24개 시간대와 다름": self.sheet().iloc[:23],
            "음수": self.sheet(비환승=[-1] + [0] * 23),
            "숫자가 아닌": self.sheet(비환승=["없음"] + [0] * 23),
            "비었거나": self.sheet(환승=[None] + [0] * 23),
        }
        for message, table in cases.items():
            with self.subTest(message), self.assertRaisesRegex(ValueError, f"시트 '100'.*{message}"):
                bd.read_route_sheet(table, "100")

    def test_changed_file_stops(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "other.xlsx")
            with pd.ExcelWriter(path) as w:
                pd.DataFrame({"정류장코드": [1], "정류장명": ["가"], "비환승": [1], "환승": [0]}).to_excel(w, sheet_name="정류장", index=False)
                self.sheet().to_excel(w, sheet_name="100", index=False)
            with self.assertRaisesRegex(ValueError, "원본과 다릅니다"):
                bd.load_boarding(path)
            with self.assertRaisesRegex(ValueError, "144개가 아니라 1개"):
                bd.load_boarding(path, check_file=False)

    def test_real_workbook(self):
        station, route = bd.load_boarding()
        self.assertEqual((len(station), len(route), route["노선번호"].nunique()), (3054, 3456, 144))
        self.assertEqual((route["비환승"] + route["환승"]).sum(), 1288270)

    def test_riders_per_trip(self):
        _, route = bd.load_boarding()
        timetable = bd.load_timetable()
        table, missing = bd.riders_per_trip(route, timetable)
        self.assertEqual(table["총탑승인원"].sum() + missing.sum(), 1288270)       # 새벽 232명 포함, 중복 없음
        self.assertEqual(table.loc["72", ["총탑승인원", "주간운행횟수"]].tolist(), [2438 + 342, (12 + 10.5) * 7])
        self.assertEqual(table.loc["3005", "주간운행횟수"], 11 * 5 + 14.5 * 2)
        self.assertEqual(timetable.loc[timetable["주말횟수_표기"], "노선번호"].tolist(), ["3005"])


class FontTest(unittest.TestCase):
    def test_no_korean_font(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        with mock.patch("sys.stdout", io.StringIO()) as out:
            self.assertIsNone(bd.set_korean_font(set()))
        self.assertIn("설치", out.getvalue())
        plt.figure()
        plt.title("한글")
        plt.savefig(io.BytesIO())
        plt.close()
        self.assertEqual(bd.set_korean_font({"NanumGothic"}), "NanumGothic")


if __name__ == "__main__":
    unittest.main()
