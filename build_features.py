"""정류장 위치에 주변 인구·종사자·정류장 밀집도를 붙여 모델 입력 데이터를 만든다.

입력: data/station_location.csv (match_stations.py의 결과), data/station20261109.csv, data/sgis_grid.zip
출력: data/model_features.csv

총탑승인원은 정답이므로 비환승·환승 인원은 입력 변수로 내보내지 않는다.
"""
import io
import zipfile

import numpy as np
import pandas as pd
from pyproj import Transformer

LOCATION_FILE = "data/station20261109.csv"
STATION_FILE = "data/station_location.csv"
GRID_FILE = "data/sgis_grid.zip"
OUTPUT_FILE = "data/model_features.csv"

INNER_DISTANCE = 600   # m

LETTERS = "가나다라마바사아"
TO_XY = Transformer.from_crs(4326, 5179, always_xy=True)   # 위경도 → 격자 좌표계(m)

# 도심까지의 거리를 재는 기준점 (옛 창원·마산·진해의 중심)
CENTERS = {"창원시청": (35.2277, 128.6797), "마산합성동": (35.2388, 128.5826), "진해구청": (35.1352, 128.7104)}

GRID_ITEMS = {
    "인구": ("인구", ["to_in_001"]),
    "청소년": ("인구", ["in_age_003", "in_age_004"]),                      # 10~19세
    "고령": ("인구", [f"in_age_{i:03d}" for i in range(14, 22)]),          # 65세 이상
    "종사자": ("종사자", ["to_em_020"]),
    "상업종사자": ("종사자", ["cp_bem_007", "cp_bem_009"]),                # 도소매, 숙박·음식점
    "교육종사자": ("종사자", ["cp_bem_016"]),
    "의료종사자": ("종사자", ["cp_bem_017"]),
}

NAME_FLAGS = {
    "이름_종점터미널": "종점|터미널|환승센터",
    "이름_학교": "학교|대학|초교|중교|고교|여고",
    "이름_아파트": "아파트|APT|맨션|단지|빌라",
    "이름_시장상가": "시장|상가|마트|백화점|아울렛",
    "이름_병원": "병원|의료원",
    "이름_마을": "마을|부락",
    "이름_역": r"역(?:$|[.\(])|역[0-9]",
    "이름_관공서": "시청|구청|주민센터|행정복지|우체국|보건소",
    "이름_교차로": "삼거리|사거리|오거리|광장|로터리",
    "이름_입구": "입구",
}

# 이름으로 찾은 주요 시설 앞 정류장. 가장 가까운 곳까지의 거리를 입력으로 쓴다
FACILITIES = {
    "역": "(?:마산|창원|창원중앙|진해|중리|함안)역",
    "터미널": "터미널",
    "대학": "대학교|경남대|창원대|마산대|폴리텍",
    "병원": "병원|의료원",
    "시장": "시장",
    "백화점마트": "백화점|마트|아울렛",
    "고등학교": "고등학교|여고|고교",
}

# 격자 값을 거리로 가중할 때의 폭(m). 가까운 격자일수록 크게 반영한다
KERNEL_WIDTHS = {"500m": 500, "1km": 1000}


def cell_code(col, row):
    """1km 격자의 열·행 번호를 '마라0793' 같은 격자코드로 바꾼다."""
    return f"{LETTERS[col // 100 - 7]}{LETTERS[row // 100 - 13]}{col % 100:02d}{row % 100:02d}"


def find_grid_files(names, prefixes):
    """필요한 지역의 인구·종사자 CSV를 ZIP 안에서 찾는다. 하나라도 없으면 중단한다.

    빠진 파일을 그냥 넘기면 그 지역의 인구와 종사자 수가 0으로 들어가기 때문이다.
    """
    found, missing = {}, []
    for kind in ["인구", "종사자"]:
        for p in prefixes:
            filename = f"2024년_{kind}_{p}_1K.csv"
            match = next((n for n in names if n.rsplit("/", 1)[-1] == filename), None)
            if match is None:
                missing.append(filename)
            else:
                found[kind, p] = match
    if missing:
        raise FileNotFoundError(f"{GRID_FILE}에 필요한 파일이 없습니다: {', '.join(missing)}")
    return found


def read_grid(codes):
    """필요한 격자의 통계를 항목별 열로 읽는다."""
    prefixes = sorted({c[:2] for c in codes})
    grid = pd.DataFrame(index=sorted(codes))
    with zipfile.ZipFile(GRID_FILE) as z:
        files = find_grid_files(z.namelist(), prefixes)
        tables = {
            kind: pd.concat([pd.read_csv(io.BytesIO(z.read(files[kind, p])), encoding="cp949") for p in prefixes])
            for kind in ["인구", "종사자"]
        }
    for col, (kind, items) in GRID_ITEMS.items():
        t = tables[kind]
        grid[col] = t[t["통계항목"].isin(items)].groupby("격자코드")["통계값"].sum()
    # 필요한 파일이 모두 있는 것을 확인했으므로, 값이 없는 격자는 사람이 살거나 일하지 않는 곳으로 본다
    return grid.fillna(0)


def main():
    stops = pd.read_csv(STATION_FILE)
    stops = stops[stops["위도"].notna()].reset_index(drop=True)
    x, y = TO_XY.transform(stops["경도"].values, stops["위도"].values)

    location = pd.read_csv(LOCATION_FILE, encoding="cp949", encoding_errors="replace", dtype=str)
    location[["위도", "경도"]] = location[["위도", "경도"]].astype(float)
    location = location[location["위도"].between(34.9, 35.6) & location["경도"].between(128.2, 129.2)]
    lx, ly = TO_XY.transform(location["경도"].values, location["위도"].values)
    is_changwon = (location["관리도시명"] == "창원BIS").values
    is_inner = is_changwon & location["모바일단축번호"].fillna("").str[:1].isin(list("12345")).values
    is_other = location["관리도시명"].isin(["김해BIS", "부산BIS", "밀양BIS", "TSBIS"]).values

    def distances(mask):
        return np.hypot(x[:, None] - lx[mask], y[:, None] - ly[mask])

    # 창원 시내 정류장(단축번호 1~5로 시작)이 600m 안에 있으면 시내로 본다.
    # 김해 버스 등도 창원 도심에 정차하므로, 다른 시·군 정류장이 가깝다는 이유만으로 빼면 안 된다.
    to_inner = distances(is_inner).min(axis=1)
    inside = (to_inner <= INNER_DISTANCE) | (to_inner <= distances(is_other).min(axis=1))

    to_changwon = distances(is_changwon)
    stops["정류장수_500m"] = (to_changwon <= 500).sum(axis=1)
    stops["정류장수_1km"] = (to_changwon <= 1000).sum(axis=1)
    stops["같은이름_정류장수"] = stops["위치정류장수"].astype(int)
    stops["정류장수_200m"] = (to_changwon <= 200).sum(axis=1)
    stops["정류장수_2km"] = (to_changwon <= 2000).sum(axis=1)

    # 다른 시·군 버스나 시외버스도 서는 곳인지
    to_outside = distances(~is_changwon)
    stops["타지역_정류장수_150m"] = (to_outside <= 150).sum(axis=1)
    stops["타지역_최단거리"] = to_outside.min(axis=1).round(0)

    location_name = location["정류장명"].fillna("")
    for name, pattern in FACILITIES.items():
        is_facility = is_changwon & location_name.str.contains(pattern).values
        stops[f"시설거리_{name}"] = (distances(is_facility).min(axis=1) / 1000).round(3)

    for name, (lat, lon) in CENTERS.items():
        cx, cy = TO_XY.transform(lon, lat)
        stops[f"거리_{name}"] = (np.hypot(x - cx, y - cy) / 1000).round(2)
    stops["거리_가까운도심"] = stops[[f"거리_{n}" for n in CENTERS]].min(axis=1)

    col, row = (x // 1000).astype(int), (y // 1000).astype(int)
    around = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
    nearby = [(i, j) for i in range(-3, 4) for j in range(-3, 4)]
    codes = {cell_code(c + i, r + j) for c, r in zip(col, row) for i, j in nearby}
    grid = read_grid(codes)
    own = grid.loc[[cell_code(c, r) for c, r in zip(col, row)]].reset_index(drop=True)
    wide = sum(grid.loc[[cell_code(c + i, r + j) for c, r in zip(col, row)]].reset_index(drop=True) for i, j in around)
    for name in GRID_ITEMS:
        stops[f"{name}_1km"] = own[name].astype(int)
        stops[f"{name}_3km"] = wide[name].astype(int)

    # 1km 격자는 경계에서 값이 갑자기 바뀌므로, 격자 중심까지의 거리로 가중한 값도 만든다
    for label, width in KERNEL_WIDTHS.items():
        weighted = 0
        for i, j in nearby:
            gap = np.hypot((col + i) * 1000 + 500 - x, (row + j) * 1000 + 500 - y)
            cells = grid.loc[[cell_code(c + i, r + j) for c, r in zip(col, row)]].reset_index(drop=True)
            weighted = weighted + cells.mul(np.exp(-gap ** 2 / (2 * width ** 2)), axis=0)
        for name in GRID_ITEMS:
            stops[f"{name}_{label}가중"] = weighted[name].round(1)

    for name, pattern in NAME_FLAGS.items():
        stops[name] = stops["정류장명"].str.contains(pattern).astype(int)

    # 지역 단위 교차검증에 쓰는 3km 구역
    stops["구역"] = [f"{a}_{b}" for a, b in zip((x // 3000).astype(int), (y // 3000).astype(int))]

    keep = inside & (stops["총탑승인원"] > 0)
    print("위치가 연결된 정류장:", len(stops))
    print("창원 밖으로 판단해 제외:", (~inside).sum(), "/ 탑승 0명이라 제외:", (inside & (stops["총탑승인원"] == 0)).sum())
    print("제외된 창원 밖 정류장의 탑승 비중(%):",
          round(stops.loc[~inside, "총탑승인원"].sum() / stops["총탑승인원"].sum() * 100, 1))
    print("모델 데이터:", keep.sum(), "곳, 구역", stops.loc[keep, "구역"].nunique(), "개")

    drop = ["코드수", "비환승", "환승", "위치정류장수", "연결방법"]
    stops[keep].drop(columns=drop).to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print("저장:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
