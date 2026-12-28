"""정류장 위치에 주변 인구·종사자·시설·정류장 밀집도를 붙여 모델 입력 데이터를 만든다.

입력: data/station_location.csv (match_stations.py의 결과), data/station20261109.csv, data/sgis_grid.zip
출력: data/model_features.csv

총탑승인원은 정답이므로 비환승·환승 인원은 입력 변수로 내보내지 않는다.
"""
import io
import re
import zipfile

import numpy as np
import pandas as pd

from match_stations import TO_XY, read_location

STATION_FILE = "data/station_location.csv"
GRID_FILE = "data/sgis_grid.zip"
OUTPUT_FILE = "data/model_features.csv"

INNER_DISTANCE = 600   # m

LETTERS = "가나다라마바사아"

# 도심까지의 거리를 재는 기준점 (옛 창원·마산·진해의 중심)
CENTERS = {"창원시청": (35.2277, 128.6797), "마산합성동": (35.2388, 128.5826), "진해구청": (35.1352, 128.7104)}

GRID_ITEMS = {
    "인구": ("인구", ["to_in_001"]),
    "청소년": ("인구", ["in_age_003", "in_age_004"]),                      # 10~19세
    "고령": ("인구", [f"in_age_{i:03d}" for i in range(14, 22)]),          # 65세 이상
    "종사자": ("종사자", ["to_em_020"]),
    # 2024년 자료는 11차 산업분류 (SGIS 코드집)
    "상업종사자": ("종사자", ["cp_bem_007", "cp_bem_009"]),                # 도소매, 숙박·음식점
    "교육종사자": ("종사자", ["cp_bem_016"]),
    "의료종사자": ("종사자", ["cp_bem_017"]),
}

# 일반철도역 이름 목록 (한국철도공사 역 이름, 지금 여객열차가 서는지는 구분하지 않음).
# '자유무역지역', '진영역사공원' 같은 이름이 역으로 잡히지 않도록 목록에 있는 이름만 역으로 본다
RAIL_STATIONS = ["창원", "창원중앙", "남창원", "마산", "중리", "진해", "경화", "성주사", "함안", "진영"]
RAIL_PATTERN = rf"(?<![가-힣])(?:{'|'.join(RAIL_STATIONS)})역(?!사)"
MART_PATTERN = "백화점|(?<!스)마트|아울렛"           # '스마트업파크' 제외
HOSPITAL_PATTERN = "병원|의료원"

# 정류장 이름(합쳐진 곳은 모든 이름)에 하나라도 있으면 1
NAME_FLAGS = {
    "이름_종점터미널": "종점|터미널|환승센터",
    "이름_학교": "학교|대학(?!병원)|초교|중교|고교|여고",               # 대학병원 제외
    "이름_아파트": "아파트|APT|맨션|[0-9]단지|빌라",                    # 산업단지·이주단지 제외
    "이름_시장상가": f"시장|상가|{MART_PATTERN}",
    "이름_병원": HOSPITAL_PATTERN,
    "이름_마을": "^(?!.*(?:아파트|APT)).*(?:마을(?!금고)|부락)",         # 새마을금고, 아파트 이름 제외
    "이름_역": RAIL_PATTERN,
    "이름_관공서": "시청|(?<!교)구청|주민센터|행정복지|우체국|보건소",      # 교구청(종교 시설) 제외
    "이름_교차로": "삼거리|사거리|오거리|(?<!문화)(?<!만남의)광장|로터리",  # 문화광장, 만남의광장 제외
    "이름_입구": "입구",
}

# 이름으로 찾은 주요 시설 앞 정류장. 가장 가까운 곳까지의 거리를 입력으로 쓴다
FACILITIES = {
    "역": RAIL_PATTERN,
    "터미널": "터미널",
    "대학": "대학교|폴리텍|(?:경남대|창원대)(?![가-힣]*(?:도서관|아파트))",   # 경남대표도서관, 창원대산 아파트 제외
    "병원": HOSPITAL_PATTERN,
    "시장": "시장",
    "백화점마트": MART_PATTERN,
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
    with zipfile.ZipFile(GRID_FILE) as z:
        files = find_grid_files(z.namelist(), prefixes)
        tables = {
            kind: pd.concat([pd.read_csv(io.BytesIO(z.read(files[kind, p])), encoding="cp949") for p in prefixes])
            for kind in ["인구", "종사자"]
        }
    return summarize_grid(tables, codes)


def summarize_grid(tables, codes, report=True):
    """격자별 합계를 만든다. 값이 없는 격자와 항목은 0으로 둔다.

    0으로 두는 근거 (SGIS 통계자료 이용안내와 자료의 합계로 확인)
    - 작은 값은 비공개(N/A)가 아니라 0이나 기준값(인구 5, 사업체 부문 3)으로 바꿔 공개한다.
      그래서 자료에 적힌 0은 '0명'이 아니라 '0명이거나 아주 적음'이다.
    - 격자나 항목의 행이 아예 없는 경우의 뜻은 안내에 없다. 다만 공개된 격자의 인구를 모두 더하면
      약 5,183만 명으로 2024년 공식 총인구(5,180만 6천 명)와 거의 같고, 연령 항목이 빠진 격자도
      남은 연령의 합이 총인구보다 작지 않다. 빠진 곳에 드러나지 않은 인구가 많지 않다고 보는 근거다 (추정).
    """
    grid = pd.DataFrame(index=pd.Index(sorted(codes), name="격자코드"))
    for kind, t in tables.items():
        value = pd.to_numeric(t["통계값"], errors="coerce")
        if value.isna().any():
            raise ValueError(f"{kind} 통계에 비공개(N/A)이거나 숫자가 아닌 값 {int(value.isna().sum())}개가 있어 0으로 볼 수 없습니다.")
        if t.duplicated(["격자코드", "통계항목"]).any():
            raise ValueError(f"{kind} 통계에 격자와 항목이 중복된 행이 있습니다.")
        grid[f"{kind}_격자없음"] = ~grid.index.isin(t["격자코드"])
    for col, (kind, items) in GRID_ITEMS.items():
        t = tables[kind]
        absent = set(items) - set(t["통계항목"])
        if absent:
            raise ValueError(f"{kind} 통계 전체에 {col} 항목이 없습니다: {sorted(absent)}")
        grid[col] = t[t["통계항목"].isin(items)].groupby("격자코드")["통계값"].sum()
        if report:
            no_item = grid[col].isna() & ~grid[f"{kind}_격자없음"]
            print(f"  {col}: 격자 {len(grid)}개 중 격자 없음 {int(grid[f'{kind}_격자없음'].sum())}, "
                  f"항목 없음 {int(no_item.sum())}, 공개된 0 {int((grid[col] == 0).sum())}")
    values = list(GRID_ITEMS)
    grid[values] = grid[values].fillna(0)
    return grid


def name_flags(all_names):
    """합쳐진 정류장은 모든 이름('|'로 구분)을 하나씩 확인해 하나라도 맞으면 1로 한다."""
    return pd.DataFrame({
        flag: [int(any(re.search(pattern, n) for n in names.split("|"))) for names in all_names]
        for flag, pattern in NAME_FLAGS.items()
    }, index=all_names.index)


def build(stops, location):
    """위치가 연결된 정류장에 입력 변수를 붙인다. 탑승인원은 입력 계산에 쓰지 않는다."""
    stops = stops[stops["위도"].notna()].reset_index(drop=True)
    x, y = TO_XY.transform(stops["경도"].values, stops["위도"].values)

    stops["X좌표"], stops["Y좌표"] = x.round(2), y.round(2)   # EPSG:5179 (m)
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
    missing = [f"{kind}_격자없음" for kind in ["인구", "종사자"]]
    grid, no_grid = grid.drop(columns=missing), grid[missing].any(axis=1)
    own = grid.loc[[cell_code(c, r) for c, r in zip(col, row)]].reset_index(drop=True)
    wide = sum(grid.loc[[cell_code(c + i, r + j) for c, r in zip(col, row)]].reset_index(drop=True) for i, j in around)
    stops["격자통계없음"] = no_grid.loc[[cell_code(c, r) for c, r in zip(col, row)]].astype(int).values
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

    stops = stops.join(name_flags(stops["모든이름"]))

    # 지역 단위 교차검증에 쓰는 3km 구역
    stops["구역"] = [f"{a}_{b}" for a, b in zip((x // 3000).astype(int), (y // 3000).astype(int))]
    stops["창원시내"] = inside
    return stops


def main():
    stops = build(pd.read_csv(STATION_FILE), read_location())
    inside = stops["창원시내"]

    # 표본 선정: 탑승 1건 이상. 입력 변수를 모두 만든 뒤에 적용한다
    keep = inside & (stops["총탑승인원"] > 0)
    print("위치가 연결된 정류장:", len(stops))
    print("창원 밖으로 판단해 제외:", (~inside).sum(), "/ 탑승 0명이라 제외:", (inside & (stops["총탑승인원"] == 0)).sum())
    print("제외된 창원 밖 정류장의 탑승 비중(%):",
          round(stops.loc[~inside, "총탑승인원"].sum() / stops["총탑승인원"].sum() * 100, 1))
    print("모델 데이터:", keep.sum(), "곳, 구역", stops.loc[keep, "구역"].nunique(), "개")

    drop = ["모든이름", "코드수", "비환승", "환승", "위치정류장수", "연결방법", "창원시내"]
    stops[keep].drop(columns=drop).to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print("저장:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
