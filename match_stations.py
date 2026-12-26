"""탑승 데이터의 정류장에 위도·경도를 연결한다.

두 데이터의 정류장코드 체계가 달라 이름으로 연결한다.
같은 이름의 정류장(양방향 등)은 구분할 수 없으므로 이름 단위로 합친다.

입력: 탑승인원 엑셀, data/station20261109.csv, data/station_mapping.csv
출력: data/station_location.csv
"""
import re

import numpy as np
import pandas as pd

BOARDING_FILE = "경상남도 창원시_시내버스 탑승인원_20250605.xlsx"
LOCATION_FILE = "data/station20261109.csv"
MAPPING_FILE = "data/station_mapping.csv"
OUTPUT_FILE = "data/station_location.csv"

MAX_SPREAD = 500       # 같은 이름의 정류장이 이 거리(m) 안에 모여 있어야 같은 장소로 본다
MIN_CLUSTER = 0.8      # 멀리 떨어진 예외가 있을 때, 이 비율 이상 모여 있으면 그 장소를 쓴다


def normalize(name):
    """띄어쓰기, 기호, 대소문자, 아파트/APT 표기 차이를 없앤다."""
    return re.sub(r"[^0-9A-Za-z가-힣]", "", name).upper().replace("아파트", "APT")


def distance_m(lat, lon, lat0, lon0):
    """창원 부근(북위 35.2도)에서 쓰는 근사 거리(m)."""
    return np.hypot((lat - lat0) * 111_000, (lon - lon0) * 91_000)


def locate(group):
    """같은 이름의 정류장들로 대표 위치를 정한다. 장소가 여러 곳이면 위치를 비운다."""
    def result(points, level):
        return pd.Series({"위도": points["위도"].median(), "경도": points["경도"].median(),
                          "위치정류장수": len(points), "위치수준": level})

    # 단축번호가 64로 시작하는 곳은 대부분 김해 등 시 외곽이라, 이름이 겹치면 나머지를 우선한다
    inner = group[~group["모바일단축번호"].fillna("").str.startswith("64")]
    for points in [group] if inner.empty else [group, inner]:
        dist = distance_m(points["위도"], points["경도"], points["위도"].median(), points["경도"].median())
        if (dist <= MAX_SPREAD).all():
            return result(points, "확실")
    close = points[dist <= MAX_SPREAD]
    if len(close) / len(points) >= MIN_CLUSTER:
        return result(close, "추정")
    return pd.Series({"위도": np.nan, "경도": np.nan, "위치정류장수": len(group), "위치수준": "여러 장소"})


def main():
    boarding = pd.read_excel(BOARDING_FILE, sheet_name=0)
    boarding.columns = ["정류장코드", "정류장명", "비환승", "환승"]
    boarding["key"] = boarding["정류장명"].map(normalize)

    mapping = pd.read_csv(MAPPING_FILE, encoding="utf-8-sig")
    mapping["key"] = mapping["탑승데이터_정류장명"].map(normalize)
    unknown = set(mapping["key"]) - set(boarding["key"])
    assert not unknown, f"탑승 데이터에 없는 이름: {unknown}"
    linked = mapping.dropna(subset=["위치파일_정류장명"]).set_index("key")
    linked["위치key"] = linked["위치파일_정류장명"].map(normalize)

    # 대응표에서 확실한 것은 같은 장소로 보고 합친다 (예: 마산대학종점 + 마산대학교종점).
    # 추정은 틀릴 수 있으므로 합치지 않고 위치만 가져온다.
    sure = linked.loc[linked["연결수준"] == "확실", "위치key"]
    guess = linked.loc[linked["연결수준"] == "추정", "위치key"]
    boarding["key"] = boarding["key"].map(sure).fillna(boarding["key"])

    # 합쳐진 곳은 탑승이 가장 많은 이름을 대표 이름으로 쓴다
    boarding["합"] = boarding["비환승"] + boarding["환승"]
    boarding["이름합"] = boarding.groupby("정류장명")["합"].transform("sum")
    boarding = boarding.sort_values(["이름합", "정류장코드"], ascending=[False, True])
    stops = boarding.groupby("key").agg(
        정류장명=("정류장명", "first"), 코드수=("정류장코드", "size"),
        비환승=("비환승", "sum"), 환승=("환승", "sum"))
    stops["총탑승인원"] = stops["비환승"] + stops["환승"]

    location = pd.read_csv(LOCATION_FILE, encoding="cp949", encoding_errors="replace", dtype=str)
    location = location[location["관리도시명"] == "창원BIS"].copy()
    location[["위도", "경도"]] = location[["위도", "경도"]].astype(float)
    location["key"] = location["정류장명"].map(normalize)
    place = location.groupby("key")[["위도", "경도", "모바일단축번호"]].apply(locate)

    assert linked["위치key"].isin(place.index).all(), "위치 파일에 없는 이름이 대응표에 있음"

    stops["위치key"] = stops.index
    stops.loc[guess.index, "위치key"] = guess
    stops = stops.join(place, on="위치key")

    by_mapping = stops.index.isin(guess.index) | stops.index.isin(sure)
    stops["연결방법"] = np.where(by_mapping, "대응표", "이름 일치")
    stops["연결수준"] = stops["위치수준"].fillna("미연결")
    stops.loc[stops.index.isin(guess.index) & stops["위도"].notna(), "연결수준"] = "추정"
    stops.loc[stops["위도"].isna(), "연결방법"] = ""

    total = stops["총탑승인원"].sum()
    summary = stops.groupby("연결수준")["총탑승인원"].agg(정류장수="size", 탑승인원="sum")
    summary["탑승비중(%)"] = (summary["탑승인원"] / total * 100).round(1)
    print(summary)
    print("위치가 연결된 탑승 비중(%):", round(stops.loc[stops["위도"].notna(), "총탑승인원"].sum() / total * 100, 1))

    columns = ["정류장명", "코드수", "비환승", "환승", "총탑승인원", "위도", "경도", "위치정류장수", "연결방법", "연결수준"]
    stops.sort_values("총탑승인원", ascending=False)[columns].to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print("저장:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
