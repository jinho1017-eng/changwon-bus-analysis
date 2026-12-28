"""탑승 데이터의 정류장에 위도·경도를 연결한다.

두 데이터의 정류장코드 체계가 달라 이름으로 연결한다.
같은 이름의 정류장(양방향 등)은 구분할 수 없으므로 이름 단위로 합친다.
대표 이름과 위치를 정할 때 탑승인원은 쓰지 않는다. 이름이 모델 입력이 되므로 정답이 새어 들어가기 때문이다.

입력: 탑승인원 엑셀, data/station20261109.csv, data/station_mapping.csv
출력: data/station_location.csv
"""
import re

import numpy as np
import pandas as pd
from pyproj import Transformer

from bus_data import load_boarding

LOCATION_FILE = "data/station20261109.csv"
MAPPING_FILE = "data/station_mapping.csv"
OUTPUT_FILE = "data/station_location.csv"

MAX_SPREAD = 500       # 같은 이름의 정류장이 이 거리(m) 안에 모여 있어야 같은 장소로 본다
MIN_CLUSTER = 0.8      # 멀리 떨어진 예외가 있을 때, 이 비율 이상 모여 있으면 그 장소를 쓴다

TO_XY = Transformer.from_crs(4326, 5179, always_xy=True)   # 위경도 → EPSG:5179 (m)


def normalize(name):
    """띄어쓰기, 기호, 대소문자, 아파트/APT 표기 차이를 없앤다."""
    return re.sub(r"[^0-9A-Za-z가-힣]", "", name).upper().replace("아파트", "APT")


def locate(group):
    """같은 이름의 정류장들로 대표 위치를 정한다. 장소가 여러 곳이면 위치를 비운다.

    단축번호나 밀집도로 일부 후보를 뺀 경우는 틀릴 수 있으므로 '추정'으로 남긴다.
    """
    def result(points, level, reason):
        return pd.Series({"위도": points["위도"].median(), "경도": points["경도"].median(),
                          "위치정류장수": len(points), "위치수준": level, "위치근거": reason})

    # 단축번호가 64로 시작하는 곳은 대부분 김해 등 시 외곽이라, 이름이 겹치면 나머지를 우선한다
    inner = group[~group["모바일단축번호"].fillna("").str.startswith("64")]
    filtered = 0 < len(inner) < len(group)
    for points, level, reason in [(group, "확실", ""), (inner, "추정", "단축번호 64 제외")][:1 + filtered]:
        dist = np.hypot(points["x"] - points["x"].median(), points["y"] - points["y"].median())
        if (dist <= MAX_SPREAD).all():
            return result(points, level, reason)
    close = points[dist <= MAX_SPREAD]
    if len(close) / len(points) >= MIN_CLUSTER:
        return result(close, "추정", " + ".join(filter(None, [reason, "떨어진 후보 제외"])))
    return pd.Series({"위도": np.nan, "경도": np.nan, "위치정류장수": len(group), "위치수준": "여러 장소",
                      "위치근거": "같은 이름이 여러 곳"})


def read_location(path=LOCATION_FILE):
    location = pd.read_csv(path, encoding="cp949", encoding_errors="replace", dtype=str)
    location[["위도", "경도"]] = location[["위도", "경도"]].astype(float)
    return location


def link(boarding, mapping, location):
    """탑승 정류장에 위치를 연결한 표를 만든다. 탑승인원은 합계를 낼 때만 쓴다."""
    boarding = boarding.assign(key=boarding["정류장명"].map(normalize))
    mapping = mapping.assign(key=mapping["탑승데이터_정류장명"].map(normalize))
    unknown = set(mapping["key"]) - set(boarding["key"])
    if unknown:
        raise ValueError(f"대응표에 탑승 데이터에 없는 이름이 있음: {unknown}")
    linked = mapping.dropna(subset=["위치파일_정류장명"]).set_index("key")
    linked["위치key"] = linked["위치파일_정류장명"].map(normalize)

    # 대응표에서 확실한 것은 같은 장소로 보고 합친다 (예: 마산대학종점 + 마산대학교종점).
    # 추정은 틀릴 수 있으므로 합치지 않고 위치만 가져온다.
    sure = linked.loc[linked["연결수준"] == "확실", "위치key"]
    guess = linked.loc[linked["연결수준"] == "추정", "위치key"]
    boarding["원래key"] = boarding["key"]
    boarding["key"] = boarding["key"].map(sure).fillna(boarding["key"])

    # 대표 이름: 위치 파일의 이름과 같은 표기 → 짧은 이름 → 가나다순. 탑승인원과 무관하게 정한다
    boarding["다른표기"] = boarding["원래key"] != boarding["key"]
    boarding["이름길이"] = boarding["정류장명"].str.len()
    boarding = boarding.sort_values(["다른표기", "이름길이", "정류장명", "정류장코드"])
    stops = boarding.groupby("key").agg(
        정류장명=("정류장명", "first"), 모든이름=("정류장명", lambda s: "|".join(sorted(set(s)))),
        코드수=("정류장코드", "size"), 비환승=("비환승", "sum"), 환승=("환승", "sum"))
    stops["총탑승인원"] = stops["비환승"] + stops["환승"]

    location = location[location["관리도시명"] == "창원BIS"].copy()
    location["key"] = location["정류장명"].map(normalize)
    location["x"], location["y"] = TO_XY.transform(location["경도"].values, location["위도"].values)
    place = location.groupby("key")[["위도", "경도", "x", "y", "모바일단축번호"]].apply(locate)
    if not linked["위치key"].isin(place.index).all():
        raise ValueError("위치 파일에 없는 이름이 대응표에 있음")

    stops["위치key"] = stops.index
    stops.loc[guess.index, "위치key"] = guess
    stops = stops.join(place, on="위치key")

    is_guess, has_place = stops.index.isin(guess.index), stops["위도"].notna()
    by_mapping = is_guess | stops.index.isin(sure)
    stops["연결방법"] = np.where(~has_place, "", np.where(by_mapping, "대응표", "이름 일치"))
    stops["연결수준"] = stops["위치수준"].fillna("미연결")
    stops.loc[is_guess & has_place, "연결수준"] = "추정"
    basis = pd.Series(np.where(is_guess, "대응표(추정)", np.where(by_mapping, "대응표(확실)", "이름 일치")), stops.index)
    extra = stops["위치근거"].fillna("")
    stops["연결근거"] = np.where(has_place, basis + np.where(extra != "", " + " + extra, ""),
                             np.where(extra != "", extra, "위치 파일에 같은 이름 없음"))
    columns = ["정류장명", "모든이름", "코드수", "비환승", "환승", "총탑승인원", "위도", "경도",
               "위치정류장수", "연결방법", "연결수준", "연결근거"]
    # 행 순서에도 탑승인원이 드러나지 않도록 이름순으로 둔다
    return stops.sort_values(["정류장명", "모든이름"])[columns].reset_index(drop=True)


def main():
    boarding, _ = load_boarding()
    stops = link(boarding, pd.read_csv(MAPPING_FILE, encoding="utf-8-sig"), read_location())

    total = stops["총탑승인원"].sum()
    if total != boarding["비환승"].sum() + boarding["환승"].sum():
        raise ValueError("연결 과정에서 탑승인원 합계가 달라졌습니다.")
    for by in ["연결수준", "연결근거"]:
        summary = stops.groupby(by)["총탑승인원"].agg(정류장수="size", 탑승인원="sum")
        summary["탑승비중(%)"] = (summary["탑승인원"] / total * 100).round(1)
        print(summary.sort_values("탑승인원", ascending=False), "\n")
    print("위치가 연결된 탑승 비중(%):", round(stops.loc[stops["위도"].notna(), "총탑승인원"].sum() / total * 100, 1))

    stops.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print("저장:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
