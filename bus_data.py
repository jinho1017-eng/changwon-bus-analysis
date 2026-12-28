"""탑승 엑셀과 운행시간표를 읽고 검사하는 함수, 그래프 글꼴 설정. 노트북과 스크립트가 함께 쓴다."""
import hashlib
import re

import pandas as pd

BOARDING_FILE = "경상남도 창원시_시내버스 탑승인원_20250605.xlsx"
TIMETABLE_FILE = "data/bus_timetable_20251115.csv"

# 분석에 쓴 원본의 지문과 크기. 원본이 바뀌면 결과를 새로 확인한 뒤 함께 고친다
BOARDING_SHA256 = "3704a098dd7520b9db8c0ea0de421b8ad99b3725aa8ce01a63a547490dc85d70"
ROUTE_COUNT = 144
STATION_ROWS = 3054
ROUTE_COLUMNS = ["시간대(1시간)", "비환승", "환승"]
STATION_COLUMNS = ["정류장코드", "정류장명", "비환승", "환승"]
HOURS = [f"{h:02d}:00~{h:02d}:59" for h in range(24)]


def to_count(values, where):
    """인원 열을 정수로 바꾼다. 숫자가 아니거나 비었거나 음수면 중단한다."""
    number = pd.to_numeric(values, errors="coerce")
    if number.isna().any():
        raise ValueError(f"{where}: 비었거나 숫자가 아닌 값 {int(number.isna().sum())}개")
    if (number < 0).any():
        raise ValueError(f"{where}: 음수 {int((number < 0).sum())}개")
    if (number % 1 != 0).any():
        raise ValueError(f"{where}: 정수가 아닌 값이 있음")
    return number.astype(int)


def check_columns(table, required, where):
    table = table.rename(columns=lambda c: str(c).strip())
    missing = [c for c in required if c not in table.columns]
    if missing:
        raise ValueError(f"{where}: 필요한 열이 없음 {missing} (있는 열: {list(table.columns)})")
    return table[required].copy()


def read_route_sheet(table, sheet):
    """노선 시트 하나를 검사해 시간대·비환승·환승·노선번호 표로 만든다."""
    where = f"시트 '{sheet}'"
    table = check_columns(table, ROUTE_COLUMNS, where)
    table.columns = ["시간대", "비환승", "환승"]
    table["시간대"] = table["시간대"].astype(str).str.strip()
    if table["시간대"].duplicated().any():
        raise ValueError(f"{where}: 시간대 중복 {table.loc[table['시간대'].duplicated(), '시간대'].tolist()}")
    if set(table["시간대"]) != set(HOURS):
        raise ValueError(f"{where}: 24개 시간대와 다름 {sorted(set(HOURS) ^ set(table['시간대']))}")
    for col in ["비환승", "환승"]:
        table[col] = to_count(table[col], f"{where} {col}")
    table["노선번호"] = str(sheet).split("(")[0].strip()
    return table


def read_station_sheet(table, sheet="정류장별 인원"):
    where = f"시트 '{sheet}'"
    table = check_columns(table, STATION_COLUMNS, where)
    if table[["정류장코드", "정류장명"]].isna().any().any():
        raise ValueError(f"{where}: 정류장코드나 정류장명이 빈 행이 있음")
    if table["정류장코드"].duplicated().any():
        raise ValueError(f"{where}: 정류장코드 중복")
    for col in ["비환승", "환승"]:
        table[col] = to_count(table[col], f"{where} {col}")
    return table


def load_boarding(path=BOARDING_FILE, check_file=True):
    """탑승 엑셀을 읽어 (정류장 표, 노선·시간대 표)를 돌려준다. 문제가 있으면 원인을 알리고 중단한다."""
    if check_file:
        with open(path, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        if digest != BOARDING_SHA256:
            raise ValueError(f"{path}가 분석에 쓴 원본과 다릅니다. 결과를 다시 확인한 뒤 BOARDING_SHA256을 고치세요.")
    sheets = pd.read_excel(path, sheet_name=None)
    (station_name, station), *routes = sheets.items()
    if len(routes) != ROUTE_COUNT:
        raise ValueError(f"노선 시트가 {ROUTE_COUNT}개가 아니라 {len(routes)}개입니다.")
    station = read_station_sheet(station, station_name)
    if len(station) != STATION_ROWS:
        raise ValueError(f"정류장이 {STATION_ROWS}행이 아니라 {len(station)}행입니다.")
    route = pd.concat([read_route_sheet(t, name) for name, t in routes], ignore_index=True)
    if route.duplicated(["노선번호", "시간대"]).any():
        raise ValueError("노선번호와 시간대가 중복된 행이 있습니다.")
    return station, route


def load_timetable(path=TIMETABLE_FILE):
    """운행시간표를 읽어 노선별 주간 운행횟수(시간표 기준 추정)를 붙인다."""
    table = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
    # "BRT급행(6000)"처럼 괄호 안에 번호가 있는 노선은 번호만 사용
    table["노선번호"] = table["노선번호"].str.extract(r"(\d+)\)?$")[0]
    # 3005번은 "11(토,휴일-14.5)"처럼 주말 횟수가 따로 있다. 나머지는 주말 횟수가 없어 매일 같다고 가정한다
    trips = table["운행횟수"].str.extract(r"^([\d.]+)(?:\(토,휴일-([\d.]+)\))?$").astype(float)
    table["평일횟수"], table["주말횟수"] = trips[0], trips[1].fillna(trips[0])
    table["주말횟수_표기"] = trips[1].notna()
    if table[["노선번호", "평일횟수"]].isna().any().any():
        raise ValueError("운행시간표에서 노선번호나 운행횟수를 읽지 못한 행이 있습니다.")
    table["주간운행횟수"] = table["평일횟수"] * 5 + table["주말횟수"] * 2
    return table


def riders_per_trip(route, timetable):
    """24시간 전체 탑승인원을 시간표의 주간 운행횟수로 나눈다. (연결된 노선, 시간표에 없는 노선)을 돌려준다."""
    # 72번과 72-1번은 시간표에 72번 두 줄로 들어 있으므로 양쪽 모두 72번으로 합친다
    split = set(timetable.loc[timetable["노선번호"].duplicated(), "노선번호"])

    def merged(name):
        base = re.sub(r"-1$", "", name)
        return base if base in split else name

    riders = route.assign(총탑승인원=route["비환승"] + route["환승"]).groupby("노선번호")["총탑승인원"].sum()
    riders = riders.groupby(merged).sum()
    trips = timetable.groupby("노선번호").agg(노선종류=("노선종류", "first"), 주간운행횟수=("주간운행횟수", "sum"))
    table = riders[riders > 0].to_frame().join(trips)
    missing = table.loc[table["주간운행횟수"].isna(), "총탑승인원"]
    table = table.dropna(subset=["주간운행횟수"])
    table["1회당탑승"] = table["총탑승인원"] / table["주간운행횟수"]
    if table["총탑승인원"].sum() + missing.sum() != riders.sum():
        raise ValueError("노선을 합치는 과정에서 탑승인원이 달라졌습니다.")
    return table, missing


KOREAN_FONTS = ["Malgun Gothic", "Apple SD Gothic Neo", "AppleGothic", "NanumGothic", "NanumBarunGothic",
                "Noto Sans CJK KR", "Noto Sans KR", "UnDotum"]


def set_korean_font(installed=None):
    """설치된 한글 글꼴을 찾아 쓴다. 없으면 기본 글꼴로 계속하고 설치 방법을 알려준다."""
    import logging
    import warnings

    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    plt.rcParams["axes.unicode_minus"] = False
    if installed is None:
        installed = {f.name for f in fm.fontManager.ttflist}
    font = next((f for f in KOREAN_FONTS if f in installed), None)
    if font:
        plt.rcParams["font.family"] = font
        return font
    plt.rcParams["font.family"] = "DejaVu Sans"
    warnings.filterwarnings("ignore", message="Glyph .* missing from")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    print("한글 글꼴이 없어 그래프의 한글이 네모로 보일 수 있습니다. 계산 결과에는 영향이 없습니다.")
    print("설치 예: (Linux) sudo apt-get install fonts-nanum / (Windows·macOS) 나눔고딕 설치 후 커널 다시 시작")
    return None
