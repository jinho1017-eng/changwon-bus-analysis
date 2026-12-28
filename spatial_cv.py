"""공간 분할 교차검증과 모델 비교 함수. 모델 노트북과 테스트가 함께 쓴다.

모든 위치는 EPSG:5179 좌표(m), 모든 인덱스는 전체 데이터에서의 행 위치(0부터)다.
"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ZONE_M = 3000
BUFFER_M = 2000
OUTER_FOLDS = 5
INNER_FOLDS = 4
MIN_TRAIN = 100

ALPHAS = np.logspace(-1, 4, 11)
RIDGE, FOREST, BOOSTING, AVERAGE = "선형회귀 (Ridge)", "랜덤포레스트", "그래디언트 부스팅", "세 모델 평균"
MEMBERS = [RIDGE, FOREST, BOOSTING]


def zone_ids(xy, zone_m=ZONE_M):
    """좌표계 원점에서 시작하는 정사각형 구역 이름. build_features.py의 구역과 같은 방식이다."""
    col, row = np.floor(np.asarray(xy) / zone_m).astype(int).T
    return np.array([f"{a}_{b}" for a, b in zip(col, row)])


def nearest_gap(xy, a, b):
    """a의 각 정류장에서 가장 가까운 b 정류장까지의 거리(m)"""
    diff = xy[a][:, None, :] - xy[b][None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)


def spatial_splits(xy, pool, n_splits, seed, zone_m=ZONE_M, buffer_m=BUFFER_M, min_train=MIN_TRAIN):
    """pool 안의 정류장을 학습·평가로 나눈다. zone_m=None이면 무작위로 나눈다."""
    pool = np.sort(np.asarray(pool))
    if len(np.unique(pool)) != len(pool):
        raise ValueError("같은 정류장이 두 번 들어 있습니다.")
    if zone_m is None:
        folds = KFold(n_splits, shuffle=True, random_state=seed).split(pool)
    else:
        zones = zone_ids(xy, zone_m)[pool]
        if len(np.unique(zones)) < n_splits:
            raise ValueError(f"구역이 {len(np.unique(zones))}개뿐이라 {n_splits}겹으로 나눌 수 없습니다.")
        folds = GroupKFold(n_splits, shuffle=True, random_state=seed).split(pool, groups=zones)
    result = []
    for train, test in folds:
        train, test = pool[train], pool[test]
        if buffer_m and len(train) and len(test):
            train = train[nearest_gap(xy, train, test) > buffer_m]
        if len(test) == 0 or len(train) < min_train:
            raise ValueError(f"학습 {len(train)}곳, 평가 {len(test)}곳: 정류장이 너무 적습니다 (학습 최소 {min_train}곳).")
        result.append((train, test))
    return result


def ridge_pipeline():
    return Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler()), ("ridge", Ridge())])


def make_model(name):
    if name == FOREST:
        return RandomForestRegressor(n_estimators=120, min_samples_leaf=5, max_features=0.4, n_jobs=1, random_state=42)
    if name == BOOSTING:
        return GradientBoostingRegressor(n_estimators=250, learning_rate=0.04, max_depth=3, min_samples_leaf=10,
                                         subsample=0.7, random_state=42)
    raise ValueError(name)


def tune_ridge(X, y, train, inner):
    """규제 강도를 학습 정류장 안의 공간 분할(inner)로 고른 뒤 학습 정류장 전체로 다시 학습한다.

    로그 변환과 표준화도 Pipeline 안에 있어 내부 학습 폴드에서만 적합된다.
    """
    local = [(np.searchsorted(train, a), np.searchsorted(train, b)) for a, b in inner]
    search = GridSearchCV(ridge_pipeline(), {"ridge__alpha": ALPHAS}, scoring="neg_mean_squared_error", cv=local)
    return search.fit(X[train], y[train])


def fit_members(X, y, train, inner, names=MEMBERS):
    """학습 정류장으로 모델들을 학습한다. Ridge만 내부 분할로 규제 강도를 고른다."""
    return {n: tune_ridge(X, y, train, inner) if n == RIDGE else make_model(n).fit(X[train], y[train]) for n in names}


def inner_seed(seed, fold):
    return 1000 * (seed + 1) + fold


def run_fold(feature_sets, y, xy, train, test, seed, how, names, select):
    """외부 폴드 하나를 계산한다. 평가 정류장(test)은 마지막 예측에만 쓴다."""
    inner = spatial_splits(xy, train, INNER_FOLDS, seed, **how)
    outer, scores, factors, alphas = {}, {}, {}, {}
    inner_order = np.concatenate([b for _, b in inner])
    for f, X in feature_sets.items():
        fitted = fit_members(X, y, train, inner, names)
        for n, m in fitted.items():
            outer[f, n] = m.predict(X[test])
        if RIDGE in fitted:
            alphas[f] = fitted[RIDGE].best_params_["ridge__alpha"]
        if set(MEMBERS) <= set(names):
            outer[f, AVERAGE] = np.mean([outer[f, n] for n in MEMBERS], axis=0)
        if not select:
            continue
        # 후보 비교용 점수: 학습 정류장 안에서만 계산
        oof = {}
        for n in names:
            model = lambda: ridge_pipeline().set_params(ridge__alpha=alphas[f]) if n == RIDGE else make_model(n)
            oof[n] = np.concatenate([model().fit(X[a], y[a]).predict(X[b]) for a, b in inner])
        oof[AVERAGE] = np.mean([oof[n] for n in MEMBERS], axis=0)
        for n, p in oof.items():
            scores[f, n] = r2_score(y[inner_order], p)
            factors[f, n] = np.expm1(y[inner_order]).sum() / np.expm1(p).sum()
    return outer, scores, factors, alphas


def cross_validate(feature_sets, y, xy, seeds, pool=None, names=MEMBERS, select=False,
                   zone_m=ZONE_M, buffer_m=BUFFER_M, n_jobs=-1):
    """같은 외부 폴드에서 모든 (변수 묶음, 모델)을 평가한다.

    pred[(변수, 모델)] : 반복 × 정류장 예측(로그). pool 밖의 정류장은 NaN
    select=True이면 폴드마다 학습 정류장 안의 점수로 고른 조합의 예측(nested)도 돌려준다.
    """
    pool = np.arange(len(y)) if pool is None else np.sort(np.asarray(pool))
    how = dict(zone_m=zone_m, buffer_m=buffer_m)
    tasks = [(k, i, train, test) for k, seed in enumerate(seeds)
             for i, (train, test) in enumerate(spatial_splits(xy, pool, OUTER_FOLDS, seed, **how))]
    done = Parallel(n_jobs=n_jobs, max_nbytes=None)(
        delayed(run_fold)(feature_sets, y, xy, train, test, inner_seed(seeds[k], i), how, names, select)
        for k, i, train, test in tasks)
    shape = (len(seeds), len(y))
    result = {"pred": {}, "alphas": [], "splits": tasks}
    if select:
        result |= {"nested": np.full(shape, np.nan), "factor": np.full(shape, np.nan), "choices": []}
    for (k, i, _, test), (outer, scores, factors, alphas) in zip(tasks, done):
        for key, p in outer.items():
            result["pred"].setdefault(key, np.full(shape, np.nan))[k, test] = p
        result["alphas"].append(alphas)
        if select:
            best = max(scores, key=scores.get)
            result["choices"].append((k, i, *best))
            result["nested"][k, test] = outer[best]
            result["factor"][k, test] = factors[best]
    return result


def mean_r2(y, runs, idx=None):
    """반복마다 R²를 구해 평균한다."""
    idx = np.arange(len(y)) if idx is None else idx
    return float(np.mean([r2_score(y[idx], run[idx]) for run in runs]))


def paired_zone_bootstrap(y, zones, old, new, subset=None, n_boot=2000, seed=0):
    """구역을 다시 뽑아 두 모델의 R² 차이를 구한다. 같은 표본 인덱스를 두 모델에 똑같이 쓴다."""
    subset = np.ones(len(y), bool) if subset is None else np.asarray(subset)
    members = [np.flatnonzero((zones == z) & subset) for z in np.unique(zones[subset])]
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, 3))
    for i in range(n_boot):
        idx = np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])
        a, b = mean_r2(y, old, idx), mean_r2(y, new, idx)
        out[i] = a, b, b - a
    return out
