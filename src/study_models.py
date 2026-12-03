"""Eight score regressors and two baselines for the teacher's comparison."""
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def study_models(seed=42, trees=200):
    def pipe(model, scale=False):
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler() if scale else "passthrough"),
            ("model", model),
        ])

    return {
        "mean_baseline": (pipe(DummyRegressor(strategy="mean")), {}),
        "median_baseline": (pipe(DummyRegressor(strategy="median")), {}),
        "ridge": (pipe(Ridge(), True), {"model__alpha": [1., 10., 100.]}),
        "elastic_net": (pipe(ElasticNet(max_iter=20000, random_state=seed), True),
                        {"model__alpha": [.01, .1], "model__l1_ratio": [.2, .8]}),
        "svr": (pipe(SVR(kernel="rbf"), True),
                {"model__C": [.1, 1.], "model__epsilon": [.05, .1]}),
        "knn": (pipe(KNeighborsRegressor(), True),
                {"model__n_neighbors": [1, 3], "model__weights": ["uniform", "distance"]}),
        "decision_tree": (pipe(DecisionTreeRegressor(random_state=seed)),
                          {"model__max_depth": [2, 4], "model__min_samples_leaf": [2, 5]}),
        "random_forest": (pipe(RandomForestRegressor(n_estimators=trees, random_state=seed, n_jobs=1)),
                          {"model__max_depth": [3, None], "model__min_samples_leaf": [2, 5]}),
        "extra_trees": (pipe(ExtraTreesRegressor(n_estimators=trees, random_state=seed, n_jobs=1)),
                        {"model__max_depth": [3, None], "model__min_samples_leaf": [2, 5]}),
        "gradient_boosting": (pipe(GradientBoostingRegressor(random_state=seed)),
                              {"model__n_estimators": [50, 100], "model__max_depth": [1, 2]}),
    }
