"""v29 — 모델 계열 다양성(XGBoost / 신경망) 스택 입력 진단.

이 스크립트는 v21 baseline frame 위에서만 동작하는 진단 전용 하네스다.
notebooks/*.ipynb와 src/script.py는 변경하지 않는다.

사전 등록 config
----------------
    baseline  : [LGB, CB]
    plus_xgb  : [LGB, CB, XGB]
    plus_nn   : [LGB, CB, NN]
    plus_both : [LGB, CB, XGB, NN]

각 arm(2022, 2024)에서 모든 모델을 seed={42,43,44}로 학습한다. 각 seed의
홀드아웃 예측과 5-fold OOF를 먼저 평균한 뒤, config별로 LogisticRegression을
평균 OOF에 fit하고 평균 홀드아웃 예측을 평가한다. 이것이 이 실험의 공식
3-seed mean-prediction score다. 추가로 seed별 OOF 스택 점수도 산출해
seed noise와 표준편차를 기록한다.

OOF의 5-fold는 이번 과제의 런타임 예산에 맞춘 것이다. v21에서 보고된 10-fold
점수 875.71과 이 스크립트의 5-fold 기준선은 직접 비교하지 않는다.

실행:
    .venv311/bin/python -u docs/diversity_diagnostic.py \
        > docs/diversity.log 2>&1 &
"""

import argparse
import gc
import os
import random
import sys
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tenfold_stacking_diagnostic as tenfold  # noqa: E402
from id_feature_diagnostic import score_raw  # noqa: E402
from season_decomp2_diagnostic import build_frame  # noqa: E402


DATA_DIR = tenfold.DATA_DIR
ID_COL = tenfold.ID_COL
TARGET = tenfold.TARGET
CAT_COLS = list(tenfold.CAT_COLS)
TK_KEYS = list(tenfold.TK_KEYS)

HOLDOUT_SEASONS = (2022, 2024)
SEEDS = (42, 43, 44)
N_SPLITS = 5
OOF_RANDOM_STATE = 42
NN_BATCH_SIZE = 4096
NN_MAX_EPOCHS = 30
NN_PATIENCE = 5
NN_LR = 1e-3
NN_WEIGHT_DECAY = 1e-4
NN_DROPOUT = 0.2

BASELINE = "baseline"
CONFIG_INPUTS = {
    BASELINE: ("lgb", "cb"),
    "plus_xgb": ("lgb", "cb", "xgb"),
    "plus_nn": ("lgb", "cb", "nn"),
    "plus_both": ("lgb", "cb", "xgb", "nn"),
}
CONFIGS = tuple(CONFIG_INPUTS)
MODEL_ORDER = ("lgb", "cb", "xgb", "nn")

TK_USECOLS = [
    "season",
    *TK_KEYS,
    "pitch_type_group",
    "rel_speed",
    "spin_rate",
    "induced_vert_break",
    "horz_break",
    "extension",
    "rel_height",
    "rel_side",
    "zone_speed",
]

XGB_BASE_PARAMS = dict(
    learning_rate=0.03,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    min_child_weight=50,
    tree_method="hist",
    early_stopping_rounds=50,
    eval_metric="logloss",
    enable_categorical=True,
    objective="binary:logistic",
    n_jobs=-1,
    verbosity=0,
)


def log(message=""):
    print(message, flush=True)


def configure_torch(requested=None):
    """CPU thread 수를 고정해 GBDT와 NN이 서로 과도하게 oversubscribe하지 않게 한다."""
    available = os.cpu_count() or 1
    # 이 환경에서 torch 2.13의 대형 randperm/OMP 경로가 다중 thread일 때
    # 정체한 실측이 있어, 기본값은 안정적인 단일 thread로 둔다. 명시적으로
    # --torch-threads를 주면 그 값으로 재현 가능한 실험을 할 수 있다.
    n_threads = int(requested or 1)
    n_threads = max(1, min(n_threads, available))
    torch.set_num_threads(n_threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # 이미 다른 torch 연산이 시작된 프로세스에서 재호출될 때만 발생한다.
        pass
    return n_threads


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def lgb_params(seed):
    params = dict(tenfold.LGB_PARAMS)
    params["random_state"] = int(seed)
    return params


def cb_params(seed):
    params = dict(tenfold.CB_PARAMS)
    params["random_seed"] = int(seed)
    return params


def xgb_params(seed, with_early_stopping=True):
    params = dict(XGB_BASE_PARAMS)
    params["random_state"] = int(seed)
    if not with_early_stopping:
        # OOF는 arm validation에서 고른 tree count를 고정해 현재 kfold_oof()
        # 의 LGB/CB 동작과 맞춘다. early stopping 자체는 validation fit에서 사용한다.
        params.pop("early_stopping_rounds", None)
    return params


def prepare_inputs(S, train, tk_raw, features):
    """build_frame()으로 v21(110개) frame을 만들고 두 모델용 입력을 준비한다."""
    fe, base_features, tr_raw, va_raw, sub_idx = build_frame(S, train, tk_raw, features)
    if len(base_features) != 110:
        raise AssertionError(
            f"v21 baseline feature 수 불일치 @S={S}: {len(base_features)} != 110"
        )

    X_all = fe[base_features].copy()
    for col in CAT_COLS:
        X_all[col] = X_all[col].astype("category")

    is_val = fe["season"].to_numpy() == S
    X_tr = X_all.loc[~is_val]
    X_va = X_all.loc[is_val]
    y_tr = fe.loc[~is_val, TARGET].copy()
    y_va = fe.loc[is_val, TARGET].copy()

    X_tr_cb = X_tr.copy()
    X_va_cb = X_va.copy()
    for col in CAT_COLS:
        X_tr_cb[col] = X_tr_cb[col].astype(str)
        X_va_cb[col] = X_va_cb[col].astype(str)

    cat_idx = [base_features.index(col) for col in CAT_COLS]
    return {
        "S": S,
        "fe": fe,
        "features": list(base_features),
        "tr_raw": tr_raw,
        "va_raw": va_raw,
        "sub_idx": sub_idx,
        "X_tr": X_tr,
        "X_va": X_va,
        "X_tr_cb": X_tr_cb,
        "X_va_cb": X_va_cb,
        "y_tr": y_tr,
        "y_va": y_va,
        "cat_idx": cat_idx,
    }


def fit_lgb_validation(X_tr, X_va, y_tr, y_va, seed):
    started = time.time()
    model = lgb.LGBMClassifier(n_estimators=2000, **lgb_params(seed))
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="binary_logloss",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_iter = int(model.best_iteration_ or 2000)
    prediction = model.predict_proba(X_va)[:, 1]
    score, brier = score_raw(y_va, prediction)
    del model
    gc.collect()
    return prediction, best_iter, score, brier, time.time() - started


def fit_cb_validation(X_tr_cb, X_va_cb, y_tr, y_va, cat_idx, seed):
    started = time.time()
    model = CatBoostClassifier(
        iterations=3000,
        early_stopping_rounds=50,
        **cb_params(seed),
    )
    model.fit(
        Pool(X_tr_cb, y_tr, cat_features=cat_idx),
        eval_set=Pool(X_va_cb, y_va, cat_features=cat_idx),
        use_best_model=True,
    )
    best_iteration_zero_based = model.get_best_iteration()
    best_iter = int(best_iteration_zero_based + 1)
    if best_iter <= 0:
        best_iter = 3000
    prediction = model.predict_proba(X_va_cb)[:, 1]
    score, brier = score_raw(y_va, prediction)
    del model
    gc.collect()
    return prediction, best_iter, score, brier, time.time() - started


def fit_xgb_validation(X_tr, X_va, y_tr, y_va, seed):
    started = time.time()
    model = xgb.XGBClassifier(n_estimators=2000, **xgb_params(seed, True))
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        verbose=False,
    )
    best_iteration_zero_based = getattr(model, "best_iteration", None)
    best_iter = int(best_iteration_zero_based + 1) if best_iteration_zero_based is not None else 2000
    best_iter = max(1, min(best_iter, 2000))
    prediction = model.predict_proba(X_va)[:, 1]
    score, brier = score_raw(y_va, prediction)
    del model
    gc.collect()
    return prediction, best_iter, score, brier, time.time() - started


class DiversityMLP(nn.Module):
    def __init__(self, n_numeric, cardinalities):
        super().__init__()
        self.embeddings = nn.ModuleList()
        embedding_dims = []
        for card in cardinalities:
            dim = min(50, (int(card) + 1) // 2)
            dim = max(1, dim)
            self.embeddings.append(nn.Embedding(int(card) + 1, dim))
            embedding_dims.append(dim)

        input_dim = int(n_numeric) + sum(embedding_dims)
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(NN_DROPOUT),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(NN_DROPOUT),
            nn.Linear(128, 1),
        )

    def forward(self, numeric, categorical):
        pieces = [numeric]
        pieces.extend(embedding(cat) for embedding, cat in zip(self.embeddings, categorical))
        return self.network(torch.cat(pieces, dim=1)).squeeze(1)


def _numeric_arrays(X_fit, X_apply, numeric_cols):
    fit_num = X_fit[numeric_cols].apply(pd.to_numeric, errors="coerce")
    apply_num = X_apply[numeric_cols].apply(pd.to_numeric, errors="coerce")
    fit_num = fit_num.replace([np.inf, -np.inf], np.nan)
    apply_num = apply_num.replace([np.inf, -np.inf], np.nan)

    medians = fit_num.median()
    fit_num = fit_num.fillna(medians).fillna(0.0)
    apply_num = apply_num.fillna(medians).fillna(0.0)

    means = fit_num.mean()
    stds = fit_num.std(ddof=0)
    stds = stds.where(np.isfinite(stds) & (stds > 1e-6), 1.0)
    fit_arr = ((fit_num - means) / stds).to_numpy(dtype=np.float32)
    apply_arr = ((apply_num - means) / stds).to_numpy(dtype=np.float32)
    return fit_arr, apply_arr


def _categorical_arrays(X_fit, X_apply, cat_cols):
    fit_arrays = []
    apply_arrays = []
    cardinalities = []
    for col in cat_cols:
        fit_values = X_fit[col].astype("object")
        apply_values = X_apply[col].astype("object")
        known = pd.Index(pd.unique(fit_values.dropna()))
        mapping = {value: i + 1 for i, value in enumerate(known)}
        fit_ids = fit_values.map(mapping).fillna(0).to_numpy(dtype=np.int64)
        apply_ids = apply_values.map(mapping).fillna(0).to_numpy(dtype=np.int64)
        fit_arrays.append(fit_ids)
        apply_arrays.append(apply_ids)
        cardinalities.append(len(mapping))
    return fit_arrays, apply_arrays, cardinalities


def prepare_nn_arrays(X_fit, X_apply, feature_cols):
    numeric_cols = [col for col in feature_cols if col not in CAT_COLS]
    fit_num, apply_num = _numeric_arrays(X_fit, X_apply, numeric_cols)
    fit_cat, apply_cat, cardinalities = _categorical_arrays(X_fit, X_apply, CAT_COLS)
    return fit_num, apply_num, fit_cat, apply_cat, cardinalities


def _nn_predict(model, numeric, categorical):
    model.eval()
    with torch.no_grad():
        numeric_tensor = torch.from_numpy(numeric)
        categorical_tensors = [torch.from_numpy(values) for values in categorical]
        outputs = []
        chunk_size = 65536
        for start in range(0, len(numeric), chunk_size):
            end = min(start + chunk_size, len(numeric))
            logits = model(
                numeric_tensor[start:end],
                [values[start:end] for values in categorical_tensors],
            )
            outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs).astype(np.float64, copy=False)


def _nn_train(
    fit_num,
    apply_num,
    fit_cat,
    apply_cat,
    y_fit,
    cardinalities,
    seed,
    epochs,
    validation_num=None,
    validation_cat=None,
    validation_y=None,
    early_stop=False,
):
    seed_everything(seed)
    model = DiversityMLP(fit_num.shape[1], cardinalities)
    optimizer = torch.optim.AdamW(model.parameters(), lr=NN_LR, weight_decay=NN_WEIGHT_DECAY)

    # DataLoader(shuffle=True)는 매 epoch마다 대형 torch.randperm을 만들며,
    # 이 머신의 PyTorch 2.13/macOS 조합에서는 70만 행 이상에서 OpenMP barrier가
    # 장시간 정체했다. numpy permutation은 같은 seed 기반 셔플을 유지하면서
    # 그 경로를 피한다.
    fit_numeric_tensor = torch.from_numpy(fit_num)
    fit_categorical_tensors = [torch.from_numpy(values) for values in fit_cat]
    fit_target_tensor = torch.from_numpy(np.asarray(y_fit, dtype=np.float32))

    best_state = None
    best_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, int(epochs) + 1):
        model.train()
        order = np.random.permutation(len(fit_numeric_tensor))
        for start in range(0, len(order), NN_BATCH_SIZE):
            end = min(start + NN_BATCH_SIZE, len(order))
            if end - start == 1:
                # BatchNorm1d는 단일 행 batch를 학습 모드에서 처리할 수 없다.
                continue
            batch_idx = torch.from_numpy(order[start:end])
            numeric_batch = fit_numeric_tensor.index_select(0, batch_idx)
            categorical_batch = [
                values.index_select(0, batch_idx) for values in fit_categorical_tensors
            ]
            target_batch = fit_target_tensor.index_select(0, batch_idx)
            optimizer.zero_grad(set_to_none=True)
            logits = model(numeric_batch, categorical_batch)
            loss = F.binary_cross_entropy_with_logits(logits, target_batch)
            loss.backward()
            optimizer.step()

        if early_stop:
            model.eval()
            with torch.no_grad():
                val_numeric = torch.from_numpy(validation_num)
                val_categorical = [torch.from_numpy(values) for values in validation_cat]
                val_target = torch.from_numpy(np.asarray(validation_y, dtype=np.float32))
                val_logits = []
                for start in range(0, len(val_numeric), 65536):
                    end = min(start + 65536, len(val_numeric))
                    val_logits.append(
                        model(
                            val_numeric[start:end],
                            [values[start:end] for values in val_categorical],
                        )
                    )
                val_logits = torch.cat(val_logits)
                val_loss = float(
                    F.binary_cross_entropy_with_logits(val_logits, val_target).item()
                )

            if val_loss < best_loss - 1e-8:
                best_loss = val_loss
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                bad_epochs = 0
            else:
                bad_epochs += 1
            if bad_epochs >= NN_PATIENCE:
                break

    if early_stop:
        if best_state is None:
            raise RuntimeError("NN early stopping에서 best state를 기록하지 못했다")
        # 조기종료된 마지막 epoch가 아니라 validation logloss 최저 epoch를 복원한다.
        model.load_state_dict(best_state)
    else:
        best_epoch = int(epochs)

    prediction = _nn_predict(model, apply_num, apply_cat)
    del model, optimizer, fit_numeric_tensor, fit_categorical_tensors, fit_target_tensor
    gc.collect()
    return prediction, best_epoch, best_loss


def fit_nn_validation(X_tr, X_va, y_tr, y_va, feature_cols, seed):
    started = time.time()
    fit_num, val_num, fit_cat, val_cat, cardinalities = prepare_nn_arrays(
        X_tr, X_va, feature_cols
    )
    prediction, best_epoch, best_loss = _nn_train(
        fit_num,
        val_num,
        fit_cat,
        val_cat,
        y_tr.to_numpy(copy=False),
        cardinalities,
        seed,
        NN_MAX_EPOCHS,
        validation_num=val_num,
        validation_cat=val_cat,
        validation_y=y_va.to_numpy(copy=False),
        early_stop=True,
    )
    score, brier = score_raw(y_va, prediction)
    return prediction, best_epoch, best_loss, score, brier, time.time() - started


def seeded_base_oof(X_tr, X_tr_cb, y_tr, best_lgb, best_cb, cat_idx, seed):
    """기존 kfold_oof()를 seed별로 호출한다. fold 배정은 항상 random_state=42."""
    old_lgb_seed = tenfold.LGB_PARAMS["random_state"]
    old_cb_seed = tenfold.CB_PARAMS["random_seed"]
    tenfold.LGB_PARAMS["random_state"] = int(seed)
    tenfold.CB_PARAMS["random_seed"] = int(seed)
    try:
        lgb_oof, cb_oof, y_oof = tenfold.kfold_oof(
            X_tr,
            X_tr_cb,
            y_tr,
            best_lgb,
            best_cb,
            cat_idx,
            n_splits=N_SPLITS,
            random_state=OOF_RANDOM_STATE,
        )
    finally:
        tenfold.LGB_PARAMS["random_state"] = old_lgb_seed
        tenfold.CB_PARAMS["random_seed"] = old_cb_seed
    return lgb_oof, cb_oof, y_oof


def xgb_oof(X_tr, y_tr, best_iter, seed):
    started = time.time()
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=OOF_RANDOM_STATE)
    X_reset = X_tr.reset_index(drop=True)
    y_reset = y_tr.reset_index(drop=True)
    output = np.zeros(len(X_reset), dtype=np.float64)
    for fold_i, (train_idx, oof_idx) in enumerate(kf.split(X_reset), start=1):
        fold_started = time.time()
        model = xgb.XGBClassifier(
            n_estimators=int(best_iter),
            **xgb_params(seed, with_early_stopping=False),
        )
        model.fit(
            X_reset.iloc[train_idx],
            y_reset.iloc[train_idx],
            verbose=False,
        )
        output[oof_idx] = model.predict_proba(X_reset.iloc[oof_idx])[:, 1]
        del model
        gc.collect()
        log(
            f"      XGB OOF fold {fold_i}/{N_SPLITS} :: "
            f"{time.time() - fold_started:.1f}s"
        )
    log(f"      XGB OOF complete :: {(time.time() - started) / 60:.1f}min")
    return output, y_reset.to_numpy(copy=True)


def nn_oof(X_tr, y_tr, feature_cols, best_epoch, seed):
    started = time.time()
    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=OOF_RANDOM_STATE)
    X_reset = X_tr.reset_index(drop=True)
    y_reset = y_tr.reset_index(drop=True)
    output = np.zeros(len(X_reset), dtype=np.float64)
    for fold_i, (train_idx, oof_idx) in enumerate(kf.split(X_reset), start=1):
        fold_started = time.time()
        X_fit = X_reset.iloc[train_idx]
        X_apply = X_reset.iloc[oof_idx]
        fit_num, apply_num, fit_cat, apply_cat, cardinalities = prepare_nn_arrays(
            X_fit, X_apply, feature_cols
        )
        prediction, _, _ = _nn_train(
            fit_num,
            apply_num,
            fit_cat,
            apply_cat,
            y_reset.iloc[train_idx].to_numpy(copy=False),
            cardinalities,
            seed + fold_i * 1009,
            max(1, int(best_epoch)),
            early_stop=False,
        )
        output[oof_idx] = prediction
        del X_fit, X_apply, fit_num, apply_num, fit_cat, apply_cat, cardinalities
        gc.collect()
        log(
            f"      NN OOF fold {fold_i}/{N_SPLITS} :: "
            f"{time.time() - fold_started:.1f}s"
        )
    log(f"      NN OOF complete :: {(time.time() - started) / 60:.1f}min")
    return output, y_reset.to_numpy(copy=True)


def _stack_row(config, S, y_val, val_by_seed, oof_by_seed, y_oof_by_seed, elapsed_min):
    inputs = CONFIG_INPUTS[config]
    val_mean = np.column_stack([
        np.mean([val_by_seed[seed][model] for seed in SEEDS], axis=0)
        for model in inputs
    ])
    oof_mean = np.column_stack([
        np.mean([oof_by_seed[seed][model] for seed in SEEDS], axis=0)
        for model in inputs
    ])
    y_oof = y_oof_by_seed[SEEDS[0]]

    official_stack = LogisticRegression()
    official_stack.fit(oof_mean, y_oof)
    official_prediction = official_stack.predict_proba(val_mean)[:, 1]
    official_score, official_brier = score_raw(y_val, official_prediction)
    official_oof_prediction = official_stack.predict_proba(oof_mean)[:, 1]
    official_oof_score, official_oof_brier = score_raw(y_oof, official_oof_prediction)

    seed_scores = {}
    seed_oof_scores = {}
    seed_coefficients = {}
    for seed in SEEDS:
        seed_stack = LogisticRegression()
        seed_oof = np.column_stack([oof_by_seed[seed][model] for model in inputs])
        seed_val = np.column_stack([val_by_seed[seed][model] for model in inputs])
        seed_stack.fit(seed_oof, y_oof_by_seed[seed])
        seed_prediction = seed_stack.predict_proba(seed_val)[:, 1]
        seed_oof_prediction = seed_stack.predict_proba(seed_oof)[:, 1]
        seed_scores[seed] = float(score_raw(y_val, seed_prediction)[0])
        seed_oof_scores[seed] = float(score_raw(y_oof, seed_oof_prediction)[0])
        seed_coefficients[seed] = {
            model: float(coef)
            for model, coef in zip(inputs, seed_stack.coef_[0])
        }
        seed_coefficients[seed]["intercept"] = float(seed_stack.intercept_[0])
        del seed_stack

    row = {
        "row_type": "config",
        "holdout_season": int(S),
        "variant": config,
        "inputs": "+".join(inputs),
        "n_inputs": len(inputs),
        "score_3seed_mean_prediction": float(official_score),
        "brier_3seed_mean_prediction": float(official_brier),
        "score_mean_of_seed_scores": float(np.mean(list(seed_scores.values()))),
        "holdout_seed_sd": float(np.std(list(seed_scores.values()), ddof=1)),
        "oof_score_3seed_mean_prediction": float(official_oof_score),
        "oof_brier_3seed_mean_prediction": float(official_oof_brier),
        "oof_score_mean_of_seed_scores": float(np.mean(list(seed_oof_scores.values()))),
        "oof_seed_sd": float(np.std(list(seed_oof_scores.values()), ddof=1)),
        "meta_intercept": float(official_stack.intercept_[0]),
        "elapsed_min": float(elapsed_min),
    }
    for model in MODEL_ORDER:
        row[f"meta_coef_{model}"] = (
            float(official_stack.coef_[0][inputs.index(model)]) if model in inputs else np.nan
        )
        for seed in SEEDS:
            row[f"score_seed_{seed}"] = float(seed_scores[seed])
            row[f"oof_score_seed_{seed}"] = float(seed_oof_scores[seed])
            row[f"meta_coef_{model}_seed_{seed}"] = (
                seed_coefficients[seed].get(model, np.nan)
            )
        row[f"meta_coef_{model}_seed_mean"] = float(
            np.mean([
                seed_coefficients[seed].get(model, np.nan)
                for seed in SEEDS
            ])
        ) if model in inputs else np.nan
    for seed in SEEDS:
        row[f"meta_intercept_seed_{seed}"] = seed_coefficients[seed]["intercept"]

    for model in MODEL_ORDER:
        mean_prediction = np.mean([val_by_seed[seed][model] for seed in SEEDS], axis=0)
        solo_score, solo_brier = score_raw(y_val, mean_prediction)
        row[f"solo_{model}_score_3seed_mean_prediction"] = float(solo_score)
        row[f"solo_{model}_brier_3seed_mean_prediction"] = float(solo_brier)

    del official_stack, val_mean, oof_mean
    return row


def run_arm(S, train, tk_raw, features, out_path):
    arm_started = time.time()
    log(f"\n{'=' * 108}\n[arm S={S}] season < {S} -> season == {S}\n{'=' * 108}")
    context = prepare_inputs(S, train, tk_raw, features)
    X_tr = context["X_tr"]
    X_va = context["X_va"]
    X_tr_cb = context["X_tr_cb"]
    X_va_cb = context["X_va_cb"]
    y_tr = context["y_tr"]
    y_va = context["y_va"]
    feature_cols = context["features"]
    cat_idx = context["cat_idx"]

    val_by_seed = {seed: {} for seed in SEEDS}
    oof_by_seed = {seed: {} for seed in SEEDS}
    y_oof_by_seed = {}
    seed_diagnostics = {}

    for seed in SEEDS:
        seed_started = time.time()
        log(f"\n  [S={S}, seed={seed}] validation base models")
        val_lgb, best_lgb, lgb_score, _, lgb_sec = fit_lgb_validation(
            X_tr, X_va, y_tr, y_va, seed
        )
        log(f"    LGB  best_iter={best_lgb:4d} solo={lgb_score:9.3f} ({lgb_sec:.1f}s)")
        val_by_seed[seed]["lgb"] = val_lgb

        val_cb, best_cb, cb_score, _, cb_sec = fit_cb_validation(
            X_tr_cb, X_va_cb, y_tr, y_va, cat_idx, seed
        )
        log(f"    CB   best_iter={best_cb:4d} solo={cb_score:9.3f} ({cb_sec / 60:.1f}min)")
        val_by_seed[seed]["cb"] = val_cb

        val_xgb, best_xgb, xgb_score, _, xgb_sec = fit_xgb_validation(
            X_tr, X_va, y_tr, y_va, seed
        )
        log(f"    XGB  best_iter={best_xgb:4d} solo={xgb_score:9.3f} ({xgb_sec / 60:.1f}min)")
        val_by_seed[seed]["xgb"] = val_xgb

        val_nn, best_nn_epoch, nn_val_loss, nn_score, _, nn_sec = fit_nn_validation(
            X_tr, X_va, y_tr, y_va, feature_cols, seed
        )
        log(
            f"    NN   best_epoch={best_nn_epoch:2d}/{NN_MAX_EPOCHS} "
            f"val_logloss={nn_val_loss:.6f} solo={nn_score:9.3f} ({nn_sec / 60:.1f}min)"
        )
        val_by_seed[seed]["nn"] = val_nn

        log(f"  [S={S}, seed={seed}] 5-fold OOF LGB/CB 시작")
        lgb_oof, cb_oof, y_oof = seeded_base_oof(
            X_tr, X_tr_cb, y_tr, best_lgb, best_cb, cat_idx, seed
        )
        oof_by_seed[seed]["lgb"] = lgb_oof
        oof_by_seed[seed]["cb"] = cb_oof
        y_oof_by_seed[seed] = y_oof
        log(f"    LGB/CB OOF complete :: {len(y_oof):,} rows")

        log(f"  [S={S}, seed={seed}] 5-fold OOF XGB 시작 (best_iter={best_xgb})")
        xgb_oof_prediction, y_oof_xgb = xgb_oof(X_tr, y_tr, best_xgb, seed)
        if not np.array_equal(y_oof_xgb, y_oof):
            raise AssertionError("XGB OOF target 순서가 LGB/CB OOF와 다르다")
        oof_by_seed[seed]["xgb"] = xgb_oof_prediction

        log(f"  [S={S}, seed={seed}] 5-fold OOF NN 시작 (best_epoch={best_nn_epoch})")
        nn_oof_prediction, y_oof_nn = nn_oof(
            X_tr, y_tr, feature_cols, best_nn_epoch, seed
        )
        if not np.array_equal(y_oof_nn, y_oof):
            raise AssertionError("NN OOF target 순서가 LGB/CB OOF와 다르다")
        oof_by_seed[seed]["nn"] = nn_oof_prediction

        seed_diagnostics[seed] = {
            "best_lgb": best_lgb,
            "best_cb": best_cb,
            "best_xgb": best_xgb,
            "best_nn_epoch": best_nn_epoch,
            "nn_val_loss": nn_val_loss,
        }
        log(f"  [S={S}, seed={seed}] 완료 :: {(time.time() - seed_started) / 60:.1f}분")
        gc.collect()

    arm_rows = []
    for config in CONFIGS:
        row_started = time.time()
        row = _stack_row(
            config,
            S,
            y_va,
            val_by_seed,
            oof_by_seed,
            y_oof_by_seed,
            (time.time() - arm_started) / 60,
        )
        for seed, diagnostics in seed_diagnostics.items():
            for key, value in diagnostics.items():
                row[f"{key}_seed_{seed}"] = value
        arm_rows.append(row)
        log(
            f"  {config:<10} official={row['score_3seed_mean_prediction']:9.3f} "
            f"seed-mean={row['score_mean_of_seed_scores']:9.3f} "
            f"seed-SD={row['holdout_seed_sd']:7.3f} "
            f"OOF={row['oof_score_3seed_mean_prediction']:9.3f} "
            f"({(time.time() - row_started):.1f}s)"
        )

    # 중간 중단 시에도 완료된 arm의 결과를 남긴다. 최종 decision은 main에서 갱신한다.
    write_results(pd.DataFrame(arm_rows), out_path, final=False)
    log(f"[arm S={S}] 완료 :: {(time.time() - arm_started) / 60:.1f}분")

    del context, val_by_seed, oof_by_seed, y_oof_by_seed, seed_diagnostics
    gc.collect()
    return arm_rows


def write_results(df, out_path, final):
    result = df.copy()
    if "decision" not in result.columns:
        result["decision"] = "PENDING"
    if final:
        result.to_csv(out_path, index=False, float_format="%.10g")
    else:
        result.to_csv(out_path, index=False, float_format="%.10g")


def apply_decisions(df):
    df = df.copy()
    df["baseline_score_3seed_mean_prediction"] = np.nan
    df["diff_vs_baseline_3seed_mean_prediction"] = np.nan
    for S in HOLDOUT_SEASONS:
        mask = df["holdout_season"].eq(S)
        baseline_score = float(
            df.loc[mask & df["variant"].eq(BASELINE), "score_3seed_mean_prediction"].iloc[0]
        )
        df.loc[mask, "baseline_score_3seed_mean_prediction"] = baseline_score
        df.loc[mask, "diff_vs_baseline_3seed_mean_prediction"] = (
            df.loc[mask, "score_3seed_mean_prediction"] - baseline_score
        )

    baseline = df[df["variant"].eq(BASELINE)].set_index("holdout_season")
    decisions = {}
    for config in CONFIGS:
        if config == BASELINE:
            decisions[config] = "BASELINE"
            continue
        work = df[df["variant"].eq(config)].set_index("holdout_season")
        diffs = np.array([
            float(work.loc[S, "diff_vs_baseline_3seed_mean_prediction"])
            for S in HOLDOUT_SEASONS
        ])
        decisions[config] = (
            "CANDIDATE" if bool((diffs > 0).all() and diffs.mean() >= 1.0) else "REJECT"
        )
    df["decision"] = df["variant"].map(decisions)
    return df, decisions


def print_report(df, decisions):
    score = df.pivot(index="variant", columns="holdout_season", values="score_3seed_mean_prediction")
    diff = df.pivot(index="variant", columns="holdout_season", values="diff_vs_baseline_3seed_mean_prediction")
    seed_sd = df.pivot(index="variant", columns="holdout_season", values="holdout_seed_sd")
    oof = df.pivot(index="variant", columns="holdout_season", values="oof_score_3seed_mean_prediction")

    summary = pd.DataFrame(index=CONFIGS)
    for S in HOLDOUT_SEASONS:
        summary[f"score_{S}"] = score[S]
        summary[f"diff_{S}"] = diff[S]
        summary[f"seed_sd_{S}"] = seed_sd[S]
        summary[f"oof_{S}"] = oof[S]
    summary["diff_mean"] = summary[[f"diff_{S}" for S in HOLDOUT_SEASONS]].mean(axis=1)
    summary["decision"] = [decisions[config] for config in CONFIGS]

    log("\n" + "=" * 120)
    log("v29 diversity — official 3-seed mean-prediction score / baseline diff / seed SD")
    log("(공식 score는 seed별 base prediction을 평균한 뒤 fit한 stack을 평균 holdout에 적용)")
    log(summary.to_string(float_format=lambda value: f"{value:+10.3f}"))

    coefficient_cols = [
        "holdout_season",
        "variant",
        "meta_intercept",
        "meta_coef_lgb",
        "meta_coef_cb",
        "meta_coef_xgb",
        "meta_coef_nn",
        "score_3seed_mean_prediction",
        "holdout_seed_sd",
        "decision",
    ]
    log("\n메타러너 계수(공식 평균 OOF fit; 계수는 확률 혼합비가 아니라 LogisticRegression 계수)")
    log(df[coefficient_cols].sort_values(["holdout_season", "variant"]).to_string(
        index=False, float_format=lambda value: f"{value:+10.5f}"
    ))

    solo_cols = [
        "holdout_season",
        "variant",
        "solo_lgb_score_3seed_mean_prediction",
        "solo_cb_score_3seed_mean_prediction",
        "solo_xgb_score_3seed_mean_prediction",
        "solo_nn_score_3seed_mean_prediction",
    ]
    log("\n단독 모델 score(3시드 평균 prediction; config 간 동일 arm에서 재사용된 모델)")
    log(df[solo_cols].drop_duplicates().sort_values(["holdout_season", "variant"]).to_string(
        index=False, float_format=lambda value: f"{value:+10.3f}"
    ))

    log("\n판정: " + ", ".join(f"{config}={decisions[config]}" for config in CONFIGS))
    log("주의: OOF는 n_splits=5이며 v21의 10-fold 기준선 875.71과 직접 비교하지 않는다.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", default="2022,2024")
    parser.add_argument("--n-splits", type=int, default=N_SPLITS)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--nn-epochs", type=int, default=NN_MAX_EPOCHS)
    parser.add_argument("--torch-threads", type=int, default=0)
    parser.add_argument("--out", default="docs/diversity_results.csv")
    args = parser.parse_args()

    seasons = tuple(int(value) for value in args.seasons.split(","))
    seeds = tuple(int(value) for value in args.seeds.split(","))
    if seasons != HOLDOUT_SEASONS:
        raise ValueError(f"이 진단은 holdout={HOLDOUT_SEASONS}만 허용한다: {seasons}")
    if args.n_splits != N_SPLITS:
        raise ValueError(f"이 진단은 n_splits={N_SPLITS} 고정이다")
    if seeds != SEEDS:
        raise ValueError(f"이 진단은 seed={SEEDS} 고정이다: {seeds}")
    if args.nn_epochs != NN_MAX_EPOCHS:
        raise ValueError(f"사전 등록 NN max epoch={NN_MAX_EPOCHS} 고정이다")

    n_threads = configure_torch(args.torch_threads or None)
    started = time.time()
    log("=" * 120)
    log("v29 — 모델 계열 다양성: XGBoost / NN stack input")
    log(f"holdout={HOLDOUT_SEASONS} | seeds={SEEDS} | n_splits={N_SPLITS} | OOF split random_state={OOF_RANDOM_STATE}")
    log(f"configs={CONFIGS} | NN MLP=[256,128], batch={NN_BATCH_SIZE}, max_epoch={NN_MAX_EPOCHS}, patience={NN_PATIENCE}")
    log(f"torch CPU threads={n_threads} | XGB params fixed={XGB_BASE_PARAMS}")
    log("모든 config는 독립 판정하며 평균 최고 config를 argmax로 선택하지 않는다.")
    log("baseline과 모든 variant의 LGB/CB는 v21 그대로이고, 추가 모델은 stack input으로만 들어간다.")
    log("=" * 120)

    test_cols = pd.read_csv(
        os.path.join(DATA_DIR, "test.csv"),
        encoding="utf-8-sig",
        nrows=0,
    ).columns
    features = [column for column in test_cols if column != ID_COL]
    train = pd.read_csv(
        os.path.join(DATA_DIR, "train.csv"),
        encoding="utf-8-sig",
        usecols=features + [TARGET],
    )
    tk_raw = pd.read_csv(
        os.path.join(DATA_DIR, "trackman_history.csv"),
        encoding="utf-8-sig",
        usecols=TK_USECOLS,
    )
    if int(tk_raw["season"].max()) > 2024:
        raise AssertionError("2025 이상 Trackman 행이 입력되었다")
    log(f"train={train.shape} | trackman={tk_raw.shape} | features from test header={len(features)}")

    all_rows = []
    for S in HOLDOUT_SEASONS:
        all_rows.extend(run_arm(S, train, tk_raw, features, args.out))
        # partial output is intentionally overwritten by the next completed arm;
        # this keeps a long run diagnostically useful if externally interrupted.
        pd.DataFrame(all_rows).to_csv(args.out, index=False, float_format="%.10g")
        log(f"progress saved: {args.out} ({len(all_rows)} config-arm rows)")

    result_df, decisions = apply_decisions(pd.DataFrame(all_rows))
    write_results(result_df, args.out, final=True)
    print_report(result_df, decisions)
    log(f"결과 저장: {args.out}")
    log(f"총 소요: {(time.time() - started) / 60:.1f}분")
    log("=" * 120)


if __name__ == "__main__":
    main()
