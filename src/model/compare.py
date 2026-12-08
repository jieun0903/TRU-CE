"""
기준선 2개 + 모델 4개를 같은 데이터·같은 지표로 비교해 순위표(experiments/scoreboard.csv)를 만든다.

실행 (프로젝트 루트에서):
    python -m src.model.compare

- 순위 기준: Valid F1 (양성 = 할인 착시)
- 보조 지표: Train 안에서 상품 단위 5겹 교차검증 F1 (Valid 가 작아 점수가 흔들리므로)
- Test 는 읽지 않는다. 마지막 평가에만 쓴다.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import PROCESSED_DIR, RANDOM_STATE, ROOT
from src.preprocess.make_dataset import fit_state, transform

BOARD = ROOT / 'experiments' / 'scoreboard.csv'


class HumanRule(BaseEstimator, ClassifierMixin):
    """사람 규칙: 롯데슈퍼의 세일이거나 액체(ml) 상품이면 착시(1). 학습하지 않는다."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        lotte = X.get('chain_롯데슈퍼', 0)
        liquid = X.get('unit_type_ml', 0)
        return ((lotte == 1) | (liquid == 1)).astype(int).to_numpy()


def make_models(y_train):
    neg_pos = float((y_train == 0).sum() / (y_train == 1).sum())   # XGBoost 용 양성 가중치
    return {
        '기준선1 다수 클래스': ('기준선', DummyClassifier(strategy='most_frequent')),
        '기준선2 사람 규칙': ('기준선', HumanRule()),
        'Logistic Regression': ('모델', make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced'))),
        'Decision Tree': ('모델', DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=5, class_weight='balanced', random_state=RANDOM_STATE)),
        'Random Forest': ('모델', RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, class_weight='balanced',
            random_state=RANDOM_STATE, n_jobs=-1)),
        'XGBoost': ('모델', XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=neg_pos, eval_metric='logloss',
            random_state=RANDOM_STATE)),
    }


def prepare(train_rows, other_rows):
    """기준값은 train_rows 에서만 계산해 두 데이터에 똑같이 적용"""
    state = fit_state(train_rows)
    X_a = transform(train_rows, state)
    X_b = transform(other_rows, state, list(X_a.columns))
    return X_a, X_b


def scores(y, pred, proba=None):
    return {
        'F1': f1_score(y, pred, zero_division=0),
        '재현율': recall_score(y, pred, zero_division=0),
        '정밀도': precision_score(y, pred, zero_division=0),
        '정확도': accuracy_score(y, pred),
        'AUC': np.nan if proba is None else roc_auc_score(y, proba),
    }


def predict_proba_or_none(model, X):
    """확률을 내는 모델만 AUC 를 계산 (사람 규칙·다수 클래스는 확률이 없음)"""
    if isinstance(model, (HumanRule, DummyClassifier)):
        return None
    return model.predict_proba(X)[:, 1]


def cross_val_f1(model, train, n_splits=5):
    """Train 안에서 상품 단위 5겹 교차검증. 폴드마다 전처리 기준값을 다시 계산한다."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    f1s = []
    for tr_idx, va_idx in cv.split(train, train['label'], train['base']):
        a, b = train.iloc[tr_idx], train.iloc[va_idx]
        X_a, X_b = prepare(a, b)
        m = clone(model).fit(X_a, a['label'])
        f1s.append(f1_score(b['label'], m.predict(X_b), zero_division=0))
    return float(np.mean(f1s)), float(np.std(f1s))


def main():
    train = pd.read_csv(PROCESSED_DIR / 'train.csv')
    valid = pd.read_csv(PROCESSED_DIR / 'valid.csv')
    X_train, X_valid = prepare(train, valid)
    y_train, y_valid = train['label'], valid['label']

    rows = []
    for name, (kind, model) in make_models(y_train).items():
        model.fit(X_train, y_train)
        pred = model.predict(X_valid)
        row = {'모델': name, '종류': kind,
               **{f'valid_{k}': v for k, v in scores(y_valid, pred, predict_proba_or_none(model, X_valid)).items()}}
        row['train_F1'] = f1_score(y_train, model.predict(X_train), zero_division=0)   # 과적합 확인용
        row['cv_F1_평균'], row['cv_F1_표준편차'] = cross_val_f1(model, train)
        rows.append(row)
        print(f'{name:22s} valid F1 {row["valid_F1"]:.3f}  재현율 {row["valid_재현율"]:.3f}  '
              f'cv F1 {row["cv_F1_평균"]:.3f} ± {row["cv_F1_표준편차"]:.3f}  train F1 {row["train_F1"]:.3f}')

    board = (pd.DataFrame(rows)
             .sort_values(['valid_F1', 'cv_F1_평균'], ascending=False)
             .reset_index(drop=True))
    board.insert(0, '순위', board.index + 1)
    BOARD.parent.mkdir(exist_ok=True)
    board.round(4).to_csv(BOARD, index=False, encoding='utf-8-sig')   # 엑셀에서 한글이 깨지지 않게
    print(f'\n[순위표] {BOARD}')
    print(board.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
