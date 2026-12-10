"""
5단계: 최종 판정 — Test 를 '한 번만' 평가한다.

실행 (프로젝트 루트에서):
    python -m src.model.final_test

- 평가 모델: models/final_model.joblib 그대로 (Train 으로만 학습, 임계값 0.45). 다시 학습하지 않는다.
- 비교용으로 함께 기록: 기준선 2개, 같은 모델의 임계값 0.5 결과. 이 결과로 모델을 바꾸지 않는다.
- 결과: experiments/test_result.json, experiments/test_predictions.csv, figures/test_confusion_matrix.png
- 안전장치: test_result.json 이 이미 있으면 다시 실행하지 않는다 (Test 를 여러 번 보면 Test 에 맞추게 된다).
"""
import json
import sys

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.config import FIGURE_DIR, PROCESSED_DIR, RANDOM_STATE, ROOT
from src.model.compare import HumanRule
from src.preprocess.make_dataset import transform

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

EXP_DIR = ROOT / 'experiments'
RESULT_FILE = EXP_DIR / 'test_result.json'
N_BOOT = 1000


def scores(y, pred, proba=None):
    """착시(1)를 양성으로 둔 지표 + 클래스별 재현율·F1"""
    return {
        'F1': f1_score(y, pred, zero_division=0),
        '재현율': recall_score(y, pred, zero_division=0),
        '정밀도': precision_score(y, pred, zero_division=0),
        '정확도': accuracy_score(y, pred),
        'AUC': None if proba is None else roc_auc_score(y, proba),
        '착시아님_재현율': recall_score(y, pred, pos_label=0, zero_division=0),
        '착시아님_F1': f1_score(y, pred, pos_label=0, zero_division=0),
        '혼동행렬[[TN,FP],[FN,TP]]': confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def bootstrap_f1(test, pred):
    """상품(base) 단위로 다시 뽑아 F1 의 95% 구간을 구한다. 같은 상품의 행은 함께 뽑힌다."""
    rng = np.random.default_rng(RANDOM_STATE)
    products = test['base'].unique()
    rows_of = {p: np.flatnonzero(test['base'].to_numpy() == p) for p in products}
    y = test['label'].to_numpy()
    f1s = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rows_of[p] for p in rng.choice(products, len(products), replace=True)])
        f1s.append(f1_score(y[idx], pred[idx], zero_division=0))
    return [float(np.percentile(f1s, 2.5)), float(np.percentile(f1s, 97.5))]


def plot_confusion(cm):
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap='Blues')
    names = ['실제 할인 (0)', '할인 착시 (1)']
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha='center', va='center', fontsize=16,
                    color='white' if cm[i][j] > max(map(max, cm)) / 2 else 'black')
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel('모델 예측')
    ax.set_ylabel('실제 라벨')
    ax.set_title('Test 혼동행렬 (RF, 임계값 0.45)')
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / 'test_confusion_matrix.png', dpi=150)
    plt.close(fig)


def main():
    if RESULT_FILE.exists():
        sys.exit(f'{RESULT_FILE} 가 이미 있다. Test 는 한 번만 평가한다. 결과는 그 파일을 읽을 것.')

    bundle = joblib.load(ROOT / 'models' / 'final_model.joblib')
    model, state, cols, threshold = bundle['model'], bundle['state'], bundle['columns'], bundle['threshold']
    train = pd.read_csv(PROCESSED_DIR / 'train.csv')
    test = pd.read_csv(PROCESSED_DIR / 'test.csv')
    X_train = transform(train, state, cols)
    X_test = transform(test, state, cols)
    y = test['label']

    # 최종 모델
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    final = scores(y, pred, proba)
    final['F1_95%구간(상품 부트스트랩)'] = bootstrap_f1(test, pred)

    # 비교용 (모델 선택에 쓰지 않음)
    pred_05 = (proba >= 0.5).astype(int)
    majority = DummyClassifier(strategy='most_frequent').fit(X_train, train['label']).predict(X_test)
    rule = HumanRule().fit(X_train, train['label']).predict(X_test)

    result = {
        '평가일': '2026-12-10',
        'test_행수': int(len(test)), 'test_상품수': int(test['base'].nunique()),
        'test_착시비율': float(y.mean()),
        '최종모델(RF leaf20, 임계값 0.45)': final,
        '비교: 같은 모델 임계값 0.5': scores(y, pred_05, proba),
        '비교: 기준선1 다수 클래스': scores(y, majority),
        '비교: 기준선2 사람 규칙': scores(y, rule),
    }
    EXP_DIR.mkdir(exist_ok=True)
    with open(RESULT_FILE, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # 오류 분석과 재확인에 쓰도록 행별 예측을 저장
    out = test[['상품명', '조사일', 'chain', 'unit_type', '판매가격', 'ref_price', 'price_ratio', 'label']].copy()
    out['proba'] = proba.round(4)
    out['pred'] = pred
    out.to_csv(EXP_DIR / 'test_predictions.csv', index=False, encoding='utf-8-sig')

    plot_confusion(final['혼동행렬[[TN,FP],[FN,TP]]'])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
