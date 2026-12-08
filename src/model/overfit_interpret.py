"""
4단계: 과적합 · 임계값 · 해석

실행 (프로젝트 루트에서):
    python -m src.model.overfit_interpret

1. Random Forest 의 min_samples_leaf 를 바꿔 Train / Valid / CV F1 그래프 → 값은 CV 로 고른다
2. 고른 모델의 임계값을 옮겨 정밀도 · 재현율 · F1 확인 → 임계값은 Train 교차검증 예측(OOF)으로 고른다
3. SHAP 으로 모델이 어떤 열을 보고 판단했는지 확인 (Valid 기준)
4. 최종 모델을 models/final_model.joblib 로 저장

Test 는 여기서도 읽지 않는다.
"""
import json

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from src.config import FIGURE_DIR, PROCESSED_DIR, RANDOM_STATE, ROOT
from src.model.compare import prepare
from src.preprocess.make_dataset import fit_state

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams['font.family'] = 'AppleGothic'
plt.rcParams['axes.unicode_minus'] = False

LEAF_VALUES = [1, 2, 3, 5, 8, 12, 20, 30, 50]
THRESHOLDS = np.round(np.arange(0.20, 0.81, 0.05), 2)
MODEL_DIR = ROOT / 'models'
EXP_DIR = ROOT / 'experiments'


def make_rf(min_samples_leaf):
    # 3단계와 같은 설정에서 min_samples_leaf 하나만 바꾼다
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=min_samples_leaf,
                                  class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1)


def cv_folds(train):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    return cv.split(train, train['label'], train['base'])


def oof_proba(model, train):
    """교차검증으로 Train 의 모든 행에 '자기를 안 본 모델' 의 확률을 붙인다 (폴드마다 전처리 다시 계산)"""
    proba = np.zeros(len(train))
    for tr_idx, va_idx in cv_folds(train):
        a, b = train.iloc[tr_idx], train.iloc[va_idx]
        X_a, X_b = prepare(a, b)
        proba[va_idx] = clone(model).fit(X_a, a['label']).predict_proba(X_b)[:, 1]
    return proba


def cv_f1(model, train):
    f1s = []
    for tr_idx, va_idx in cv_folds(train):
        a, b = train.iloc[tr_idx], train.iloc[va_idx]
        X_a, X_b = prepare(a, b)
        f1s.append(f1_score(b['label'], clone(model).fit(X_a, a['label']).predict(X_b)))
    return float(np.mean(f1s)), float(np.std(f1s))


# ============================================================ 1. 과적합 곡선
def overfit_curve(train, valid, X_train, X_valid):
    rows = []
    for leaf in LEAF_VALUES:
        m = make_rf(leaf).fit(X_train, train['label'])
        mean, std = cv_f1(make_rf(leaf), train)
        rows.append({'min_samples_leaf': leaf,
                     'train_F1': f1_score(train['label'], m.predict(X_train)),
                     'valid_F1': f1_score(valid['label'], m.predict(X_valid)),
                     'cv_F1_평균': mean, 'cv_F1_표준편차': std})
    curve = pd.DataFrame(rows)
    best = int(curve.loc[curve['cv_F1_평균'].idxmax(), 'min_samples_leaf'])   # Valid 가 아니라 CV 로 고름

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(curve))                        # 값 간격이 고르지 않아 순서대로 놓음
    ax.plot(x, curve['train_F1'], 'o-', color='#9ca3af', label='Train F1')
    ax.plot(x, curve['valid_F1'], 's-', color='#3b82f6', label='Valid F1')
    ax.plot(x, curve['cv_F1_평균'], 'd-', color='#ef4444', label='CV F1 (평균)')
    ax.fill_between(x, curve['cv_F1_평균'] - curve['cv_F1_표준편차'],
                    curve['cv_F1_평균'] + curve['cv_F1_표준편차'], color='#ef4444', alpha=0.12,
                    label='CV F1 ± 표준편차')
    bi = LEAF_VALUES.index(best)
    ax.axvline(bi, color='black', ls='--', lw=1)
    ax.annotate(f'선택: {best} (CV 최고)', (bi, 0.42), xytext=(-6, 0), textcoords='offset points', ha='right')
    ax.text(0.2, 0.43, '← 과적합\n(Train만 높음)', color='#6b7280')
    ax.text(len(x) - 1.3, 0.43, '과소적합 →\n(모두 낮음)', color='#6b7280', ha='right')
    ax.set_xticks(x, LEAF_VALUES)
    ax.set_xlabel('min_samples_leaf (잎 하나의 최소 행 수, 클수록 단순한 모델)')
    ax.set_ylabel('F1')
    ax.set_ylim(0.4, 1.0)
    ax.set_title('Random Forest: 잎 크기에 따른 Train · Valid · CV F1')
    ax.legend(loc='upper right')
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / 'overfit_min_samples_leaf.png', dpi=150)
    plt.close(fig)
    return curve, best


# ============================================================ 2. 임계값
def threshold_table(y, proba):
    rows = []
    for t in THRESHOLDS:
        p = (proba >= t).astype(int)
        rows.append({'임계값': t, '정밀도': precision_score(y, p, zero_division=0),
                     '재현율': recall_score(y, p), 'F1': f1_score(y, p)})
    return pd.DataFrame(rows)


def threshold_study(train, valid, model, X_valid):
    oof = threshold_table(train['label'], oof_proba(model, train))
    val = threshold_table(valid['label'], model.predict_proba(X_valid)[:, 1])
    best_t = float(oof.loc[oof['F1'].idxmax(), '임계값'])      # OOF 에서 F1 최대 → Valid 는 확인만

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, (name, t) in zip(axes, [('Train 교차검증 예측 (임계값 고르는 곳)', oof),
                                    ('Valid (확인만)', val)]):
        ax.plot(t['임계값'], t['정밀도'], 'o-', color='#3b82f6', label='정밀도')
        ax.plot(t['임계값'], t['재현율'], 's-', color='#ef4444', label='재현율')
        ax.plot(t['임계값'], t['F1'], 'd-', color='black', label='F1')
        ax.axvline(0.5, color='#9ca3af', ls=':', lw=1)
        ax.axvline(best_t, color='black', ls='--', lw=1)
        ax.set_title(name)
        ax.set_xlabel('임계값 (확률이 이 값 이상이면 착시로 판정)')
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel('점수')
    axes[0].legend(loc='lower left')
    fig.suptitle(f'임계값을 옮기면: 낮출수록 재현율↑ 정밀도↓   (점선 = 기본 0.5, 파선 = 선택 {best_t})')
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / 'threshold_precision_recall.png', dpi=150)
    plt.close(fig)
    return oof, val, best_t


# ============================================================ 3. SHAP
GROUPS = ['chain', 'unit_type', 'maker', 'survey_round']


def to_group(col):
    """더미 열을 원래 열 이름으로 묶기: chain_롯데슈퍼 → chain"""
    for g in GROUPS:
        if col.startswith(g + '_'):
            return g
    return col


def shap_study(model, X_valid):
    values = shap.TreeExplainer(model).shap_values(X_valid)
    if isinstance(values, list):                     # shap 버전에 따라 모양이 다름
        values = values[1]
    elif values.ndim == 3:
        values = values[:, :, 1]                     # 착시(1) 쪽 기여
    sv = pd.DataFrame(values, columns=X_valid.columns)

    by_group = sv.T.groupby(to_group).sum().T.abs().mean().sort_values()     # 원래 열 단위 중요도
    # 방향: 그 열이 1(해당)일 때 평균 SHAP — 양수면 착시 쪽으로 민다
    direction = {c: float(sv.loc[X_valid[c] == 1, c].mean())
                 for c in X_valid.columns if to_group(c) != c and (X_valid[c] == 1).sum() >= 3}
    top_cols = sv.abs().mean().sort_values(ascending=False).head(10)

    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8))
    a.barh(by_group.index, by_group.values, color='#6b7280')
    a.set_title('원래 열 단위 중요도 (평균 |SHAP|, Valid)')
    a.set_xlabel('착시 확률을 평균 얼마나 움직였나')
    t = top_cols[::-1]
    colors = ['#ef4444' if direction.get(c, sv[c].corr(X_valid[c])) > 0 else '#3b82f6' for c in t.index]
    b.barh(t.index, t.values, color=colors)
    b.set_title('세부 열 상위 10개  (빨강 = 착시 쪽으로, 파랑 = 아닌 쪽으로)')
    b.set_xlabel('평균 |SHAP|   (숫자 열은 값이 클수록 어느 쪽으로 미는지)')
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / 'shap_importance.png', dpi=150)
    plt.close(fig)
    return by_group[::-1], top_cols, direction, sv, X_valid


# ============================================================ 실행
def main():
    train = pd.read_csv(PROCESSED_DIR / 'train.csv')
    valid = pd.read_csv(PROCESSED_DIR / 'valid.csv')
    X_train, X_valid = prepare(train, valid)

    curve, best_leaf = overfit_curve(train, valid, X_train, X_valid)
    EXP_DIR.mkdir(exist_ok=True)
    curve.round(4).to_csv(EXP_DIR / 'overfit_curve.csv', index=False, encoding='utf-8-sig')
    print('[1. 과적합 곡선]')
    print(curve.round(3).to_string(index=False))
    print(f'  → CV F1 최대: min_samples_leaf = {best_leaf}')

    model = make_rf(best_leaf).fit(X_train, train['label'])
    oof, val, best_t = threshold_study(train, valid, model, X_valid)
    print('\n[2. 임계값]  (왼쪽 = Train 교차검증 예측, 오른쪽 = Valid)')
    print(oof.merge(val, on='임계값', suffixes=('_cv', '_valid')).round(3).to_string(index=False))
    print(f'  → CV F1 최대 임계값: {best_t}')

    by_group, top_cols, direction, _, _ = shap_study(model, X_valid)
    print('\n[3. SHAP 원래 열 단위 중요도]')
    print(by_group.round(4).to_string())
    print('  방향 (해당될 때 평균 SHAP, + 면 착시 쪽):')
    for c, v in sorted(direction.items(), key=lambda kv: -abs(kv[1]))[:8]:
        print(f'    {c:24s} {v:+.3f}')

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({'model': model, 'state': fit_state(train), 'columns': list(X_train.columns),
                 'threshold': best_t}, MODEL_DIR / 'final_model.joblib')
    with open(MODEL_DIR / 'final_model.json', 'w', encoding='utf-8') as f:
        json.dump({'model': 'RandomForestClassifier', 'n_estimators': 300,
                   'min_samples_leaf': best_leaf, 'class_weight': 'balanced',
                   'random_state': RANDOM_STATE, 'threshold': best_t,
                   'trained_on': 'data/processed/train.csv'}, f, ensure_ascii=False, indent=2)
    print(f'\n[저장] figures/overfit_min_samples_leaf.png, threshold_precision_recall.png, shap_importance.png')
    print(f'       experiments/overfit_curve.csv, models/final_model.joblib (+ .json)')


if __name__ == '__main__':
    main()
