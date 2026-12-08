"""
할인 착시 데이터셋 만들기: 정제 → 라벨 → Train/Valid/Test 분할 → 전처리 → 누수 검사 → 탐색 그래프

실행 (프로젝트 루트에서):
    python -m src.preprocess.make_dataset

라벨 정의 (docs/data_card.md 참고)
    세일여부 = Y 인 행에 대해
    기준가 = 같은 날, 같은 상품의 '세일 아닌' 판매가격 중앙값 (다른 매장들)
    판매가격 >= 기준가  →  1 (할인 착시: 세일 표시가 있지만 평소 시장 가격보다 싸지 않음)
    판매가격 <  기준가  →  0 (실제로 싼 세일)
    한 행 = (상품, 조사일, 체인, 판매가격). 같은 값이 여러 매장에 반복되면 한 행으로 합친다.

다른 파일(모델 학습)에서는 load_xy() 만 불러 쓰면 된다.
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import (FIGURE_DIR, PROCESSED_DIR, RANDOM_STATE,
                        RAW_ENCODING, RAW_PRICE_FILE)

MIN_REF_COUNT = 3        # 기준가를 만들 비세일 가격이 3개 미만이면 기준가를 믿기 어려워 제외
TOP_MAKERS = 15          # 제조사는 Train 에서 상품 수가 많은 15곳만 남기고 나머지는 '기타'

# 정답을 계산하는 데 쓴 열 → 피처에 들어가면 정답을 미리 알려 주는 셈
LEAK_COLUMNS = ['ref_price', 'ref_count', 'price_ratio', '세일여부', '원플러스원', 'label']

NUM = ['log_price', 'log_qty', 'log_unit_price', 'qty_missing']
CAT = ['chain', 'unit_type', 'maker', 'survey_round']


# ============================================================ 1. 정제
CHAINS = ['GS더프레시', 'GS25', '롯데슈퍼', '이마트24', '이마트', '현대백화점',
          '신세계백화점', '농협', '세븐일레븐', 'CU']   # '이마트24'를 '이마트'보다 먼저 확인


def to_chain(store):
    """매장 이름 → 체인 이름 (예: '롯데슈퍼일산점' → '롯데슈퍼')"""
    for c in CHAINS:
        if c in store:
            return c
    return '기타'


# 숫자(범위 가능) + 단위.  예: 300g, 1.5kg, 300~500g, 270매, 6입
SIZE_TOKEN = re.compile(r'([\d.]+)(?:~([\d.]+))?\s*(kg|ml|g|L|개입|개|캔|팩|봉|입|번들|세트|인|매|롤)')
TO_BASE = {'kg': ('g', 1000), 'g': ('g', 1), 'L': ('ml', 1000), 'ml': ('ml', 1),
           '매': ('매', 1), '롤': ('롤', 1)}
COUNT_UNITS = {'개입', '개', '캔', '팩', '봉', '입', '번들', '세트', '인'}


def parse_size(size):
    """
    괄호 안 용량 글자 → (총 용량, 기준 단위)
      '1.5kg'        → (1500, 'g')
      '2L*6개'       → (12000, 'ml')   첫 값에 뒤의 개수를 곱함
      '270매*6입'    → (1620, '매')
      '300~500g'     → (400, 'g')      범위는 가운데 값
      '22cm x 50m'   → (NaN, '기타')   길이·면적은 이번 분석에서 제외
    """
    if not isinstance(size, str):
        return np.nan, '기타'
    tokens = SIZE_TOKEN.findall(size)
    if not tokens:
        return np.nan, '기타'
    qty, unit_type = None, None
    for lo, hi, unit in tokens:
        value = (float(lo) + float(hi)) / 2 if hi else float(lo)
        if qty is None:                                    # 첫 토큰이 기본 용량
            if unit in COUNT_UNITS:
                qty, unit_type = value, '개'
            else:
                unit_type, factor = TO_BASE[unit]
                qty = value * factor
        elif unit in COUNT_UNITS:                          # 뒤에 오는 개수는 곱하기
            qty *= value
    return qty, unit_type


def load_clean():
    df = pd.read_csv(RAW_PRICE_FILE, encoding=RAW_ENCODING)
    df = df.drop_duplicates()

    # 상품명 끝 괄호를 용량으로 분리: '햇반(210g)' → base '햇반', size '210g'
    parts = df['상품명'].str.extract(r'^(.*?)\s*\(([^()]*)\)\s*$')
    df['base'] = parts[0].fillna(df['상품명']).str.strip()   # 괄호 없는 이름(양배추 등)은 그대로
    df['size'] = parts[1]
    parsed = df['size'].map(parse_size)
    df['qty'] = parsed.str[0]
    df['unit_type'] = parsed.str[1]

    df['chain'] = df['판매업소'].map(to_chain)
    df['survey_round'] = df['조사일']
    return df


# ============================================================ 2. 라벨
def build_label(df):
    """세일 행에 '할인 착시' 라벨을 붙인다. 기준가는 같은 날 같은 상품의 비세일 가격 중앙값."""
    df = df[df['원플러스원'].ne('Y')]            # 1+1 은 가격 의미가 달라(2개 가격) 이번 분석에서 제외
    is_sale = df['세일여부'].eq('Y')                 # N 과 빈칸(미기재)은 '세일 아님'으로 본다

    ref = (df[~is_sale].groupby(['상품명', '조사일'])['판매가격']
           .agg(ref_price='median', ref_count='count'))
    sale = df[is_sale].join(ref, on=['상품명', '조사일'])

    n_before = len(sale)
    sale = sale[sale['ref_count'] >= MIN_REF_COUNT].copy()
    sale['price_ratio'] = sale['판매가격'] / sale['ref_price']
    sale['label'] = (sale['price_ratio'] >= 1.0).astype(int)
    print(f'[라벨] 세일 행 {n_before}개 중 기준가 부족으로 {n_before - len(sale)}개 제외 → {len(sale)}개')

    # 같은 체인은 전 매장이 같은 세일가를 쓰는 경우가 많아, 똑같은 행이 매장 수만큼 반복된다.
    # 그대로 두면 데이터가 많아 보이고 매장이 많은 상품의 비중만 커지므로
    # (상품, 날짜, 체인, 판매가격) 하나를 한 행으로 합치고 매장 수는 n_stores 로 남긴다.
    key = ['상품명', '조사일', 'chain', '판매가격']
    sale['n_stores'] = sale.groupby(key)['판매업소'].transform('nunique')
    sale = sale.drop_duplicates(key).drop(columns=['판매업소'])
    print(f'[중복 합치기] 같은 (상품, 날짜, 체인, 가격) 을 합쳐 → {len(sale)}행')
    return sale.reset_index(drop=True)


# ============================================================ 3. 분할
def split(sale):
    """
    상품(base) 단위로 60 / 20 / 20 분할.
    같은 상품의 다른 날짜·다른 용량 행이 Train 과 Test 에 나뉘어 들어가면
    모델이 '이 상품은 착시' 를 외워 점수가 부풀려지므로 상품 목록을 먼저 나눈다.
    상품마다 '착시가 절반 이상인가' 로 층화해 세 분할의 착시 비율을 비슷하게 맞춘다.
    """
    product_rate = sale.groupby('base')['label'].mean()
    strata = (product_rate >= 0.5).astype(int)

    train_p, temp_p = train_test_split(product_rate.index, test_size=0.4,
                                       stratify=strata, random_state=RANDOM_STATE)
    valid_p, test_p = train_test_split(temp_p, test_size=0.5,
                                       stratify=strata[temp_p], random_state=RANDOM_STATE)
    pick = lambda products: sale[sale['base'].isin(products)].copy()
    return pick(train_p), pick(valid_p), pick(test_p)


# ============================================================ 4. 전처리 (기준값은 Train 에서만)
def add_raw_features(d):
    x = d.copy()
    x['log_price'] = np.log(x['판매가격'])
    x['log_qty'] = np.log(x['qty'])
    # 단위당 가격: g·ml 은 100 단위당, 개·매·롤은 1 단위당
    per = np.where(x['unit_type'].isin(['g', 'ml']), x['qty'] / 100, x['qty'])
    x['log_unit_price'] = np.log(x['판매가격'] / per)
    x['qty_missing'] = x['qty'].isna().astype(int)
    return x


def fit_state(train):
    """결측 대체값, 이상치 자르기 기준, 제조사 목록 → 전부 Train 으로만 계산"""
    x = add_raw_features(train)
    state = {
        'median': {c: float(x[c].median()) for c in ['log_qty', 'log_unit_price']},
        'clip': {c: [float(x[c].quantile(0.01)), float(x[c].quantile(0.99))]
                 for c in ['log_price', 'log_qty', 'log_unit_price']},
        'makers': (train.drop_duplicates('base')['제조사']      # 행 수가 아니라 상품 수 기준
                   .value_counts().head(TOP_MAKERS).index.tolist()),
    }
    return state


def transform(d, state, columns=None):
    x = add_raw_features(d)
    for c, m in state['median'].items():
        x[c] = x[c].fillna(m)                                # 결측 → Train 중앙값 (qty_missing 으로 표시는 남김)
    for c, (lo, hi) in state['clip'].items():
        x[c] = x[c].clip(lo, hi)                             # 이상치 → Train 1%·99% 로 자르기
    x['maker'] = x['제조사'].where(x['제조사'].isin(state['makers']), '기타')
    X = pd.get_dummies(x[NUM + CAT], columns=CAT).astype(float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)       # Train 에 없던 범주는 0
    return X


def load_xy():
    """모델 학습 파일에서 쓰는 함수: 저장된 분할을 읽고 Train 기준으로 전처리"""
    tr, va, te = [pd.read_csv(PROCESSED_DIR / f'{n}.csv') for n in ['train', 'valid', 'test']]
    state = fit_state(tr)
    Xtr = transform(tr, state)
    cols = list(Xtr.columns)
    return (Xtr, tr['label'], transform(va, state, cols), va['label'],
            transform(te, state, cols), te['label'])


# ============================================================ 5. 누수 검사
def check_leakage(train, valid, test, state):
    print('\n[누수 검사]')
    ok = True

    # (1) 정답을 계산한 열이 피처에 없는가
    X = transform(train, state)
    bad = [c for c in X.columns if any(c.startswith(k) for k in LEAK_COLUMNS)]
    print(f'  1. 정답 계산에 쓴 열이 피처에 있는가 → {bad if bad else "없음"}')
    ok &= not bad

    # (2) 하나의 열만으로 정답이 거의 맞혀지는가 (AUC 0.9 이상이면 의심)
    y = train['label']
    aucs = {c: roc_auc_score(y, X[c]) for c in X.columns if X[c].nunique() > 1}
    strong = {c: round(a, 3) for c, a in aucs.items() if max(a, 1 - a) >= 0.9}
    top = sorted(aucs.items(), key=lambda kv: -max(kv[1], 1 - kv[1]))[:5]
    print('  2. 열 하나의 AUC 상위 5개 →', ', '.join(f'{c} {max(a, 1 - a):.3f}' for c, a in top))
    print(f'     0.9 이상 →  {strong if strong else "없음"}')
    ok &= not strong

    # (3) 같은 상품이 두 분할에 동시에 들어갔는가
    g = [set(d['base']) for d in (train, valid, test)]
    overlap = len(g[0] & g[1]) + len(g[0] & g[2]) + len(g[1] & g[2])
    print(f'  3. 분할 사이 겹치는 상품 수 → {overlap}')
    ok &= overlap == 0

    # (4) 전처리 기준값이 Train 에서만 나왔는가: Train 으로 다시 계산한 값과 같아야 함
    same = fit_state(train) == state
    every = fit_state(pd.concat([train, valid, test]))
    print(f'  4. 기준값 = Train 으로 다시 계산한 값 → {same}')
    print(f'     (참고) log_unit_price 중앙값  Train {state["median"]["log_unit_price"]:.4f}'
          f'  vs  전체 {every["median"]["log_unit_price"]:.4f}  ← 전체로 계산했다면 달라졌을 값')
    ok &= same

    print('  → 통과' if ok else '  → 확인 필요')
    return ok


# ============================================================ 6. 탐색 그래프 (Train 만 사용)
def draw_figures(train):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'AppleGothic'
    plt.rcParams['axes.unicode_minus'] = False
    FIGURE_DIR.mkdir(exist_ok=True)

    # 그림 1: 세일가 / 기준가 비율 분포 → 라벨이 어떻게 갈리는지
    fig, ax = plt.subplots(figsize=(8, 4.5))
    r = train['price_ratio'].clip(upper=1.6)
    # 막대 경계를 1.0 에 맞춰야 '정확히 1.0' 인 행이 왼쪽 막대에 섞여 보이지 않는다
    ax.hist(r[r < 1], bins=np.linspace(0.2, 1.0, 17), color='#3b82f6', label='실제로 싼 세일 (0)')
    ax.hist(r[r >= 1], bins=np.linspace(1.0, 1.6, 13), color='#ef4444', label='할인 착시 (1)')
    ax.axvline(1.0, color='black', ls='--', lw=1)
    ax.set_xlabel('세일 판매가 ÷ 같은 날 비세일 가격 중앙값  (1.6 이상은 1.6에 모음)')
    ax.set_ylabel('행 수')
    ax.set_title(f'세일 표시 상품 중 {train["label"].mean():.0%}는 시장 일반가보다 싸지 않다 (Train)')
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / 'eda_1_price_ratio.png', dpi=150)
    plt.close(fig)

    # 그림 2: 용량 단위별 착시 비율 (상품 수 함께 표시)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    t = (train.groupby('unit_type')
         .agg(rate=('label', 'mean'), products=('base', 'nunique'))
         .sort_values('rate'))
    ax.barh(t.index, t['rate'], color='#9ca3af')
    for i, (rate, n) in enumerate(zip(t['rate'], t['products'])):
        ax.text(rate + 0.01, i, f'{rate:.0%}  (상품 {n}개)', va='center')
    ax.axvline(train['label'].mean(), color='#ef4444', ls='--', lw=1, label='전체 평균')
    ax.set_xlim(0, 1)
    ax.set_xlabel('할인 착시 비율')
    ax.set_title('용량 단위별 할인 착시 비율 (Train)')
    ax.legend(loc='lower right')
    plt.tight_layout()
    fig.savefig(FIGURE_DIR / 'eda_2_rate_by_unit.png', dpi=150)
    plt.close(fig)
    print(f'\n[그래프] {FIGURE_DIR}/eda_1_price_ratio.png, eda_2_rate_by_unit.png 저장')


# ============================================================ 실행
def summarize(name, d):
    print(f'  {name:6s} {len(d):4d}행  상품 {d["base"].nunique():4d}개  '
          f'착시 {d["label"].sum():4d}행 ({d["label"].mean():.3f})')


def main():
    df = load_clean()
    print(f'[정제] 원본 {len(df)}행, 상품 {df["상품명"].nunique()}개, 용량 파싱 실패 상품 '
          f'{df.loc[df["qty"].isna(), "상품명"].nunique()}개')

    sale = build_label(df)
    train, valid, test = split(sale)

    print('\n[분할]')
    for name, d in [('train', train), ('valid', valid), ('test', test)]:
        summarize(name, d)

    state = fit_state(train)
    print('\n[결측·이상치]')
    for name, d in [('train', train), ('valid', valid), ('test', test)]:
        x = add_raw_features(d)
        outside = sum(((x[c] < lo) | (x[c] > hi)).sum() for c, (lo, hi) in state['clip'].items())
        print(f'  {name:6s} 용량 결측 {x["qty_missing"].sum():5d}행  잘린 값 {outside:5d}개')

    check_leakage(train, valid, test, state)
    draw_figures(train)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, d in [('train', train), ('valid', valid), ('test', test)]:
        d.to_csv(PROCESSED_DIR / f'{name}.csv', index=False)
    with open(PROCESSED_DIR / 'preprocess_state.json', 'w', encoding='utf-8') as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    print(f'\n[저장] {PROCESSED_DIR}/train.csv, valid.csv, test.csv, preprocess_state.json')


if __name__ == '__main__':
    main()
