"""
5단계: AI 가 낸 숫자 3개를 '다른 방법' 으로 다시 확인한다.

실행 (프로젝트 루트에서):
    python -m src.model.verify_numbers

final_test.py 가 scikit-learn 함수와 전처리 코드로 낸 숫자를, 그 코드를 쓰지 않고 다시 계산한다.
  1. 최종 모델 Test F1·재현율·정밀도  → sklearn 없이 TP/FP/FN 을 직접 세서 공식으로 계산
  2. Test 착시 비율과 라벨            → make_dataset.py 를 쓰지 않고 원본 CSV 에서 라벨을 새로 계산
  3. 사람 규칙 Test F1                → HumanRule 클래스·더미 열 없이 원래 글자 열(chain, unit_type)로 판정
Test 를 새로 평가하는 것이 아니다. 이미 저장한 결과(test_result.json, test_predictions.csv)와 원본만 읽는다.
"""
import json

import pandas as pd

from src.config import PROCESSED_DIR, RAW_ENCODING, RAW_PRICE_FILE, ROOT

EXP_DIR = ROOT / 'experiments'


def f1_by_hand(y, pred):
    """정의 그대로: 정밀도 = TP/(TP+FP), 재현율 = TP/(TP+FN), F1 = 2PR/(P+R)"""
    tp = sum(1 for a, b in zip(y, pred) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y, pred) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, pred) if a == 1 and b == 0)
    p, r = tp / (tp + fp), tp / (tp + fn)
    return {'TP': tp, 'FP': fp, 'FN': fn, '정밀도': p, '재현율': r, 'F1': 2 * p * r / (p + r)}


def check(name, ai_value, my_value):
    ok = abs(ai_value - my_value) < 1e-9
    print(f'  {name:28s} AI {ai_value:.4f}  재계산 {my_value:.4f}  → {"일치" if ok else "불일치!"}')
    return ok


def main():
    with open(EXP_DIR / 'test_result.json', encoding='utf-8') as f:
        ai = json.load(f)
    preds = pd.read_csv(EXP_DIR / 'test_predictions.csv')
    test = pd.read_csv(PROCESSED_DIR / 'test.csv')
    all_ok = True

    # ---------- 1. 최종 모델 F1 을 손으로 세기
    print('[1] 최종 모델 Test 지표 — TP/FP/FN 직접 세기')
    # 저장된 예측이 정말 '확률 ≥ 0.45' 로 만들어졌는지도 확인
    all_ok &= bool(((preds['proba'] >= 0.45).astype(int) == preds['pred']).all())
    hand = f1_by_hand(preds['label'].tolist(), preds['pred'].tolist())
    print(f'  TP {hand["TP"]}, FP {hand["FP"]}, FN {hand["FN"]}')
    m = ai['최종모델(RF leaf20, 임계값 0.45)']
    for k in ['F1', '재현율', '정밀도']:
        all_ok &= check(k, m[k], hand[k])

    # ---------- 2. 원본에서 라벨을 새로 계산
    print('\n[2] Test 착시 비율 — 원본 CSV 에서 라벨 새로 만들기')
    raw = pd.read_csv(RAW_PRICE_FILE, encoding=RAW_ENCODING).drop_duplicates()
    raw = raw[raw['원플러스원'] != 'Y']
    sale = raw[raw['세일여부'] == 'Y']
    normal = raw[raw['세일여부'] != 'Y']            # N 또는 빈칸
    ref = normal.groupby(['상품명', '조사일'])['판매가격'].agg(['median', 'count']).reset_index()
    ref = ref[ref['count'] >= 3]
    mine = sale.merge(ref, on=['상품명', '조사일'])[['상품명', '조사일', '판매가격', 'median']]
    mine = mine.drop_duplicates()
    mine['my_label'] = (mine['판매가격'] >= mine['median']).astype(int)

    joined = test.merge(mine, on=['상품명', '조사일', '판매가격'], how='left')
    print(f'  Test {len(test)}행 중 원본에서 찾은 행: {joined["my_label"].notna().sum()}')
    print(f'  라벨이 다른 행: {(joined["my_label"] != joined["label"]).sum()}')
    all_ok &= len(joined) == len(test) and bool((joined['my_label'] == joined['label']).all())
    all_ok &= check('착시 비율', ai['test_착시비율'], joined['my_label'].mean())

    # ---------- 3. 사람 규칙을 글자 열로 직접 판정
    print('\n[3] 사람 규칙 Test F1 — 원래 열로 직접 판정')
    rule_pred = ((test['chain'] == '롯데슈퍼') | (test['unit_type'] == 'ml')).astype(int)
    hand_rule = f1_by_hand(test['label'].tolist(), rule_pred.tolist())
    print(f'  TP {hand_rule["TP"]}, FP {hand_rule["FP"]}, FN {hand_rule["FN"]}')
    all_ok &= check('F1', ai['비교: 기준선2 사람 규칙']['F1'], hand_rule['F1'])

    print('\n결론:', '세 숫자 모두 일치' if all_ok else '불일치가 있다. 위를 확인할 것')


if __name__ == '__main__':
    main()
