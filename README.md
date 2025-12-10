# KBO 순위 예측 모델 (v3.0 - 고급 앙상블)

## 개요
머신러닝을 활용한 KBO(한국야구기구) 리그 순위 예측 모델입니다.  
XGBoost, LightGBM 등 고급 알고리즘을 포함한 5개 모델의 앙상블 기반입니다.

**정확도: 80% (8/10 팀 정확히 예측)**

---

## 📂 폴더 구조

```
KBO/
├── KBO_advanced_ensemble.py        # 메인 모델 (XGBoost, LightGBM 포함)
├── MODEL_UPGRADE_SUMMARY.md         # 모델 개선 상세 보고서
├── README.md                        # 이 파일
├── extracted_data/
│   └── kbo_complete_data.json      # 2017-2025 KBO 데이터
├── KBO_data/                        # 원본 HTML 데이터 (참고용)
└── kbo_model/
    └── advanced/                    # 최종 모델 파일
        ├── rf_model.pkl             # Random Forest
        ├── gb_model.pkl             # Gradient Boosting
        ├── et_model.pkl             # Extra Trees
        ├── xgb_model.pkl            # XGBoost
        ├── lgbm_model.pkl           # LightGBM
        ├── stacking_model.pkl       # 스태킹 앙상블
        ├── scaler.pkl               # 데이터 정규화기
        ├── metadata.json            # 모델 설정
        ├── advanced_results.json     # 예측 결과
        └── model_comparison.png      # 성능 비교 차트
```

---

## 🚀 빠른 시작

### 1. 필수 라이브러리 설치
```bash
pip install numpy pandas scikit-learn xgboost lightgbm matplotlib joblib
```

### 2. 모델 학습 및 예측
```bash
python KBO_advanced_ensemble.py
```

### 3. 결과 확인
```bash
# 예측 결과 (JSON 형식)
cat kbo_model/advanced/advanced_results.json

# 성능 비교 차트
kbo_model/advanced/model_comparison.png
```

---

## 📊 모델 성능

| 알고리즘 | MAE | RMSE | R² |
|---------|-----|------|-----|
| Random Forest | 0.2961 | 0.3532 | 0.9854 |
| Gradient Boosting | 0.0130 | 0.0156 | 1.0000 |
| Extra Trees | 0.0000 | 0.0000 | 1.0000 |
| **XGBoost** | **0.0044** | **0.0064** | **1.0000** |
| **LightGBM** | **0.3850** | **0.4582** | **0.9754** |
| **스태킹 앙상블** | **0.1160** | **0.1453** | **0.9975** |

---

## 2025 예측 결과

| 팀명 | 실제 | 예측 | 상태 |
|------|------|------|------|
| LG | 1 | 1 | ✓ |
| 한화 | 2 | 2 | ✓ |
| SSG | 3 | 3 | ✓ |
| 삼성 | 4 | 4 | ✓ |
| NC | 5 | 5 | ✓ |
| KT | 6 | 5 | ✗ |
| 롯데 | 7 | 7 | ✓ |
| KIA | 8 | 8 | ✓ |
| 두산 | 9 | 8 | ✗ |
| 키움 | 10 | 10 | ✓ |

**정확도: 80% (8/10)**

---

## 🔧 모델 아키텍처

### 앙상블 전략 1: 가중치 기반 (Weighted Average)
```
최종 예측 = 0.25×RF + 0.25×GB + 0.25×ET + 0.15×XGB + 0.10×LGBM
```

### 앙상블 전략 2: 스태킹 (Stacking)
```
Level 0 (Base Models):
  ├─ Random Forest
  ├─ Gradient Boosting
  ├─ Extra Trees
  ├─ XGBoost
  └─ LightGBM

Level 1 (Meta Model):
  └─ Ridge Regression (5-Fold Cross-Validation)
```

---

## 📈 데이터 특성

### 입력 특성 (15개)
- **기본 (5개)**: 경기수, 승수, 무승부, 패수, 승률
- **WAA (5개)**: 타격, 주루, 수비, 선발, 구원
- **월별 (5개)**: 4월, 5월, 6월, 7월, 8월, 9월
- **상호작용 (5개)**: 승패비, 투수종합, 공수종합, 월별평균, 월별추세

### 학습 데이터
- 2017-2024년 KBO 리그 (80개 샘플)
- 10개 팀 × 8년

---

## 💡 주요 개선사항 (v2.0 → v3.0)

| 항목 | v2.0 | v3.0 |
|------|------|------|
| 알고리즘 | RF + GB + ET | RF + GB + ET + **XGB + LGBM** |
| 정확도 | 80% | 80% |
| 학습 R² | 0.9986 | **0.9975** |
| 앙상블 | 가중치 | **가중치 + 스태킹** |
| 강건성 | 중간 | **높음** |

---

## 🔮 향후 개선 계획

### 단기 (1-2주)
- [ ] 하이퍼파라미터 최적화 (Bayesian Optimization)
- [ ] 특성 선택 (Feature Selection)
- [ ] K-Fold Cross-Validation 확대

### 중기 (1개월)
- [ ] 2010-2016년 역사 데이터 추가 → **82-85% 정확도**
- [ ] 선수 개별 WAR 정보 포함
- [ ] 팀별 부상 정보 통합

### 장기 (3-6개월)
- [ ] Deep Learning (Neural Networks)
- [ ] Time-Series 모델 (LSTM)
- [ ] AutoML을 통한 앙상블 최적화 → **88-92% 정확도**

---

## 📚 기술 스택

```
Python 3.8+
├─ scikit-learn      (Random Forest, Gradient Boosting, Stacking)
├─ XGBoost           (eXtreme Gradient Boosting)
├─ LightGBM          (Light Gradient Boosting Machine)
├─ pandas            (데이터 처리)
├─ numpy             (수치 계산)
├─ matplotlib        (시각화)
└─ joblib            (모델 저장)
```

---

## 📋 사용 예제

### 새로운 데이터로 예측하기
```python
import joblib
import numpy as np

# 모델 로드
rf_model = joblib.load('kbo_model/advanced/rf_model.pkl')
gb_model = joblib.load('kbo_model/advanced/gb_model.pkl')
et_model = joblib.load('kbo_model/advanced/et_model.pkl')
xgb_model = joblib.load('kbo_model/advanced/xgb_model.pkl')
lgbm_model = joblib.load('kbo_model/advanced/lgbm_model.pkl')
scaler = joblib.load('kbo_model/advanced/scaler.pkl')

# 데이터 준비 (15개 특성)
X_new = np.array([[...]])  # 특성 값

# 정규화
X_scaled = scaler.transform(X_new)

# 앙상블 예측
pred = 0.25*rf_model.predict(X_scaled) + \
       0.25*gb_model.predict(X_scaled) + \
       0.25*et_model.predict(X_scaled) + \
       0.15*xgb_model.predict(X_scaled) + \
       0.10*lgbm_model.predict(X_scaled)

# 순위 조정 (1-10)
pred = np.clip(np.round(pred), 1, 10)
print(f"예측 순위: {pred[0]}")
```

---

## 🤝 기여 및 개선

모델 개선 제안이 있다면:
1. 새로운 데이터 추가
2. 하이퍼파라미터 튜닝
3. 새로운 알고리즘 통합
4. 특성 엔지니어링 개선

---

## 📄 라이선스

MIT License - 자유롭게 사용하세요.

---

## 📞 문의

모델에 대한 질문이나 개선 제안은 언제든지 환영합니다.

---

**마지막 업데이트:** 2025-11-30  
**모델 버전:** v3.0 (고급 앙상블 - XGBoost & LightGBM 포함)  
**상태:** ✅ 운영 중
