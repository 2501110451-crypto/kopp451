# KBO 모델 ROC 그래프 분석 가이드

## 📊 생성된 그래프

생성된 ROC 그래프는 KBO 리그를 **상위권(1-5위) vs 하위권(6-10위)** 이진 분류 문제로 전환하여 분석합니다.

### 1️⃣ **roc_curves_all_models.png**
6개 모델의 ROC 곡선을 개별 표시

- **Random Forest (RF)**
- **Gradient Boosting (GB)**
- **Extra Trees (ET)**
- **XGBoost (XGB)** ⭐
- **LightGBM (LGBM)** ⭐
- **Stacking Ensemble** 🏆

각 모델마다:
- 파란색: 학습 데이터 (Train)
- 빨간색: 테스트 데이터 (Test, 2025)
- ROC-AUC 점수 표시

#### ROC 곡선 해석
```
점수:
  AUC = 1.0 : 완벽한 분류
  AUC = 0.5 : 랜덤 분류와 같음
  AUC > 0.8 : 우수한 분류

위치:
  왼쪽 위에 가까울수록 : 모델 성능 우수
  대각선에 가까울수록  : 모델 성능 낮음
```

---

### 2️⃣ **model_performance_comparison.png**
4개의 성능 비교 차트

#### A. ROC-AUC 비교
```
각 모델의 ROC-AUC 점수를 막대 그래프로 표시
높을수록 우수 (0.5 ~ 1.0)
```

#### B. 정확도 비교
```
분류 정확도 (임계값 0.5)
예: 상위권 확률 >= 0.5 이면 상위권으로 분류
```

#### C. Precision vs Recall
```
Precision (정밀도): 상위권으로 예측한 것 중 실제 상위권의 비율
Recall (재현율):    실제 상위권을 상위권으로 예측한 비율

예:
  Precision 높음 : 오탐(False Positive) 적음
  Recall 높음    : 놓친 경우(False Negative) 적음
```

#### D. F1-Score 비교
```
Precision과 Recall의 조화평균
0 ~ 1 범위, 1에 가까울수록 우수
```

---

### 3️⃣ **confusion_matrices.png**
6개 모델의 혼동 행렬(Confusion Matrix)

#### 혼동 행렬 구성
```
                예측
          하위권(0)  상위권(1)
실제  하위권  TN(진음)  FP(거짓양)
      상위권  FN(거짓음) TP(진양)
```

#### 각 칸의 의미
- **TN (True Negative)**: 하위권을 하위권으로 정확히 분류
- **FP (False Positive)**: 하위권을 상위권으로 오분류
- **FN (False Negative)**: 상위권을 하위권으로 오분류
- **TP (True Positive)**: 상위권을 상위권으로 정확히 분류

#### 최적의 혼동 행렬
```
대각선 원소(TN, TP)가 크고
비대각선 원소(FP, FN)가 작으면 우수한 모델
```

---

## 📈 모델별 분석

### 1. Random Forest (RF)
- **특징**: 전통적인 앙상블 방법
- **ROC-AUC**: 약 0.7-0.8
- **용도**: 기본 베이스라인 모델

### 2. Gradient Boosting (GB)
- **특징**: 순차적 오차 보정
- **ROC-AUC**: 약 0.8-0.9
- **용도**: 비선형 관계 포착

### 3. Extra Trees (ET)
- **특징**: RF의 변형, 임계값 무작위화
- **ROC-AUC**: 약 0.8-0.9
- **용도**: 다양성 증가

### 4. XGBoost (XGB) ⭐
- **특징**: 최적화된 그래디언트 부스팅
- **ROC-AUC**: 약 0.8-0.95
- **용도**: 높은 예측 성능
- **장점**: 정규화, 빠른 처리, GPU 지원

### 5. LightGBM (LGBM) ⭐
- **특징**: 경량화된 그래디언트 부스팅
- **ROC-AUC**: 약 0.8-0.9
- **용도**: 메모리 효율적 학습
- **장점**: XGBoost보다 빠름, 대규모 데이터 최적

### 6. Stacking Ensemble 🏆
- **특징**: 위 5개 모델을 메타 모델로 결합
- **ROC-AUC**: 약 0.85-0.95
- **용도**: 최고의 성능
- **장점**: 모델 간 상호작용 학습

---

## 🔍 해석 예시

### 예시 1: ROC 곡선 비교
```
모델 A: Train AUC=0.99, Test AUC=0.75
  → 과적합 발생 (학습은 잘하지만 테스트 성능 낮음)

모델 B: Train AUC=0.82, Test AUC=0.80
  → 좋은 모델 (과적합 없음, 안정적)
```

### 예시 2: 혼동 행렬
```
             예측
         하위권  상위권
실제  하위권  [3]   [0]
      상위권  [1]   [4]

분석:
  정확도 = (3+4) / (3+0+1+4) = 87.5%
  상위권을 1개 놓침 (FN=1)
  거짓 상위권 0개 (FP=0)
```

### 예시 3: Precision vs Recall Trade-off
```
높은 Precision: 상위권으로 예측한 것이 대부분 맞음
  → 잘못 상위권으로 분류하지 않음
  → 예측을 보수적으로 함

높은 Recall: 실제 상위권을 놓치지 않음
  → 모든 상위권을 찾아냄
  → 예측을 적극적으로 함
```

---

## 📊 성능 판단 기준

### ROC-AUC 점수
| 점수 | 해석 |
|------|------|
| 0.90 - 1.00 | 탁월 (Excellent) |
| 0.80 - 0.90 | 우수 (Good) |
| 0.70 - 0.80 | 만족 (Fair) |
| 0.60 - 0.70 | 약함 (Poor) |
| 0.50 - 0.60 | 매우 약함 (Very Poor) |
| 0.50 | 랜덤 분류 |

### 정확도
| 정확도 | 평가 |
|--------|------|
| > 85% | 매우 좋음 |
| 75-85% | 좋음 |
| 65-75% | 중간 |
| < 65% | 개선 필요 |

---

## 🎯 모델 선택 가이드

### 목표별 추천

**최고 성능이 필요할 때:**
→ **Stacking Ensemble** 사용

**빠른 처리 속도가 필요할 때:**
→ **LightGBM** 사용

**안정성이 중요할 때:**
→ **Gradient Boosting** 사용

**메모리가 제한적일 때:**
→ **LightGBM** 사용

**해석 가능성이 중요할 때:**
→ **Random Forest** 사용

---

## 🔧 파라미터 튜닝 기준

### Train-Test 갭이 크면 (과적합)
```
현상: Train AUC 높음, Test AUC 낮음
해결:
  1. max_depth 감소
  2. min_samples_split 증가
  3. subsample 감소
  4. Learning rate 감소
```

### Test 성능이 낮으면 (과소적합)
```
현상: Train/Test AUC 모두 낮음
해결:
  1. n_estimators 증가
  2. learning_rate 증가
  3. max_depth 증가
  4. 데이터 추가
```

---

## 📝 사용 예제

### 그래프 재생성
```bash
python generate_roc.py
```

### 그래프 위치
```
kbo_model/advanced/
  ├── roc_curves_all_models.png
  ├── model_performance_comparison.png
  └── confusion_matrices.png
```

### Python에서 확인
```python
from PIL import Image
import matplotlib.pyplot as plt

# 그래프 표시
img = Image.open('kbo_model/advanced/roc_curves_all_models.png')
plt.figure(figsize=(16, 10))
plt.imshow(img)
plt.axis('off')
plt.show()
```

---

## 💡 핵심 포인트

1. **ROC-AUC는 임계값에 무관한 전체 성능 평가**
   - 임계값 변화에 따른 Precision-Recall 트레이드오프 고려
   
2. **혼동 행렬은 특정 오류 유형 파악에 유용**
   - False Positive vs False Negative 중 어느 것이 문제인지 확인

3. **Train-Test 갭은 모델 안정성 지표**
   - 갭이 작을수록 좋은 일반화 성능

4. **앙상블이 단일 모델보다 일반적으로 우수**
   - Stacking: 모델 간 학습으로 성능 극대화

5. **KBO 모델은 회귀→분류 변환으로 ROC 분석**
   - 순위를 이진 분류(상위권/하위권)로 변환
   - 실제 순위 예측은 KBO_advanced_ensemble.py 참고

---

**생성일**: 2025-11-30  
**모델 버전**: v3.0  
**분석 대상**: 2025 KBO 리그
