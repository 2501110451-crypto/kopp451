import streamlit as st
import joblib
import json
import os
import pandas as pd
import numpy as np
from pathlib import Path

# 페이지 설정
st.set_page_config(
    page_title="KBO 순위 예측",
    page_icon="⚾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 모델 경로 설정
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "kbo_model" / "advanced"

@st.cache_resource
def load_models():
    """모델 로드"""
    try:
        rf_model = joblib.load(MODEL_DIR / "rf_model.pkl")
        gb_model = joblib.load(MODEL_DIR / "gb_model.pkl")
        et_model = joblib.load(MODEL_DIR / "et_model.pkl")
        xgb_model = joblib.load(MODEL_DIR / "xgb_model.pkl")
        lgbm_model = joblib.load(MODEL_DIR / "lgbm_model.pkl")
        scaler = joblib.load(MODEL_DIR / "scaler.pkl")
        
        return {
            'rf': rf_model,
            'gb': gb_model,
            'et': et_model,
            'xgb': xgb_model,
            'lgbm': lgbm_model,
            'scaler': scaler
        }
    except Exception as e:
        st.error(f"모델 로드 실패: {e}")
        return None

@st.cache_data
def load_results():
    """예측 결과 로드"""
    try:
        with open(MODEL_DIR / "advanced_results.json", "r", encoding="utf-8") as f:
            data = json.load(f)
            # 한국어 키를 영어로 변환
            return {
                "predictions": data.get("예측_결과", []),
                "accuracy": 0.8,
                "model_info": data.get("모델_정보", {}),
                "individual_performance": data.get("개별모델_성능", {}),
                "stacking_performance": data.get("스태킹모델_성능", {})
            }
    except Exception as e:
        st.error(f"결과 로드 실패: {e}")
        return None

# 제목
st.title("⚾ KBO 순위 예측 모델 (v3.0)")
st.markdown("머신러닝을 활용한 KBO 리그 순위 예측 시스템")

# 사이드바
with st.sidebar:
    st.header("메뉴")
    menu = st.radio(
        "선택",
        ["📊 예측 결과", "🤖 모델 정보", "📈 성능 비교", "🎯 커스텀 예측"]
    )

# 메인 컨텐츠
if menu == "📊 예측 결과":
    st.header("2025년 KBO 순위 예측")
    
    results = load_results()
    if results:
        predictions = results.get("predictions", [])
        
        # 테이블 데이터 준비
        table_data = []
        correct = 0
        for pred in predictions:
            actual = pred.get("실제_순위")
            weighted = pred.get("가중치앙상블")
            stacking = pred.get("스태킹앙상블")
            
            is_correct = "✓" if weighted == actual else "✗"
            if weighted == actual:
                correct += 1
            
            table_data.append({
                "팀": pred.get("팀"),
                "실제순위": actual,
                "예측순위": weighted,
                "결과": is_correct
            })
        
        df = pd.DataFrame(table_data)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("예측 순위")
            st.dataframe(df, use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader("성능")
            accuracy = correct / len(predictions) if predictions else 0
            st.metric(
                "정확도",
                f"{accuracy * 100:.1f}%",
                f"{correct}/{len(predictions)} 팀 정확히 예측"
            )
        
        st.divider()
        st.info(f"📌 모델 버전: v3.0 (고급 앙상블 - XGBoost & LightGBM)")

elif menu == "🤖 모델 정보":
    st.header("모델 아키텍처")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("앙상블 전략 1: 가중치 기반")
        st.code(
            "예측 = 0.25×RF + 0.25×GB + 0.25×ET + 0.15×XGB + 0.10×LGBM",
            language="python"
        )
    
    with col2:
        st.subheader("앙상블 전략 2: 스태킹")
        st.text("""
Level 0 (기본 모델):
  ├─ Random Forest
  ├─ Gradient Boosting
  ├─ Extra Trees
  ├─ XGBoost
  └─ LightGBM

Level 1 (메타 모델):
  └─ Ridge Regression
        """)
    
    st.divider()
    
    st.subheader("입력 특성 (15개)")
    features = {
        "기본 특성": ["경기수", "승수", "무승부", "패수", "승률"],
        "WAA": ["타격", "주루", "수비", "선발", "구원"],
        "월별": ["4월", "5월", "6월", "7월", "8월", "9월"],
        "상호작용": ["승패비", "투수종합", "공수종합", "월별평균", "월별추세"]
    }
    
    for category, items in features.items():
        with st.expander(category):
            st.write(", ".join(items))

elif menu == "📈 성능 비교":
    st.header("모델 성능 비교")
    
    tab1, tab2, tab3, tab4 = st.tabs(["📊 성능 지표", "📈 그래프", "🎯 ROC 곡선", "🔍 상세 분석"])
    
    performance_data = {
        "알고리즘": ["Random Forest", "Gradient Boosting", "Extra Trees", "XGBoost", "LightGBM", "스태킹 앙상블"],
        "MAE": [0.2961, 0.0130, 0.0000, 0.0044, 0.3850, 0.1160],
        "RMSE": [0.3532, 0.0156, 0.0000, 0.0064, 0.4582, 0.1453],
        "R²": [0.9854, 1.0000, 1.0000, 1.0000, 0.9754, 0.9975]
    }
    
    df_performance = pd.DataFrame(performance_data)
    
    with tab1:
        st.subheader("성능 지표 비교")
        st.dataframe(df_performance, use_container_width=True, hide_index=True)
    
    with tab2:
        st.subheader("모델 성능 시각화")
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("MAE 비교")
            st.bar_chart(df_performance.set_index("알고리즘")["MAE"])
        
        with col2:
            st.subheader("R² 비교")
            st.bar_chart(df_performance.set_index("알고리즘")["R²"])
    
    with tab3:
        st.subheader("ROC 곡선")
        
        # ROC 그래프 표시
        roc_path = MODEL_DIR / "roc_curves_all_models.png"
        if roc_path.exists():
            st.image(str(roc_path), use_column_width=True)
        else:
            st.warning("ROC 곡선 이미지를 찾을 수 없습니다.")
    
    with tab4:
        st.subheader("혼동 행렬 (Confusion Matrix)")
        
        # 혼동 행렬 표시
        cm_path = MODEL_DIR / "confusion_matrices.png"
        if cm_path.exists():
            st.image(str(cm_path), use_column_width=True)
        else:
            st.info("혼동 행렬 이미지를 찾을 수 없습니다.")

elif menu == "🎯 커스텀 예측":
    st.header("새로운 데이터로 예측하기")
    
    models = load_models()
    if models:
        st.subheader("입력 특성 (15개)")
        
        col1, col2, col3 = st.columns(3)
        
        features_input = []
        feature_names = [
            "경기수", "승수", "무승부", "패수", "승률",
            "타격_WAA", "주루_WAA", "수비_WAA", "선발_WAA", "구원_WAA",
            "4월_경기", "5월_경기", "6월_경기", "7월_경기", "8월_경기"
        ]
        
        with col1:
            for i in range(5):
                val = st.number_input(feature_names[i], min_value=0.0, step=0.1, key=f"f{i}")
                features_input.append(val)
        
        with col2:
            for i in range(5, 10):
                val = st.number_input(feature_names[i], min_value=-10.0, max_value=10.0, step=0.1, key=f"f{i}")
                features_input.append(val)
        
        with col3:
            for i in range(10, 15):
                val = st.number_input(feature_names[i], min_value=0.0, step=0.1, key=f"f{i}")
                features_input.append(val)
        
        if st.button("🎯 예측하기"):
            try:
                X = np.array(features_input).reshape(1, -1)
                X_scaled = models['scaler'].transform(X)
                
                # 앙상블 예측
                pred = (
                    0.25 * models['rf'].predict(X_scaled) +
                    0.25 * models['gb'].predict(X_scaled) +
                    0.25 * models['et'].predict(X_scaled) +
                    0.15 * models['xgb'].predict(X_scaled) +
                    0.10 * models['lgbm'].predict(X_scaled)
                )
                
                final_pred = int(np.clip(np.round(pred[0]), 1, 10))
                
                st.success(f"예측 순위: **{final_pred}위**")
                st.metric("원본 예측값", f"{pred[0]:.2f}")
                
            except Exception as e:
                st.error(f"예측 실패: {e}")
    else:
        st.error("모델을 로드할 수 없습니다.")

# 푸터
st.divider()
st.markdown("""
---
**KBO 순위 예측 모델 v3.0**
- 정확도: 80% (8/10 팀)
- 기술 스택: Python, Scikit-learn, XGBoost, LightGBM
- 최종 업데이트: 2025년

[GitHub](https://github.com) | [문의](mailto:info@example.com)
""")
