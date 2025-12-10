import json
import pandas as pd
import numpy as np
import warnings
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import Ridge
import joblib
from pathlib import Path
import os

warnings.filterwarnings('ignore')

# XGBoost와 LightGBM 선택적 임포트
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARNING] XGBoost not installed. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("[WARNING] LightGBM not installed. Install with: pip install lightgbm")


class AdvancedKBOModel:
    def __init__(self, data_path, model_save_path):
        self.data_path = data_path
        self.model_save_path = model_save_path
        self.data = None
        self.training_data = None
        self.test_data = None
        self.models = {}
        
    def load_data(self):
        """데이터 로드"""
        print("[INFO] Loading data...")
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        print(f"[OK] Loaded {len(self.data)} seasons")
        
    def prepare_training_data(self):
        """개선된 특성을 포함한 학습 데이터 준비"""
        print("[INFO] Preparing training data (2017-2024)...")
        
        training_records = []
        
        for year in range(2017, 2025):
            year_str = str(year)
            if year_str not in self.data:
                continue
            
            year_data = self.data[year_str]
            ranking = year_data.get('정규시즌_순위', [])
            analysis = year_data.get('팀_분석', [])
            monthly = year_data.get('월별_팀성적', [])
            
            analysis_dict = {item['팀']: item for item in analysis}
            monthly_dict = {item['팀']: item for item in monthly}
            
            for rank_item in ranking:
                team_name = rank_item['팀']
                team_analysis = analysis_dict.get(team_name, {})
                team_monthly = monthly_dict.get(team_name, {})
                
                try:
                    # 월별 성적 추출
                    monthly_values = []
                    for month in ['4월', '5월', '6월', '7월', '8월', '9월']:
                        val = team_monthly.get(month, '0')
                        try:
                            monthly_values.append(float(val.replace('+', '')))
                        except:
                            monthly_values.append(0)
                    
                    wins = int(rank_item.get('승수', 0))
                    losses = int(rank_item.get('패수', 0))
                    win_rate = float(rank_item.get('승률', 0))
                    batting = float(team_analysis.get('타격', 0))
                    starter = float(team_analysis.get('선발', 0))
                    relief = float(team_analysis.get('구원', 0))
                    defense = float(team_analysis.get('수비', 0))
                    
                    # 상호작용 특성 (Interaction Features)
                    win_loss_ratio = wins / (losses + 1)
                    pitcher_score = starter + relief
                    batting_defense_score = batting + defense
                    
                    # 월별 추세 특성
                    monthly_avg = np.mean(monthly_values)
                    monthly_trend = monthly_values[-1] - monthly_values[0] if len(monthly_values) > 1 else 0
                    
                    record = {
                        '연도': year,
                        '팀': team_name,
                        '경기수': int(rank_item.get('경기수', 0)),
                        '승수': wins,
                        '무승부': int(rank_item.get('무승부', 0)),
                        '패수': losses,
                        '승률': win_rate,
                        '타격': batting,
                        '주루': float(team_analysis.get('주루', 0)),
                        '수비': defense,
                        '선발': starter,
                        '구원': relief,
                        '4월': monthly_values[0],
                        '5월': monthly_values[1],
                        '6월': monthly_values[2],
                        '7월': monthly_values[3],
                        '8월': monthly_values[4],
                        '9월': monthly_values[5],
                        '승패비': win_loss_ratio,
                        '투수종합': pitcher_score,
                        '공수종합': batting_defense_score,
                        '월별평균': monthly_avg,
                        '월별추세': monthly_trend,
                        '순위': int(rank_item.get('순위', 0)),
                    }
                    training_records.append(record)
                except (ValueError, TypeError):
                    continue
        
        self.training_data = pd.DataFrame(training_records)
        print(f"[OK] Created training dataset: {len(self.training_data)} records")
        
    def prepare_test_data(self):
        """2025 테스트 데이터 준비"""
        print("[INFO] Preparing test data (2025)...")
        
        test_records = []
        
        year_str = '2025'
        if year_str not in self.data:
            print("[ERROR] 2025 data not found")
            return False
        
        year_data = self.data[year_str]
        ranking = year_data.get('정규시즌_순위', [])
        analysis = year_data.get('팀_분석', [])
        monthly = year_data.get('월별_팀성적', [])
        
        analysis_dict = {item['팀']: item for item in analysis}
        monthly_dict = {item['팀']: item for item in monthly}
        
        for rank_item in ranking:
            team_name = rank_item['팀']
            team_analysis = analysis_dict.get(team_name, {})
            team_monthly = monthly_dict.get(team_name, {})
            
            try:
                monthly_values = []
                for month in ['4월', '5월', '6월', '7월', '8월', '9월']:
                    val = team_monthly.get(month, '0')
                    try:
                        monthly_values.append(float(val.replace('+', '')))
                    except:
                        monthly_values.append(0)
                
                wins = int(rank_item.get('승수', 0))
                losses = int(rank_item.get('패수', 0))
                win_rate = float(rank_item.get('승률', 0))
                batting = float(team_analysis.get('타격', 0))
                starter = float(team_analysis.get('선발', 0))
                relief = float(team_analysis.get('구원', 0))
                defense = float(team_analysis.get('수비', 0))
                
                win_loss_ratio = wins / (losses + 1)
                pitcher_score = starter + relief
                batting_defense_score = batting + defense
                monthly_avg = np.mean(monthly_values)
                monthly_trend = monthly_values[-1] - monthly_values[0] if len(monthly_values) > 1 else 0
                
                record = {
                    '연도': 2025,
                    '팀': team_name,
                    '경기수': int(rank_item.get('경기수', 0)),
                    '승수': wins,
                    '무승부': int(rank_item.get('무승부', 0)),
                    '패수': losses,
                    '승률': win_rate,
                    '타격': batting,
                    '주루': float(team_analysis.get('주루', 0)),
                    '수비': defense,
                    '선발': starter,
                    '구원': relief,
                    '4월': monthly_values[0],
                    '5월': monthly_values[1],
                    '6월': monthly_values[2],
                    '7월': monthly_values[3],
                    '8월': monthly_values[4],
                    '9월': monthly_values[5],
                    '승패비': win_loss_ratio,
                    '투수종합': pitcher_score,
                    '공수종합': batting_defense_score,
                    '월별평균': monthly_avg,
                    '월별추세': monthly_trend,
                    '실제_순위': int(rank_item.get('순위', 0)),
                }
                test_records.append(record)
            except (ValueError, TypeError):
                continue
        
        self.test_data = pd.DataFrame(test_records)
        print(f"[OK] Created test dataset: {len(self.test_data)} records")
        return len(self.test_data) > 0
    
    def train_advanced_models(self):
        """고급 알고리즘 학습"""
        print("[INFO] Training advanced ensemble models...")
        
        # 특성 선택
        feature_columns = [col for col in self.training_data.columns 
                          if col not in ['연도', '팀', '순위']]
        
        X = self.training_data[feature_columns].values
        y = self.training_data['순위'].values
        
        # 정규화
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 모델 1: Random Forest
        print("  [1] Training Random Forest...")
        rf_model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_scaled, y)
        self.models['RF'] = (rf_model, 'scaled')
        
        # 모델 2: Gradient Boosting
        print("  [2] Training Gradient Boosting...")
        gb_model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            random_state=42
        )
        gb_model.fit(X_scaled, y)
        self.models['GB'] = (gb_model, 'scaled')
        
        # 모델 3: Extra Trees
        print("  [3] Training Extra Trees...")
        et_model = ExtraTreesRegressor(
            n_estimators=200,
            max_depth=12,
            random_state=42,
            n_jobs=-1
        )
        et_model.fit(X_scaled, y)
        self.models['ET'] = (et_model, 'scaled')
        
        # 모델 4: XGBoost (선택적)
        if XGBOOST_AVAILABLE:
            print("  [4] Training XGBoost...")
            xgb_model = xgb.XGBRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbosity=0
            )
            xgb_model.fit(X, y)  # XGBoost는 정규화 불필요
            self.models['XGB'] = (xgb_model, 'raw')
        else:
            print("  [4] XGBoost skipped (not installed)")
        
        # 모델 5: LightGBM (선택적)
        if LIGHTGBM_AVAILABLE:
            print("  [5] Training LightGBM...")
            lgb_model = lgb.LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=7,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                verbose=-1
            )
            lgb_model.fit(X, y)  # LightGBM도 정규화 불필요
            self.models['LGBM'] = (lgb_model, 'raw')
        else:
            print("  [5] LightGBM skipped (not installed)")
        
        self.scaler = scaler
        self.feature_columns = feature_columns
        self.X_scaled = X_scaled
        self.y = y
        
        return feature_columns
    
    def evaluate_individual_models(self):
        """개별 모델 성능 평가"""
        print("\n[Individual Model Performance - Training Data]")
        print("=" * 80)
        
        individual_scores = {}
        
        for model_name, (model, data_type) in self.models.items():
            X = self.X_scaled if data_type == 'scaled' else self.training_data[self.feature_columns].values
            y_pred = model.predict(X)
            
            mae = mean_absolute_error(self.y, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y, y_pred))
            r2 = r2_score(self.y, y_pred)
            
            individual_scores[model_name] = {'MAE': mae, 'RMSE': rmse, 'R²': r2}
            
            print(f"{model_name:15} | MAE: {mae:.4f} | RMSE: {rmse:.4f} | R²: {r2:.4f}")
        
        print("=" * 80)
        return individual_scores
    
    def train_stacking_model(self):
        """스태킹 앙상블 모델 학습"""
        print("\n[INFO] Training Stacking Ensemble...")
        
        # Base 모델들 (정규화된 데이터)
        base_models = [
            ('rf', RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_split=3, random_state=42, n_jobs=-1)),
            ('gb', GradientBoostingRegressor(n_estimators=200, learning_rate=0.03, max_depth=5, subsample=0.8, random_state=42)),
            ('et', ExtraTreesRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)),
        ]
        
        # 선택적으로 XGBoost와 LightGBM 추가
        if XGBOOST_AVAILABLE:
            base_models.append(('xgb', xgb.XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, subsample=0.8, random_state=42, verbosity=0, n_jobs=-1)))
        
        if LIGHTGBM_AVAILABLE:
            base_models.append(('lgbm', lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=7, subsample=0.8, random_state=42, verbose=-1, n_jobs=-1)))
        
        # Meta 모델
        meta_model = Ridge(alpha=1.0)
        
        # 스태킹 모델 생성
        stacking_model = StackingRegressor(
            estimators=base_models,
            final_estimator=meta_model,
            cv=5
        )
        
        # 학습 (정규화되지 않은 데이터)
        X = self.training_data[self.feature_columns].values
        stacking_model.fit(X, self.y)
        
        # 성능 평가
        y_pred = stacking_model.predict(X)
        mae = mean_absolute_error(self.y, y_pred)
        rmse = np.sqrt(mean_squared_error(self.y, y_pred))
        r2 = r2_score(self.y, y_pred)
        
        print(f"\n[Stacking Model Performance]")
        print(f"  MAE:  {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R²:   {r2:.4f}")
        
        self.stacking_model = stacking_model
        self.stacking_scores = {'MAE': mae, 'RMSE': rmse, 'R²': r2}
        
        return stacking_model
    
    def predict_2025_weighted_ensemble(self):
        """가중치 기반 앙상블 예측"""
        print("\n[INFO] Predicting 2025 rankings (Weighted Ensemble)...")
        
        X_test = self.test_data[self.feature_columns].values
        X_test_scaled = self.scaler.transform(X_test)
        
        predictions_dict = {}
        
        # 각 모델의 예측 수집
        for model_name, (model, data_type) in self.models.items():
            X = X_test_scaled if data_type == 'scaled' else X_test
            predictions_dict[model_name] = model.predict(X)
        
        # 가중치 기반 앙상블
        # RF: 25%, GB: 25%, ET: 25%, XGB: 15%, LGBM: 10%
        weights = {
            'RF': 0.25,
            'GB': 0.25,
            'ET': 0.25,
            'XGB': 0.15 if XGBOOST_AVAILABLE else 0,
            'LGBM': 0.10 if LIGHTGBM_AVAILABLE else 0
        }
        
        # 가중치 정규화
        total_weight = sum(weights.values())
        weights = {k: v/total_weight for k, v in weights.items()}
        
        weighted_predictions = np.zeros(len(X_test))
        for model_name, weight in weights.items():
            if model_name in predictions_dict:
                weighted_predictions += weight * predictions_dict[model_name]
        
        # 순위를 1-10 범위로 조정
        weighted_predictions = np.clip(weighted_predictions, 1, 10)
        weighted_predictions = np.round(weighted_predictions).astype(int)
        
        self.test_data['가중치앙상블'] = weighted_predictions
        
        return weighted_predictions
    
    def predict_2025_stacking(self):
        """스태킹 앙상블 예측"""
        print("[INFO] Predicting 2025 rankings (Stacking)...")
        
        X_test = self.test_data[self.feature_columns].values
        stacking_predictions = self.stacking_model.predict(X_test)
        
        # 순위를 1-10 범위로 조정
        stacking_predictions = np.clip(stacking_predictions, 1, 10)
        stacking_predictions = np.round(stacking_predictions).astype(int)
        
        self.test_data['스태킹앙상블'] = stacking_predictions
        
        return stacking_predictions
    
    def evaluate_all_predictions(self):
        """모든 예측 방식 평가"""
        print("\n[2025 Prediction Results - All Methods]")
        print("=" * 100)
        
        comparison = self.test_data[['팀', '실제_순위']].copy()
        
        if '가중치앙상블' in self.test_data.columns:
            comparison['가중치앙상블'] = self.test_data['가중치앙상블']
        
        if '스태킹앙상블' in self.test_data.columns:
            comparison['스태킹앙상블'] = self.test_data['스태킹앙상블']
        
        comparison = comparison.sort_values('실제_순위')
        
        print("\n" + comparison.to_string(index=False))
        
        # 정확도 계산
        print("\n" + "=" * 100)
        print("[Accuracy Comparison]")
        
        if '가중치앙상블' in comparison.columns:
            weighted_accuracy = (comparison['실제_순위'] == comparison['가중치앙상블']).sum() / len(comparison)
            weighted_mae = mean_absolute_error(comparison['실제_순위'], comparison['가중치앙상블'])
            print(f"  가중치 앙상블: {weighted_accuracy*100:.1f}% (MAE: {weighted_mae:.4f})")
        
        if '스태킹앙상블' in comparison.columns:
            stacking_accuracy = (comparison['실제_순위'] == comparison['스태킹앙상블']).sum() / len(comparison)
            stacking_mae = mean_absolute_error(comparison['실제_순위'], comparison['스태킹앙상블'])
            print(f"  스태킹 앙상블:  {stacking_accuracy*100:.1f}% (MAE: {stacking_mae:.4f})")
        
        return comparison
    
    def save_advanced_models(self):
        """고급 모델 저장"""
        print(f"\n[INFO] Saving advanced models...")
        
        advanced_path = os.path.join(self.model_save_path, 'advanced')
        Path(advanced_path).mkdir(parents=True, exist_ok=True)
        
        # 개별 모델 저장
        for model_name, (model, data_type) in self.models.items():
            joblib.dump(model, os.path.join(advanced_path, f'{model_name.lower()}_model.pkl'))
        
        # 스태킹 모델 저장
        if hasattr(self, 'stacking_model'):
            joblib.dump(self.stacking_model, os.path.join(advanced_path, 'stacking_model.pkl'))
        
        # 스케일러 저장
        joblib.dump(self.scaler, os.path.join(advanced_path, 'scaler.pkl'))
        
        # 메타데이터 저장
        metadata = {
            'feature_columns': self.feature_columns,
            'model_types': list(self.models.keys()),
            'ensemble_method': 'weighted + stacking',
            'xgboost_available': XGBOOST_AVAILABLE,
            'lightgbm_available': LIGHTGBM_AVAILABLE,
            'version': '3.0'
        }
        with open(os.path.join(advanced_path, 'metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        
        print(f"[OK] Advanced models saved to {advanced_path}")
    
    def save_detailed_results(self, comparison_df, individual_scores):
        """상세 결과 저장"""
        output_file = os.path.join(self.model_save_path, 'advanced', 'advanced_results.json')
        
        results = {
            '모델_정보': {
                'XGBoost': XGBOOST_AVAILABLE,
                'LightGBM': LIGHTGBM_AVAILABLE,
                '버전': '3.0'
            },
            '개별모델_성능': individual_scores,
            '스태킹모델_성능': self.stacking_scores if hasattr(self, 'stacking_scores') else {},
            '예측_결과': comparison_df.to_dict('records'),
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"[OK] Detailed results saved to {output_file}")
    
    def run(self):
        """전체 파이프라인 실행"""
        print("="*100)
        print("KBO Advanced Ensemble Model with XGBoost & LightGBM")
        print("="*100)
        
        self.load_data()
        self.prepare_training_data()
        
        if not self.prepare_test_data():
            print("[ERROR] Failed to prepare test data")
            return
        
        self.train_advanced_models()
        individual_scores = self.evaluate_individual_models()
        
        self.train_stacking_model()
        
        self.predict_2025_weighted_ensemble()
        self.predict_2025_stacking()
        
        comparison = self.evaluate_all_predictions()
        self.save_advanced_models()
        self.save_detailed_results(comparison, individual_scores)
        
        print("\n" + "="*100)
        print("Advanced model training and prediction completed!")
        print("="*100)


def main():
    data_path = r'C:\Users\bigone\Desktop\KBO\extracted_data\kbo_complete_data.json'
    model_save_path = r'C:\Users\bigone\Desktop\KBO\kbo_model'
    
    model = AdvancedKBOModel(data_path, model_save_path)
    model.run()


if __name__ == '__main__':
    main()
