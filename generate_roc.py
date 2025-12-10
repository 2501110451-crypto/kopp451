#!/usr/bin/env python
# -*- coding: utf-8 -*-

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings

warnings.filterwarnings('ignore')

# 한글 폰트 설정
plt.rcParams['font.family'] = 'malgun gothic'
plt.rcParams['axes.unicode_minus'] = False

class ROCGraphGenerator:
    def __init__(self, data_path, model_path):
        self.data_path = data_path
        self.model_path = model_path
        self.data = None
        self.training_data = None
        self.test_data = None
        self.models = {}
        self.scaler = None
        self.feature_columns = None
        
    def load_data(self):
        """데이터 로드"""
        print("[INFO] 데이터 로드 중...")
        with open(self.data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        print(f"[OK] {len(self.data)} 시즌 로드 완료")
        
    def prepare_data(self):
        """학습 및 테스트 데이터 준비"""
        print("[INFO] 데이터 준비 중...")
        
        training_records = []
        
        # 학습 데이터 (2017-2024)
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
        
        # 테스트 데이터 (2025)
        test_records = []
        year_str = '2025'
        if year_str in self.data:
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
        print(f"[OK] 학습: {len(self.training_data)}, 테스트: {len(self.test_data)}")
        
    def load_models(self):
        """모델 로드"""
        print("[INFO] 모델 로드 중...")
        
        advanced_path = Path(self.model_path) / 'advanced'
        
        self.rf_model = joblib.load(str(advanced_path / 'rf_model.pkl'))
        self.gb_model = joblib.load(str(advanced_path / 'gb_model.pkl'))
        self.et_model = joblib.load(str(advanced_path / 'et_model.pkl'))
        self.xgb_model = joblib.load(str(advanced_path / 'xgb_model.pkl'))
        self.lgbm_model = joblib.load(str(advanced_path / 'lgbm_model.pkl'))
        self.stacking_model = joblib.load(str(advanced_path / 'stacking_model.pkl'))
        self.scaler = joblib.load(str(advanced_path / 'scaler.pkl'))
        
        with open(str(advanced_path / 'metadata.json'), 'r', encoding='utf-8') as f:
            metadata = json.load(f)
            self.feature_columns = metadata['feature_columns']
        
        print("[OK] 모델 로드 완료")
        
    def predict_and_convert(self):
        """예측 및 이진 분류 변환 (Top 5 vs Bottom 5)"""
        print("[INFO] 예측 수행 중...")
        
        feature_cols = [col for col in self.training_data.columns 
                       if col not in ['연도', '팀', '순위']]
        
        X_train = self.training_data[feature_cols].values
        X_train_scaled = self.scaler.transform(X_train)
        y_train_binary = (self.training_data['순위'] <= 5).astype(int).values
        
        X_test = self.test_data[feature_cols].values
        X_test_scaled = self.scaler.transform(X_test)
        y_test_binary = (self.test_data['실제_순위'] <= 5).astype(int).values
        
        # 각 모델의 확률 예측 (상위권일 확률)
        rf_proba = self.rf_model.predict(X_train_scaled)
        gb_proba = self.gb_model.predict(X_train_scaled)
        et_proba = self.et_model.predict(X_train_scaled)
        xgb_proba = self.xgb_model.predict(X_train_scaled)
        lgbm_proba = self.lgbm_model.predict(X_train_scaled)
        stacking_proba = self.stacking_model.predict(X_train_scaled)
        
        # 순위를 확률로 변환 (순위가 낮을수록 높은 확률)
        rf_proba_binary = 1 - (rf_proba - 1) / 9  # 정규화
        gb_proba_binary = 1 - (gb_proba - 1) / 9
        et_proba_binary = 1 - (et_proba - 1) / 9
        xgb_proba_binary = 1 - (xgb_proba - 1) / 9
        lgbm_proba_binary = 1 - (lgbm_proba - 1) / 9
        stacking_proba_binary = 1 - (stacking_proba - 1) / 9
        
        # 테스트 예측
        rf_test_proba = self.rf_model.predict(X_test_scaled)
        gb_test_proba = self.gb_model.predict(X_test_scaled)
        et_test_proba = self.et_model.predict(X_test_scaled)
        xgb_test_proba = self.xgb_model.predict(X_test_scaled)
        lgbm_test_proba = self.lgbm_model.predict(X_test_scaled)
        stacking_test_proba = self.stacking_model.predict(X_test_scaled)
        
        rf_test_proba_binary = 1 - (rf_test_proba - 1) / 9
        gb_test_proba_binary = 1 - (gb_test_proba - 1) / 9
        et_test_proba_binary = 1 - (et_test_proba - 1) / 9
        xgb_test_proba_binary = 1 - (xgb_test_proba - 1) / 9
        lgbm_test_proba_binary = 1 - (lgbm_test_proba - 1) / 9
        stacking_test_proba_binary = 1 - (stacking_test_proba - 1) / 9
        
        return {
            'y_train_binary': y_train_binary,
            'y_test_binary': y_test_binary,
            'rf_train': rf_proba_binary,
            'gb_train': gb_proba_binary,
            'et_train': et_proba_binary,
            'xgb_train': xgb_proba_binary,
            'lgbm_train': lgbm_proba_binary,
            'stacking_train': stacking_proba_binary,
            'rf_test': rf_test_proba_binary,
            'gb_test': gb_test_proba_binary,
            'et_test': et_test_proba_binary,
            'xgb_test': xgb_test_proba_binary,
            'lgbm_test': lgbm_test_proba_binary,
            'stacking_test': stacking_test_proba_binary,
        }
    
    def create_roc_curves(self, predictions):
        """ROC 곡선 생성"""
        print("[INFO] ROC 곡선 생성 중...")
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle('KBO 순위 예측 모델 - ROC 곡선 (상위권 vs 하위권)', 
                     fontsize=16, fontweight='bold')
        
        models = [
            ('Random Forest', 'rf_train', 'rf_test', 0),
            ('Gradient Boosting', 'gb_train', 'gb_test', 1),
            ('Extra Trees', 'et_train', 'et_test', 2),
            ('XGBoost', 'xgb_train', 'xgb_test', 3),
            ('LightGBM', 'lgbm_train', 'lgbm_test', 4),
            ('Stacking Ensemble', 'stacking_train', 'stacking_test', 5),
        ]
        
        for model_name, train_key, test_key, idx in models:
            row = idx // 3
            col = idx % 3
            ax = axes[row, col]
            
            y_train = predictions['y_train_binary']
            y_test = predictions['y_test_binary']
            y_train_pred = predictions[train_key]
            y_test_pred = predictions[test_key]
            
            # ROC 곡선 계산
            fpr_train, tpr_train, _ = roc_curve(y_train, y_train_pred)
            roc_auc_train = auc(fpr_train, tpr_train)
            
            fpr_test, tpr_test, _ = roc_curve(y_test, y_test_pred)
            roc_auc_test = auc(fpr_test, tpr_test)
            
            # 그래프
            ax.plot(fpr_train, tpr_train, 'b-', label=f'Train (AUC={roc_auc_train:.3f})', linewidth=2)
            ax.plot(fpr_test, tpr_test, 'r-', label=f'Test (AUC={roc_auc_test:.3f})', linewidth=2)
            ax.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
            
            ax.set_xlabel('False Positive Rate', fontsize=10)
            ax.set_ylabel('True Positive Rate', fontsize=10)
            ax.set_title(model_name, fontweight='bold')
            ax.legend(loc='lower right', fontsize=9)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        output_path = Path(self.model_path) / 'advanced' / 'roc_curves_all_models.png'
        plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
        print(f"[OK] ROC 곡선 저장: {output_path}")
        plt.close()
    
    def create_comparison_chart(self, predictions):
        """모델 비교 차트 생성"""
        print("[INFO] 모델 비교 차트 생성 중...")
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('KBO 모델 성능 비교 (상위권 vs 하위권)', fontsize=16, fontweight='bold')
        
        y_test = predictions['y_test_binary']
        
        models_list = [
            ('RF', predictions['rf_test']),
            ('GB', predictions['gb_test']),
            ('ET', predictions['et_test']),
            ('XGB', predictions['xgb_test']),
            ('LGBM', predictions['lgbm_test']),
            ('Stacking', predictions['stacking_test']),
        ]
        
        # 1. ROC-AUC 비교
        ax = axes[0, 0]
        model_names = []
        auc_scores = []
        
        for name, pred in models_list:
            fpr, tpr, _ = roc_curve(y_test, pred)
            auc_score = auc(fpr, tpr)
            model_names.append(name)
            auc_scores.append(auc_score)
        
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8', '#FFD93D']
        bars = ax.bar(model_names, auc_scores, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('ROC-AUC Score', fontweight='bold')
        ax.set_title('ROC-AUC 비교', fontweight='bold')
        ax.set_ylim([0.3, 1.0])
        for bar, score in zip(bars, auc_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 2. 정확도 비교
        ax = axes[0, 1]
        accuracies = []
        for name, pred in models_list:
            pred_binary = (pred >= 0.5).astype(int)
            acc = accuracy_score(y_test, pred_binary)
            accuracies.append(acc)
        
        bars = ax.bar(model_names, accuracies, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('Accuracy', fontweight='bold')
        ax.set_title('정확도 비교 (임계값=0.5)', fontweight='bold')
        ax.set_ylim([0.0, 1.0])
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{acc:.1%}', ha='center', va='bottom', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        # 3. Precision vs Recall
        ax = axes[1, 0]
        precisions = []
        recalls = []
        for name, pred in models_list:
            pred_binary = (pred >= 0.5).astype(int)
            prec = precision_score(y_test, pred_binary, zero_division=0)
            rec = recall_score(y_test, pred_binary, zero_division=0)
            precisions.append(prec)
            recalls.append(rec)
        
        x_pos = np.arange(len(model_names))
        width = 0.35
        bars1 = ax.bar(x_pos - width/2, precisions, width, label='Precision', color='#45B7D1', edgecolor='black')
        bars2 = ax.bar(x_pos + width/2, recalls, width, label='Recall', color='#FFA07A', edgecolor='black')
        
        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title('Precision vs Recall', fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(model_names)
        ax.legend()
        ax.set_ylim([0.0, 1.0])
        ax.grid(True, alpha=0.3, axis='y')
        
        # 4. F1-Score 비교
        ax = axes[1, 1]
        f1_scores = []
        for name, pred in models_list:
            pred_binary = (pred >= 0.5).astype(int)
            f1 = f1_score(y_test, pred_binary, zero_division=0)
            f1_scores.append(f1)
        
        bars = ax.bar(model_names, f1_scores, color=colors, edgecolor='black', linewidth=1.5)
        ax.set_ylabel('F1-Score', fontweight='bold')
        ax.set_title('F1-Score 비교', fontweight='bold')
        ax.set_ylim([0.0, 1.0])
        for bar, f1 in zip(bars, f1_scores):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                   f'{f1:.3f}', ha='center', va='bottom', fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        output_path = Path(self.model_path) / 'advanced' / 'model_performance_comparison.png'
        plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
        print(f"[OK] 성능 비교 차트 저장: {output_path}")
        plt.close()
    
    def create_confusion_matrices(self, predictions):
        """혼동 행렬 시각화"""
        print("[INFO] 혼동 행렬 생성 중...")
        
        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        fig.suptitle('혼동 행렬 - 상위권(1) vs 하위권(0)', fontsize=16, fontweight='bold')
        
        y_test = predictions['y_test_binary']
        
        models = [
            ('RF', predictions['rf_test'], 0),
            ('GB', predictions['gb_test'], 1),
            ('ET', predictions['et_test'], 2),
            ('XGB', predictions['xgb_test'], 3),
            ('LGBM', predictions['lgbm_test'], 4),
            ('Stacking', predictions['stacking_test'], 5),
        ]
        
        for name, pred, idx in models:
            row = idx // 3
            col = idx % 3
            ax = axes[row, col]
            
            pred_binary = (pred >= 0.5).astype(int)
            cm = confusion_matrix(y_test, pred_binary)
            
            # 혼동 행렬 히트맵
            im = ax.imshow(cm, cmap='Blues', aspect='auto')
            
            # 숫자 표시
            for i in range(2):
                for j in range(2):
                    text = ax.text(j, i, cm[i, j], ha='center', va='center',
                                  color='white' if cm[i, j] > cm.max()/2 else 'black',
                                  fontsize=14, fontweight='bold')
            
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(['하위권', '상위권'])
            ax.set_yticklabels(['하위권', '상위권'])
            ax.set_ylabel('실제', fontweight='bold')
            ax.set_xlabel('예측', fontweight='bold')
            ax.set_title(f'{name}', fontweight='bold')
            
            # 정확도 표시
            acc = accuracy_score(y_test, pred_binary)
            ax.text(0.5, -0.2, f'정확도: {acc:.1%}', transform=ax.transAxes,
                   ha='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        output_path = Path(self.model_path) / 'advanced' / 'confusion_matrices.png'
        plt.savefig(str(output_path), dpi=300, bbox_inches='tight')
        print(f"[OK] 혼동 행렬 저장: {output_path}")
        plt.close()
    
    def run(self):
        """전체 파이프라인 실행"""
        print("=" * 80)
        print("KBO 모델 ROC 그래프 생성")
        print("=" * 80)
        
        self.load_data()
        self.prepare_data()
        self.load_models()
        predictions = self.predict_and_convert()
        
        self.create_roc_curves(predictions)
        self.create_comparison_chart(predictions)
        self.create_confusion_matrices(predictions)
        
        print("\n" + "=" * 80)
        print("ROC 그래프 생성 완료!")
        print("=" * 80)
        print("\n생성된 파일:")
        print("  1. roc_curves_all_models.png (6개 모델의 ROC 곡선)")
        print("  2. model_performance_comparison.png (성능 비교 차트)")
        print("  3. confusion_matrices.png (혼동 행렬)")


def main():
    data_path = r'C:\Users\bigone\Desktop\KBO\extracted_data\kbo_complete_data.json'
    model_path = r'C:\Users\bigone\Desktop\KBO\kbo_model'
    
    generator = ROCGraphGenerator(data_path, model_path)
    generator.run()


if __name__ == '__main__':
    main()
