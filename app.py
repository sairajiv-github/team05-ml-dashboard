"""
Team 05 - Assignment 2: Interactive Streamlit Dashboard
Automated ML Pipeline for Clinical Prediction under Temporal Shift
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Team 05 ML Pipeline Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# LOAD DATA & MODELS
# ==============================================================================
@st.cache_resource
def load_data():
    merged_data = pd.read_csv('data/merged_data.csv')
    
    with open('models/all_performance.pkl', 'rb') as f:
        all_performance = pickle.load(f)
    
    with open('models/continual_learning_results.pkl', 'rb') as f:
        continual_results = pickle.load(f)
    
    with open('models/feature_cols.pkl', 'rb') as f:
        feature_cols = pickle.load(f)
    
    return merged_data, all_performance, continual_results, feature_cols

merged_data, all_performance, continual_results, feature_cols = load_data()

# ==============================================================================
# HEADER
# ==============================================================================
st.markdown("---")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.title("🏥 Automated ML Pipeline for Clinical Prediction")
    st.markdown("#### Under Temporal Shift in EHR Data")
st.markdown("---")

# Team info
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(f"**👥 Team:** Team 05")
with col2:
    st.markdown(f"**📊 Dataset:** Multi-table Clinical EHR")
with col3:
    st.markdown(f"**🎯 Task:** Chronic Condition Prediction")

# ==============================================================================
# SIDEBAR
# ==============================================================================
st.sidebar.title("📋 Navigation")
page = st.sidebar.radio(
    "Select Section:",
    ["📊 Data Overview", "🤖 Model Performance", "📈 ROC Curves", 
     "🔍 Confusion Matrices", "🔄 Continual Learning", "⭐ Feature Importance"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Key Insights")
d1_count = (merged_data['dataset_temporal'] == 1).sum()
d2_count = (merged_data['dataset_temporal'] == 2).sum()
st.sidebar.metric("Dataset 1 (Historical)", f"{d1_count:,} patients")
st.sidebar.metric("Dataset 2 (Current)", f"{d2_count:,} patients")
st.sidebar.metric("Total Features", len(feature_cols))
st.sidebar.metric("Target Class", "Chronic Condition (Yes/No)")

# ==============================================================================
# PAGE 1: DATA OVERVIEW
# ==============================================================================
if page == "📊 Data Overview":
    st.header("📊 Data Overview & Exploratory Analysis")
    st.markdown("Comparison of Dataset 1 (Historical) vs Dataset 2 (Current) distributions")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Dataset Sizes")
        d1 = merged_data[merged_data['dataset_temporal'] == 1]
        d2 = merged_data[merged_data['dataset_temporal'] == 2]
        
        fig, ax = plt.subplots(figsize=(6, 4))
        sizes = [len(d1), len(d2)]
        labels = ['Dataset 1\n(Historical)', 'Dataset 2\n(Current)']
        colors = ['#3498db', '#e74c3c']
        ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
        ax.set_title('Patient Distribution', fontsize=12, fontweight='bold')
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader("Class Distribution")
        fig, ax = plt.subplots(figsize=(6, 4))
        d1_class = d1['has_chronic_condition'].value_counts()
        d2_class = d2['has_chronic_condition'].value_counts()
        x = np.arange(2)
        width = 0.35
        ax.bar(x - width/2, [d1_class.get(0, 0), d1_class.get(1, 0)], width, label='Dataset 1', alpha=0.8, color='#3498db')
        ax.bar(x + width/2, [d2_class.get(0, 0), d2_class.get(1, 0)], width, label='Dataset 2', alpha=0.8, color='#e74c3c')
        ax.set_ylabel('Count')
        ax.set_title('Chronic Condition Distribution', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(['No Condition', 'Has Condition'])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig, use_container_width=True)
    
    # EDA Visualization
    st.subheader("Feature Distributions")
    try:
        eda_img = plt.imread('assets/eda_comparison.png')
        st.image(eda_img, caption='EDA Comparison: Dataset 1 vs Dataset 2', use_column_width=True)
    except:
        st.warning("EDA comparison image not found")
    
    # Statistics Table
    st.subheader("Distributional Statistics")
    stats_data = []
    for col in ['age', 'INCOME', 'obs_mean', 'obs_max', 'encounter_count', 'GENDER']:
        if col in merged_data.columns:
            d1_mean = d1[col].mean()
            d2_mean = d2[col].mean()
            d1_std = d1[col].std()
            d2_std = d2[col].std()
            stats_data.append({
                'Feature': col,
                'D1 Mean': f"{d1_mean:.2f}",
                'D1 Std': f"{d1_std:.2f}",
                'D2 Mean': f"{d2_mean:.2f}",
                'D2 Std': f"{d2_std:.2f}",
                'Drift %': f"{abs(d1_mean - d2_mean)/abs(d1_mean)*100:.1f}%" if d1_mean != 0 else "N/A"
            })
    
    st.dataframe(pd.DataFrame(stats_data), use_container_width=True)
    st.markdown("**⚠️ Data Drift Detected:** Significant distributional differences between Dataset 1 and 2 indicate temporal shift")

# ==============================================================================
# PAGE 2: MODEL PERFORMANCE
# ==============================================================================
elif page == "🤖 Model Performance":
    st.header("🤖 Model Performance Comparison")
    st.markdown("Cross-dataset evaluation: Train on Dataset 1, Test on Dataset 1 & 2")
    
    model_names = list(all_performance.keys())
    
    # Create performance comparison plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Model Performance: Dataset 1 Train → Evaluate on D1 & D2', fontsize=14, fontweight='bold')
    
    # Accuracy
    ax = axes[0, 0]
    d1_accs = [all_performance[m]['D1_test']['accuracy'] for m in model_names]
    d2_accs = [all_performance[m]['D2_test']['accuracy'] for m in model_names]
    x = np.arange(len(model_names))
    width = 0.35
    ax.bar(x - width/2, d1_accs, width, label='Dataset 1 Test', alpha=0.8, color='#3498db')
    ax.bar(x + width/2, d2_accs, width, label='Dataset 2 Test', alpha=0.8, color='#e74c3c')
    ax.set_ylabel('Accuracy')
    ax.set_title('Accuracy Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0.9, 1.0])
    
    # F1-Score
    ax = axes[0, 1]
    d1_f1s = [all_performance[m]['D1_test']['f1'] for m in model_names]
    d2_f1s = [all_performance[m]['D2_test']['f1'] for m in model_names]
    ax.bar(x - width/2, d1_f1s, width, label='Dataset 1 Test', alpha=0.8, color='#3498db')
    ax.bar(x + width/2, d2_f1s, width, label='Dataset 2 Test', alpha=0.8, color='#e74c3c')
    ax.set_ylabel('F1-Score')
    ax.set_title('F1-Score Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # AUC
    ax = axes[1, 0]
    d1_aucs = [all_performance[m]['D1_test']['auc'] for m in model_names]
    d2_aucs = [all_performance[m]['D2_test']['auc'] for m in model_names]
    ax.bar(x - width/2, d1_aucs, width, label='Dataset 1 Test', alpha=0.8, color='#3498db')
    ax.bar(x + width/2, d2_aucs, width, label='Dataset 2 Test', alpha=0.8, color='#e74c3c')
    ax.set_ylabel('AUC-ROC')
    ax.set_title('AUC-ROC Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Precision-Recall
    ax = axes[1, 1]
    d1_prec = [all_performance[m]['D1_test']['precision'] for m in model_names]
    d1_rec = [all_performance[m]['D1_test']['recall'] for m in model_names]
    d2_prec = [all_performance[m]['D2_test']['precision'] for m in model_names]
    d2_rec = [all_performance[m]['D2_test']['recall'] for m in model_names]
    ax.scatter(d1_rec, d1_prec, s=100, alpha=0.7, label='Dataset 1', color='#3498db')
    ax.scatter(d2_rec, d2_prec, s=100, alpha=0.7, label='Dataset 2', color='#e74c3c')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Trade-off')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    
    # Performance Table
    st.subheader("Detailed Metrics")
    perf_table = []
    for model_name in model_names:
        d1_m = all_performance[model_name]['D1_test']
        d2_m = all_performance[model_name]['D2_test']
        acc_drop = (d1_m['accuracy'] - d2_m['accuracy']) / d1_m['accuracy'] * 100
        
        perf_table.append({
            'Model': model_name,
            'D1 Accuracy': f"{d1_m['accuracy']:.4f}",
            'D2 Accuracy': f"{d2_m['accuracy']:.4f}",
            'Acc Drop %': f"{acc_drop:.2f}%",
            'D1 AUC': f"{d1_m['auc']:.4f}",
            'D2 AUC': f"{d2_m['auc']:.4f}"
        })
    
    st.dataframe(pd.DataFrame(perf_table), use_container_width=True)

# ==============================================================================
# PAGE 3: ROC CURVES
# ==============================================================================
elif page == "📈 ROC Curves":
    st.header("📈 ROC Curves Analysis")
    st.markdown("Receiver Operating Characteristic curves for all models on both test sets")
    
    col1, col2 = st.columns(2)
    X_d1_test = pd.read_csv('data/X_d1_test.csv')
    y_d1_test = pd.read_csv('data/y_d1_test.csv')['target'].values
    X_d2_test = pd.read_csv('data/X_d2_test.csv')
    y_d2_test = pd.read_csv('data/y_d2_test.csv')['target'].values
    
    with col1:
        st.subheader("Dataset 1 Test (Training Domain)")
        fig, ax = plt.subplots(figsize=(7, 6))
        for model_name in list(all_performance.keys()):
            y_proba = all_performance[model_name]['D1_test']['y_proba']
            fpr, tpr, _ = roc_curve(y_d1_test, y_proba)
            auc_score = all_performance[model_name]['D1_test']['auc']
            ax.plot(fpr, tpr, label=f'{model_name} (AUC={auc_score:.3f})', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(alpha=0.3)
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader("Dataset 2 Test (Temporal Shift)")
        fig, ax = plt.subplots(figsize=(7, 6))
        for model_name in list(all_performance.keys()):
            y_proba = all_performance[model_name]['D2_test']['y_proba']
            fpr, tpr, _ = roc_curve(y_d2_test, y_proba)
            auc_score = all_performance[model_name]['D2_test']['auc']
            ax.plot(fpr, tpr, label=f'{model_name} (AUC={auc_score:.3f})', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.3, label='Random')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title('ROC Curves')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(alpha=0.3)
        st.pyplot(fig, use_container_width=True)

# ==============================================================================
# PAGE 4: CONFUSION MATRICES
# ==============================================================================
elif page == "🔍 Confusion Matrices":
    st.header("🔍 Confusion Matrices")
    st.markdown("Per-model confusion matrices on both test sets")
    
    model_names = list(all_performance.keys())
    selected_model = st.selectbox("Select Model:", model_names)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader(f"Dataset 1 Test")
        cm_d1 = all_performance[selected_model]['D1_test']['confusion_matrix']
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm_d1, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False, 
                    xticklabels=['No Condition', 'Has Condition'],
                    yticklabels=['No Condition', 'Has Condition'])
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader(f"Dataset 2 Test")
        cm_d2 = all_performance[selected_model]['D2_test']['confusion_matrix']
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(cm_d2, annot=True, fmt='d', cmap='Oranges', ax=ax, cbar=False,
                    xticklabels=['No Condition', 'Has Condition'],
                    yticklabels=['No Condition', 'Has Condition'])
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        st.pyplot(fig, use_container_width=True)

# ==============================================================================
# PAGE 5: CONTINUAL LEARNING
# ==============================================================================
elif page == "🔄 Continual Learning":
    st.header("🔄 Continual Learning Results")
    st.markdown("Fine-tuning best model on Dataset 2 training data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Baseline vs. Continual Learning")
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        baseline_vals = [continual_results['baseline_d2_metrics'][m] for m in metrics]
        continual_vals = [continual_results['continual_metrics'][m] for m in metrics]
        
        fig, ax = plt.subplots(figsize=(8, 5))
        x = np.arange(len(metrics))
        width = 0.35
        ax.bar(x - width/2, baseline_vals, width, label='Baseline', alpha=0.8, color='#3498db')
        ax.bar(x + width/2, continual_vals, width, label='After Fine-tuning', alpha=0.8, color='#27ae60')
        ax.set_ylabel('Score')
        ax.set_title('Continual Learning on Dataset 2 Test')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1])
        st.pyplot(fig, use_container_width=True)
    
    with col2:
        st.subheader("Metric Improvements")
        improvements = continual_results['improvements']
        
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#27ae60' if v > 0 else '#e74c3c' for v in improvements.values()]
        bars = ax.barh(list(improvements.keys()), list(improvements.values()), color=colors, alpha=0.8)
        ax.set_xlabel('Improvement (%)')
        ax.set_title('Metric Improvements from Fine-tuning')
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, (k, v) in enumerate(improvements.items()):
            ax.text(v + (0.2 if v > 0 else -0.2), i, f'{v:+.2f}%', ha='left' if v > 0 else 'right', va='center')
        
        st.pyplot(fig, use_container_width=True)
    
    st.subheader("Summary")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Base Model", continual_results['model_name'])
    with col2:
        avg_improvement = np.mean(list(improvements.values()))
        st.metric("Avg Improvement", f"{avg_improvement:+.2f}%")
    with col3:
        st.metric("Best Metric", f"AUC: {improvements['auc']:+.2f}%")

# ==============================================================================
# PAGE 6: FEATURE IMPORTANCE
# ==============================================================================
elif page == "⭐ Feature Importance":
    st.header("⭐ Feature Analysis")
    st.markdown("Feature statistics and importance across datasets")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Feature Statistics by Dataset")
        feature_stats = []
        d1 = merged_data[merged_data['dataset_temporal'] == 1]
        d2 = merged_data[merged_data['dataset_temporal'] == 2]
        
        for feat in feature_cols:
            if feat in merged_data.columns:
                d1_mean = d1[feat].mean()
                d2_mean = d2[feat].mean()
                feature_stats.append({
                    'Feature': feat,
                    'D1 Mean': f"{d1_mean:.3f}",
                    'D2 Mean': f"{d2_mean:.3f}",
                    'Difference': f"{abs(d1_mean - d2_mean):.3f}"
                })
        
        st.dataframe(pd.DataFrame(feature_stats), use_container_width=True)
    
    with col2:
        st.subheader("Feature Variance by Dataset")
        
        fig, ax = plt.subplots(figsize=(8, 6))
        feature_variance = []
        for feat in feature_cols[:10]:  # Top 10 features for clarity
            if feat in merged_data.columns:
                d1_var = d1[feat].var()
                d2_var = d2[feat].var()
                feature_variance.append({'Feature': feat, 'D1': d1_var, 'D2': d2_var})
        
        if feature_variance:
            fv_df = pd.DataFrame(feature_variance)
            x = np.arange(len(fv_df))
            width = 0.35
            ax.bar(x - width/2, fv_df['D1'], width, label='Dataset 1', alpha=0.8, color='#3498db')
            ax.bar(x + width/2, fv_df['D2'], width, label='Dataset 2', alpha=0.8, color='#e74c3c')
            ax.set_xlabel('Features')
            ax.set_ylabel('Variance')
            ax.set_title('Feature Variance Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(fv_df['Feature'], rotation=45, ha='right')
            ax.legend()
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig, use_container_width=True)

# ==============================================================================
# FOOTER
# ==============================================================================
st.markdown("---")
st.markdown("""
### 📋 Summary
**Team 05 - Automated ML Pipeline for Clinical Prediction under Temporal Shift**
- ✅ Data Processing: Multi-table EHR data merged and preprocessed
- ✅ Temporal Analysis: Dataset 1 (Historical) vs Dataset 2 (Current) with detected data drift
- ✅ Model Training: Decision Trees, SVMs, Neural Networks trained on Dataset 1
- ✅ Cross-Dataset Evaluation: Models tested on both D1 and D2 to assess temporal shift impact
- ✅ Continual Learning: Fine-tuning applied to adapt to Dataset 2 distribution
- ✅ Interactive Dashboard: All insights visualized and made accessible
""")

st.markdown("**Course:** BITS F464 Machine Learning | **Assignment:** 2 | **Semester:** 2025-2026")
