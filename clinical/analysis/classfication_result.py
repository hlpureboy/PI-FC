import numpy as np
from glob import glob
import pandas as pd
import pickle
import os
import copy
from scipy import stats
from tabulate import tabulate
from sklearn.metrics import roc_auc_score, confusion_matrix,accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, balanced_accuracy_score

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from sklearn.metrics import roc_curve, auc

from sklearn.metrics import average_precision_score
import warnings


### define  result path
FC_result_path = '/data100/home/ghost/Project/downstream_scripts/FC_scripts/results'
Embeding_v1path = '/data100/home/ghost/Project/downstream_scripts/Deep_scritps/embedv1/results'
Embeding_v2path = '/data100/home/ghost/Project/downstream_scripts/Deep_scritps/embedv2/results'

embeding_v1_pretrain_dataset = ['hcp','hcpd','ukb','hbn','camcan','gsp','chcp','hcpep']
embeding_v2_pretrain_dataset =  ['hcp','hcpd','ukb','hbn','camcan','gsp','chcp','hcpep']

#####

###### load data function
def load_single_pickle(pkl_path):
    with open(pkl_path,'rb') as f:
        result_list = pickle.load(f)
    true_y = []
    proba_y = []
    subjects = []
    fold = []
    for i,result in enumerate(result_list):
        true_y.append(result['test_y'])
        #proba_y.append(result['predict_proba_test_y'])
        # print(len(result['predict_proba_test_y'].shape))
        if len(result['predict_proba_test_y'].shape) ==2:
            proba = result['predict_proba_test_y'][:,1]
        else:
            proba = result['predict_proba_test_y']
        proba = (proba-proba.min())/(proba.max()-proba.min())
        proba_y.append(proba)
        subjects.append(result['test_subjects'])
        fold.append([i for j in result['test_subjects']])
    df = pd.DataFrame()
    df['true_y'] = np.concatenate(true_y)
    df['proba_y'] = np.concatenate(proba_y)
    df['subjects'] = np.concatenate(subjects)
    df['fold'] = np.concatenate(fold)
    return df
def load_deep_pkl(pkl):
    df = load_single_pickle(pkl)
    dataset_name = pkl.split('/')[-4]
    df.rename(columns={'proba_y':f'{dataset_name}_proba_y'}, inplace=True)
    return df
def load_fc_pkl(pkl):
    df = load_single_pickle(pkl)
    df.rename(columns={'proba_y':f'fc_proba_y'}, inplace=True)
    return df

def merge_dataframes(dfs, on='subjects', how='inner'):
    if not dfs:
        return None
    result = dfs[0].copy()
    for i, df in enumerate(dfs[1:], 1):
        # 找出已存在的列
        existing_cols = [col for col in df.columns if col in result.columns and col != on]
        # 创建一个没有重复列的临时数据框
        temp_df = df.drop(columns=existing_cols)
        # 合并
        result = pd.merge(result, temp_df, on=on, how=how)
    
    return result

def collection_deep_results(testing_dataset_name,seeds=10,embeding_verison='v1',model_name='log'):
    ## default seeds 10 
    ## embeding version is v1 or v2
    ## model name is log or svm
    if  embeding_verison =='v1':
        deep_format_path = os.path.join(Embeding_v1path,'{pretrain_name}',testing_dataset_name,'seed_{seed}','{model_name}_result.pkl')
        pretrain_dataset_names = copy.deepcopy(embeding_v1_pretrain_dataset)            
    else:
        deep_format_path = os.path.join(Embeding_v2path,'{pretrain_name}',testing_dataset_name,'seed_{seed}','{model_name}_result.pkl')
        pretrain_dataset_names = copy.deepcopy(embeding_v2_pretrain_dataset)
    # avoid data leakage
    if testing_dataset_name == 'hcpep':
        pretrain_dataset_names.remove('hcpep')
    
    dfs = []
    for seed in range(seeds):
        single_seed_df = []
        for pretrain_name in pretrain_dataset_names:
            _df = load_deep_pkl(deep_format_path.format(pretrain_name=pretrain_name,seed=seed,model_name=model_name))
            single_seed_df.append(_df)
        single_seed_df = merge_dataframes(single_seed_df)
        single_seed_df['seed'] = seed
        dfs.append(single_seed_df)
    dfs =  pd.concat(dfs)

    fc_dfs = collection_fc_results(testing_dataset_name,seeds,model_name)
    fc_dfs.rename(columns={'proba_y':f'fc_proba_y'}, inplace=True)
    dfs = pd.merge(dfs, fc_dfs, on=['subjects', 'seed','true_y','fold'], how='inner')
    return dfs

def collection_fc_results(testing_dataset_name,seeds=10,model_name='log'):
    ## default seeds 10 
    ## embeding version is v1 or v2
    ## model name is log or svm
    format_path = os.path.join(FC_result_path,testing_dataset_name,'seed_{seed}','{model_name}_result.pkl')
    dfs = []
    for seed in range(seeds):
        single_seed_df = []
        _df = load_single_pickle(format_path.format(seed=seed,model_name=model_name))
        _df['seed'] = seed
        dfs.append(_df)
    return pd.concat(dfs)

def plot_combined_results(acc_dict, prob_dict, save_path=None):
    """
    
    参数:
    acc_dict: 包含不同模型准确率的字典，每个模型对应一个准确率列表（如交叉验证的结果）
              现在包含 'fc', 'hcp', 'stacking', 'random' 四个键
    prob_dict: 包含预测概率的字典，用于绘制ROC曲线
    save_path: 保存图形的路径，默认为None（不保存）
    """
    # 确保使用合适的字体
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica', 'Arial', 'DejaVu Sans'],
        'font.size': 8,
        'axes.titlesize': 10,
        'axes.labelsize': 9,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        
        # 线条设置
        'axes.linewidth': 0.5,
        'lines.linewidth': 1.0,
        'xtick.major.width': 0.5,
        'ytick.major.width': 0.5,
        'xtick.major.size': 3.0,
        'ytick.major.size': 3.0,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        
        # 图例设置
        'legend.fontsize': 7,
        'legend.frameon': False,
        'legend.handlelength': 1.5,
        'legend.handletextpad': 0.5,
        'legend.labelspacing': 0.3,
    })
    plt.rcParams['svg.fonttype'] = 'none'
    
    # 计算ROC曲线数据
    fpr, tpr, thresholds = roc_curve(prob_dict['true_y'], prob_dict['stacking'])
    fpr1, tpr1, thresholds1 = roc_curve(prob_dict['true_y'], prob_dict['fc'])
    fpr2, tpr2, thresholds2 = roc_curve(prob_dict['true_y'], prob_dict['hcp'])
    
    # 计算AUC值
    roc_auc = auc(fpr, tpr)
    roc_auc1 = auc(fpr1, tpr1)
    roc_auc2 = auc(fpr2, tpr2)
    
    # 计算准确率的平均值和标准差
    acc_fc_mean = np.mean(acc_dict['fc'])
    acc_pifc_hcp_mean = np.mean(acc_dict['hcp'])
    acc_pifc_stacking_mean = np.mean(acc_dict['stacking'])
    acc_random_mean = np.mean(acc_dict['random'])
    
    # 计算准确率的标准差
    acc_fc_std = np.std(acc_dict['fc'])
    acc_pifc_hcp_std = np.std(acc_dict['hcp'])
    acc_pifc_stacking_std = np.std(acc_dict['stacking'])
    acc_random_std = np.std(acc_dict['random'])
   
    print(f"Random accuracy: {acc_random_mean:.3f} ± {acc_random_std:.3f}")
    print(f"FC accuracy: {acc_fc_mean:.3f} ± {acc_fc_std:.3f}")
    print(f"PIFC+(hcp) accuracy: {acc_pifc_hcp_mean:.3f} ± {acc_pifc_hcp_std:.3f}")
    print(f"PIFC+(stacking) accuracy: {acc_pifc_stacking_mean:.3f} ± {acc_pifc_stacking_std:.3f}")
    
    # 创建图形 - 调整为宽比高更大的比例，符合Nature两栏布局
    fig = plt.figure(figsize=(8.5, 3.2))  # 增加宽度以容纳更多柱状图
    
    # 创建两个子图，调整比例使其更合适
    gs = plt.GridSpec(1, 2, width_ratios=[1.2, 1.0], wspace=0.3)
    ax1 = plt.subplot(gs[0])
    ax2 = plt.subplot(gs[1])
    
    # ---------- 左侧：准确率柱状图（带误差线） ----------
    models = ['Random', 'FC', 'PIFC+\n(hcp)', 'PIFC+\n(stacking)']
    accuracies = [acc_random_mean, acc_fc_mean, acc_pifc_hcp_mean, acc_pifc_stacking_mean]
    std_devs = [acc_random_std, acc_fc_std, acc_pifc_hcp_std, acc_pifc_stacking_std]
    
    # 优化颜色方案 - 使用Nature风格的颜色，随机模型用红色表示基线
    colors = ['#CCCCCC', '#8A8A8A', '#6BAED6', '#2171B5']  # 红色、灰色和两种深浅蓝色
    
    # 绘制带误差线的柱状图
    bars = ax1.bar(models, accuracies, color=colors, width=0.6, 
                  edgecolor='black', linewidth=0.5, yerr=std_devs,
                  error_kw={'ecolor': 'black', 'capsize': 3, 'elinewidth': 0.75, 'capthick': 0.75})
    
    # 添加精确的数值标签（均值±标准差）
    for i, (bar, accuracy, std) in enumerate(zip(bars, accuracies, std_devs)):
        # 添加均值标签
        ax1.text(bar.get_x() + bar.get_width()/2, 
                bar.get_height() + 0.02 + std, 
                f'{accuracy:.3f}', 
                ha='center', va='bottom', 
                fontsize=7, color='black')
    
    # 设置Y轴范围，确保与图像b保持一致，同时为误差线留出空间
    y_max = max([acc + std + 0.05 for acc, std in zip(accuracies, std_devs)])
    y_max = min(1.0, max(y_max, 0.9))  # 确保不超过1.0并且至少为0.9
    ax1.set_ylim(0, y_max)
    ax1.set_yticks(np.arange(0, 1.1, 0.2))
    
    # 添加轻微的网格线
    ax1.yaxis.grid(True, linestyle='-', linewidth=0.3, color='#E0E0E0', alpha=0.7)
    ax1.set_axisbelow(True)
    
    # 移除上边框和右边框
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_linewidth(0.5)
    ax1.spines['bottom'].set_linewidth(0.5)
    
    # 标签和标题
    ax1.set_ylabel('Accuracy', labelpad=5)
    ax1.set_title('Model Accuracy Comparison', pad=10, fontsize=10)
    
    # X轴标签水平放置
    plt.setp(ax1.get_xticklabels(), rotation=0, ha='center')
    
    # ---------- 右侧：ROC曲线 ----------
    ax2.plot(fpr, tpr, color='#2171B5', lw=1.25, 
            label=f'PIFC+(stacking) (AUC = {roc_auc:.3f})')
    ax2.plot(fpr2, tpr2, color='#6BAED6', lw=1.25, 
            label=f'PIFC+(hcp) (AUC = {roc_auc2:.3f})')
    ax2.plot(fpr1, tpr1, color='#8A8A8A', lw=1.25, 
            label=f'FC (AUC = {roc_auc1:.3f})')
    
    # 如果prob_dict中有random的预测概率，也绘制随机模型的ROC曲线
    if 'random' in prob_dict:
        fpr_random, tpr_random, _ = roc_curve(prob_dict['true_y'], prob_dict['random'])
        roc_auc_random = auc(fpr_random, tpr_random)
        ax2.plot(fpr_random, tpr_random, color='#D62728', lw=1.25, 
                label=f'Random (AUC = {roc_auc_random:.3f})')
    
    # 添加对角线参考线并标注
    ax2.plot([0, 1], [0, 1], color='#7E7E7E', lw=0.8, linestyle='--', 
            label=f'Random chance (AUC = 0.5)')
    
    # 添加轻微的网格
    ax2.grid(True, linestyle='-', linewidth=0.3, color='#E0E0E0', alpha=0.6)
    ax2.set_axisbelow(True)
    
    # 移除上边框和右边框
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.spines['left'].set_linewidth(0.5)
    ax2.spines['bottom'].set_linewidth(0.5)
    
    # 设置坐标轴范围和刻度
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.0])
    ax2.set_xticks(np.arange(0, 1.1, 0.2))
    ax2.set_yticks(np.arange(0, 1.1, 0.2))
    
    # 标签和标题
    ax2.set_xlabel('False positive rate', labelpad=5)
    ax2.set_ylabel('True positive rate', labelpad=5)
    ax2.set_title('ROC Curves', pad=10, fontsize=10)
    
    # 图例位置优化
    ax2.legend(loc='lower right', handletextpad=0.5, fontsize=7)
    
    # 添加子图标记 - Nature风格（左上角，无边框）
    ax1.text(-0.2, 1.05, 'a', transform=ax1.transAxes, 
            fontsize=10, fontweight='bold', va='top')
    ax2.text(-0.2, 1.05, 'b', transform=ax2.transAxes, 
            fontsize=10, fontweight='bold', va='top')
    
    # 紧凑布局，减少额外空白
    plt.tight_layout(pad=1.0)
    
    # 保存图形，支持多种格式
    if save_path:
        # PDF格式 - 矢量格式，适合出版
        plt.savefig(f'{save_path}.pdf', format='pdf', dpi=600, 
                   bbox_inches='tight')
        
        # TIFF格式 - Nature推荐的格式
        plt.savefig(f'{save_path}.tif', format='tiff', dpi=600, 
                   bbox_inches='tight', pil_kwargs={'compression': 'lzw'})
        
        # PNG格式 - 用于预览
        plt.savefig(f'{save_path}.png', format='png', dpi=600, 
                   bbox_inches='tight')
        plt.savefig(f'{save_path}.svg', format='svg', dpi=600, 
                   bbox_inches='tight')
        
        print(f"图形已保存至: {save_path}")
    
    # 返回信息字典包含均值和标准差
    results_dict = {
        'Random': {'mean': acc_random_mean, 'std': acc_random_std},
        'FC': {'mean': acc_fc_mean, 'std': acc_fc_std},
        'PIFC+(hcp)': {'mean': acc_pifc_hcp_mean, 'std': acc_pifc_hcp_std},
        'PIFC+(stacking)': {'mean': acc_pifc_stacking_mean, 'std': acc_pifc_stacking_std}
    }
    
    return fig, results_dict


def calculate_binary_metrics(true_y, prob_y, threshold=0.5):
    """
    计算二分类模型的各种评估指标
    
    参数:
    true_y: 真实标签 (0或1)
    prob_y: 预测概率 (可选，用于计算AUC和AP)
    threshold: 分类阈值 (默认0.5)
    
    返回:
    dict: 包含各种评估指标的字典
    """
    threshold = np.mean(true_y)
    pred_y = (prob_y >= threshold).astype(int)
    # 确保输入为numpy数组
    true_y = np.array(true_y)
    pred_y = np.array(pred_y)
    if prob_y is not None:
        prob_y = np.array(prob_y)
    
    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(true_y, pred_y).ravel()
    
    # 基本指标
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # F1分数
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # F2分数 (更重视召回率)
    f2_score = 5 * (precision * recall) / (4 * precision + recall) if (4 * precision + recall) > 0 else 0
    
    # 假正率 (FPR)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # 假负率 (FNR)
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    # 阳性预测值 (PPV) = Precision
    ppv = precision
    
    # 阴性预测值 (NPV)
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    
    # 平衡准确率
    balanced_accuracy = (recall + specificity) / 2
    
    # Matthews相关系数 (MCC)
    mcc_denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denominator if mcc_denominator > 0 else 0
    
    # 约登指数 (Youden's Index)
    youden_index = recall + specificity - 1
    
    # 构建结果字典
    metrics = {
        # 混淆矩阵元素
        'TP': int(tp),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn),
        
        # 基本性能指标
        'Accuracy': round(accuracy, 4),
        'Precision': round(precision, 4),
        'Recall': round(recall, 4),
        'Specificity': round(specificity, 4),
        'F1': round(f1_score, 4),
        'Balanced Accuracy': round(balanced_accuracy, 4),
    }
    
    # 如果提供了概率，计算AUC和AP
    if prob_y is not None:
        try:
            auc_score = roc_auc_score(true_y, prob_y)
            metrics['AUC'] = round(auc_score, 4)
        except ValueError as e:
            warnings.warn(f"无法计算AUC: {e}")
            metrics['AUC'] = None
        
        try:
            ap_score = average_precision_score(true_y, prob_y)
            metrics['AP'] = round(ap_score, 4)
        except ValueError as e:
            warnings.warn(f"无法计算AP: {e}")
            metrics['AP'] = None
    
    return metrics
def mean_proba_c(df):
    """中位数策略"""
    proba_cols = [col for col in df.columns if col.endswith('proba_y')]
    proba_matrix = np.vstack([df[col].values for col in proba_cols])
    df['mean_proba_y'] = np.mean(proba_matrix, axis=0)
    return df
    
def result_auc(dataset_name,model_name):
    deepv2_df = collection_deep_results(dataset_name, 10, 'v2', model_name)
    deepv2_df_d = mean_proba_c(deepv2_df.copy())
    fc_df = collection_fc_results(dataset_name, 10, model_name)
    print('fc',roc_auc_score(fc_df['true_y'], fc_df['proba_y']))

    print('v2',roc_auc_score(deepv2_df_d['true_y'], deepv2_df_d['mean_proba_y']))
    print('v2hcp',roc_auc_score(deepv2_df_d['true_y'], deepv2_df_d['hcp_proba_y']))
    return {
        'true_y': deepv2_df_d['true_y'],
        'stacking': deepv2_df_d['mean_proba_y'],
        'fc': fc_df['proba_y'],
        'hcp': deepv2_df_d['hcp_proba_y']
    }


import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.sandbox.stats.multicomp import multipletests
from tabulate import tabulate
import os

def compare_auc_performance_wilcoxon(auc_fc, auc_hcp, auc_stacking, alpha=0.05, correct_all_three=True):
    """
    Compare AUC performance of three methods (Traditional FC, PIFC+(hcp), PIFC+(stacking))
    using Wilcoxon signed-rank test for paired samples with Holm-Bonferroni correction.
    
    Parameters:
        auc_fc (list or np.array): AUC values for traditional FC method
        auc_hcp (list or np.array): AUC values for PIFC+(hcp) method  
        auc_stacking (list or np.array): AUC values for PIFC+(stacking) method
        alpha (float): Desired family-wise error rate (FWER). Default 0.05.
        correct_all_three (bool): 
            True (default): Apply Holm-Bonferroni correction to all three comparisons
            False: Only correct Stacking vs FC and Stacking vs HCP comparisons
    
    Returns:
        tuple: (summary_df, comparison_df)
               summary_df: Descriptive statistics table
               comparison_df: Comparison results table
    """
    if not (len(auc_fc) == len(auc_hcp) == len(auc_stacking)):
        raise ValueError("All AUC lists must have the same length (number of repetitions).")
    if len(auc_fc) < 1: 
        raise ValueError("At least one AUC value is required for each method.")

    auc_fc = np.array(auc_fc)
    auc_hcp = np.array(auc_hcp)
    auc_stacking = np.array(auc_stacking)

    # ==========================================================================
    # 1. Create descriptive statistics table
    # ==========================================================================
    summary_data = {
        'Method': ['Traditional FC', 'PIFC+(hcp)', 'PIFC+(stacking)'],
        'Sample Size': [len(auc_fc), len(auc_hcp), len(auc_stacking)],
        'Mean': [np.mean(auc_fc), np.mean(auc_hcp), np.mean(auc_stacking)],
        'Std Dev': [np.std(auc_fc, ddof=1), np.std(auc_hcp, ddof=1), np.std(auc_stacking, ddof=1)],
        'Min': [np.min(auc_fc), np.min(auc_hcp), np.min(auc_stacking)],
        'Max': [np.max(auc_fc), np.max(auc_hcp), np.max(auc_stacking)]
    }
    
    summary_df = pd.DataFrame(summary_data)
    
    # Format numerical display
    for col in ['Mean', 'Std Dev', 'Min', 'Max']:
        summary_df[col] = summary_df[col].apply(lambda x: f"{x:.4f}")
    
    # ==========================================================================
    # 2. Perform paired comparisons
    # ==========================================================================
    comparisons_config = [
        {
            'name': 'stacking_vs_fc',  
            'method1_vals': auc_stacking, 
            'method2_vals': auc_fc,  
            'method1_name': 'PIFC+(stacking)',
            'method2_name': 'Traditional FC',
            'desc': 'PIFC+(stacking) vs. Traditional FC'
        },
        {
            'name': 'stacking_vs_hcp', 
            'method1_vals': auc_stacking, 
            'method2_vals': auc_hcp, 
            'method1_name': 'PIFC+(stacking)',
            'method2_name': 'PIFC+(hcp)',
            'desc': 'PIFC+(stacking) vs. PIFC+(hcp)'
        },
        {
            'name': 'hcp_vs_fc',       
            'method1_vals': auc_hcp,      
            'method2_vals': auc_fc,  
            'method1_name': 'PIFC+(hcp)',
            'method2_name': 'Traditional FC',
            'desc': 'PIFC+(hcp) vs. Traditional FC'
        }
    ]

    # Store comparison results
    comparison_results = []
    pvals_raw_for_correction = []
    names_for_correction = []

    for comp_info in comparisons_config:
        name = comp_info['name']
        method1 = comp_info['method1_vals']
        method2 = comp_info['method2_vals']
        method1_name = comp_info['method1_name']
        method2_name = comp_info['method2_name']
        description = comp_info['desc']
        
        differences = method1 - method2
        mean_diff = np.mean(differences)
        
        # Initialize results
        result_row = {
            'Comparison': description,
            'Method 1': method1_name,
            'Method 2': method2_name,
            'Mean Difference': f"{mean_diff:.4f}",
            'W Statistic': 'N/A',
            'Raw p-value': '1.0000',
            'Corrected p-value': 'N/A',
            'Significant': 'No',
            'Notes': ''
        }
        
        # Perform Wilcoxon test
        if np.any(differences != 0) and len(differences[differences != 0]) > 0:
            try:
                # Test if method1 is significantly better than method2
                w_stat, p_raw = stats.wilcoxon(differences, alternative='greater', zero_method='wilcox')
                result_row['W Statistic'] = f"{w_stat:.4f}"
                result_row['Raw p-value'] = f"{p_raw:.4f}"
                
                # Add to correction list
                if correct_all_three:
                    pvals_raw_for_correction.append(p_raw)
                    names_for_correction.append(len(comparison_results))
                elif name in ['stacking_vs_fc', 'stacking_vs_hcp']:
                    pvals_raw_for_correction.append(p_raw)
                    names_for_correction.append(len(comparison_results))
                    
            except ValueError as e:
                result_row['Notes'] = f"Test error: {str(e)}"
        elif np.all(differences == 0):
            result_row['Notes'] = "All differences are zero"
        else:
            result_row['Notes'] = "No valid differences"
            
        # Check sample size
        if len(differences) < 6:
            if result_row['Notes']:
                result_row['Notes'] += '; '
            result_row['Notes'] += f"Small sample size (n={len(differences)})"
            
        comparison_results.append(result_row)

    # ==========================================================================
    # 3. Apply multiple comparison correction
    # ==========================================================================
    if pvals_raw_for_correction:
        reject, pvals_corrected, _, _ = multipletests(pvals_raw_for_correction, alpha=alpha, method='holm')
        
        # Update corrected results
        for i, row_idx in enumerate(names_for_correction):
            comparison_results[row_idx]['Corrected p-value'] = f"{pvals_corrected[i]:.4f}"
            comparison_results[row_idx]['Significant'] = 'Yes' if reject[i] else 'No'
    
    # Create comparison results table
    comparison_df = pd.DataFrame(comparison_results)
    
    return summary_df, comparison_df


def analyze_dataset_performance(dataset_name, model='log', metric='AUC', correct_all_three=False, save_results=True):
    """
    Analyze performance for a specific dataset and save results.
    
    Parameters:
        dataset_name (str): Name of the dataset
        model (str): Model type (default 'log')
        metric (str): Metric to analyze ('AUC' or 'Balanced Accuracy')
        correct_all_three (bool): Whether to correct all three comparisons
        save_results (bool): Whether to save results to files
    
    Returns:
        tuple: (summary_df, comparison_df)
    """
    print(f"\n{'='*60}")
    print(f"Analyzing {dataset_name.upper()} dataset - {metric}")
    print(f"{'='*60}")
    
    # Load data (assuming result_csv function exists)
    try:
        df = result_csv(dataset_name, model)
        
        # Create main results table
        result_df, latex_code = create_nature_table(df)
        result_df = result_df.sort_values('Type')
        result_df2 = result_csv_total_auc(dataset_name, model)
        result_df = result_df.merge(result_df2, on=['Model', 'Type'], how='left')
        
        # Save main results
        if save_results:
            os.makedirs('./table', exist_ok=True)
            result_df.to_excel(f'./table/{dataset_name}_{model}_results.xlsx', index=False)
            print(f"Main results saved to: ./table/{dataset_name}_{model}_results.xlsx")
        
    except Exception as e:
        print(f"Error loading data: {e}")
        return None, None
    
    # Extract AUC/Balanced Accuracy values for comparison
    try:
        auc_fc = df[(df.kind=='origin') & (df.fc=='FC')][metric].values
        auc_hcp = df[(df.kind=='hcp') & (df.fc=='PI-FC+')][metric].values
        auc_stacking = df[(df.kind=='stacking') & (df.fc=='PI-FC+')][metric].values
        
        # Perform statistical comparison
        summary_df, comparison_df = compare_auc_performance_wilcoxon(
            auc_fc, auc_hcp, auc_stacking, 
            correct_all_three=correct_all_three
        )
        
        # Display results
        print(f"\nDescriptive Statistics for {metric}:")
        print(tabulate(summary_df, headers='keys', tablefmt='pipe', showindex=False))
        
        print(f"\nStatistical Comparison Results for {metric}:")
        print(tabulate(comparison_df, headers='keys', tablefmt='pipe', showindex=False))
        
        # Save comparison results
        if save_results:
            summary_df.to_excel(f'./table/{dataset_name}_{model}_{metric.replace(" ", "_")}_summary.xlsx', index=False)
            comparison_df.to_excel(f'./table/{dataset_name}_{model}_{metric.replace(" ", "_")}_comparison.xlsx', index=False)
            print(f"Comparison results saved to: ./table/{dataset_name}_{model}_{metric.replace(' ', '_')}_*.xlsx")
        
        return summary_df, comparison_df
        
    except Exception as e:
        print(f"Error in statistical analysis: {e}")
        return None, None



 


if __name__ =='__main__':
    dataset_name = 'hcpep'
    model = 'log'
    metric = 'Balanced Accuracy'
    df_log = result_csv(dataset_name,model)

    acc_dict = {
        'random':df_log[df_log.fc=='Random'][metric].values,
        "fc":df_log[df_log.fc=='FC'][metric].values,
        'hcp': df_log[(df_log.fc=='PI-FC+')&(df_log.kind=='hcp')][metric].values,
        'stacking': df_log[(df_log.fc=='PI-FC+')&(df_log.kind=='stacking')][metric].values,
    }
    auc_dict = result_auc(dataset_name,model)
    plot_combined_results(acc_dict,auc_dict,f'./clinical/{dataset_name}')


    # List of datasets to analyze
    datasets = ['srpbs', 'gad', 'hcpep', 'abide']
    model = 'log'
    # Create output directory
    os.makedirs('./table', exist_ok=True)

    # Store all results for summary
    all_results = {}

    for dataset in datasets:
        print(f"\n{'#'*80}")
        print(f"Processing dataset: {dataset.upper()}")
        print(f"{'#'*80}")
        
        # Analyze AUC
        summary_auc, comparison_auc = analyze_dataset_performance(
            dataset, model=model, metric='AUC', correct_all_three=False
        )
        
        # Analyze Balanced Accuracy
        summary_ba, comparison_ba = analyze_dataset_performance(
            dataset, model=model, metric='Balanced Accuracy', correct_all_three=False
        )
        
        # Store results
        all_results[dataset] = {
            'AUC': {'summary': summary_auc, 'comparison': comparison_auc},
            'Balanced_Accuracy': {'summary': summary_ba, 'comparison': comparison_ba}
        }
    
    