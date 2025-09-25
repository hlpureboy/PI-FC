import numpy as np
import pandas as pd 
import os
import h5py
from scipy.io import matlab
import glob

# ============================================================================
# 配置和变量定义
# ============================================================================

# 文件路径配置
CSV_DATA_PATH = '/data100/home/ghost/HCP_result/Short/FC/krr/hcp.csv'
YEOLAB_PATH = '/localdata/user_data/ghost/CBIG'
MATLAB_SCRIPT_PATH = '/data100/home/ghost/HCP_result/Short/Kmeans/FC/script'
PRED_FILE_PATH = '/data100/home/ghost/HCP_result/Short/Kmeans/FC/script/predy'

# 处理参数配置
DEFAULT_RNG = 100
H5_DATA_PATTERN = '/data100/home/ghost/HCP_result/Short/arousal_levels/FC/data/*.h5'
OUTPUT_BASE_PATH = '/data100/home/ghost/HCP_result/Short/arousal_levels/FC/result'

# ============================================================================
# 功能函数定义
# ============================================================================

def prepare_fc(h5_path):
    """
    从H5文件中读取功能连接数据和被试信息
    
    Args:
        h5_path: H5文件路径
        
    Returns:
        fcs: 功能连接数据数组
        subjects: 被试ID列表
    """
    with h5py.File(h5_path, 'r') as f:
        fcs = []
        subjects = []
        
        for key in f.keys():
            fcs.append(f[key][:])
            subjects.append(key)
    
    return np.array(fcs), subjects


def prepare_csv(subjects):
    """
    准备CSV数据，筛选指定被试并添加家庭ID
    
    Args:
        subjects: 被试ID列表
        
    Returns:
        df: 处理后的DataFrame
    """
    # 读取原始CSV数据
    df = pd.read_csv(CSV_DATA_PATH)
    df['Subject'] = df['Subject'].astype(str)
    
    # 根据被试列表筛选数据
    subject_df = pd.DataFrame({'Subject': subjects})
    df = pd.merge(subject_df, df, on='Subject', how='inner')
    
    # 创建家庭ID
    df['Family_ID'] = df['Mother_ID_x'] + df['Father_ID_x']
    
    return df


def prepare_task_data(h5_path, output_path, rng, pred_name):
    """
    为单个任务准备数据并运行KRR分析
    
    Args:
        h5_path: H5文件路径
        output_path: 输出基础路径
        rng: 随机种子数量
        pred_name: 预测变量名称
    """
    print(f"正在处理: {os.path.basename(h5_path)} - {pred_name}")
    
    # 准备功能连接数据和被试信息
    features, subjects = prepare_fc(h5_path)
    
    # 获取任务名称
    task_name = h5_path.split('/')[-1].split('.')[0]
    
    # 准备CSV数据
    df = prepare_csv(subjects)
    
    # 创建任务特定的输出目录
    task_save_path = os.path.join(output_path, task_name)
    if not os.path.exists(task_save_path):
        os.makedirs(task_save_path)
    
    # 保存特征矩阵
    feature_file = os.path.join(task_save_path, 'features.mat')
    matlab.savemat(feature_file, {'feature_mat': features})
    
    # 保存CSV数据
    csv_file = os.path.join(task_save_path, 'hcp.csv')
    df.to_csv(csv_file, index=False)
    
    # 保存被试列表
    subject_file = os.path.join(task_save_path, 'subjects.txt')
    with open(subject_file, 'w') as f:
        f.write('\n'.join(subjects))
    
    # 构建并执行MATLAB命令
    run_krr_analysis(task_save_path, subject_file, csv_file, feature_file, rng, pred_name)


def run_krr_analysis(task_save_path, subject_file, csv_file, feature_file, rng, pred_name):
    """
    运行KRR分析的MATLAB命令
    
    Args:
        task_save_path: 任务输出路径
        subject_file: 被试文件路径
        csv_file: CSV文件路径
        feature_file: 特征文件路径
        rng: 随机种子数量
        pred_name: 预测变量名称
    """
    # 构建MATLAB命令
    matlab_cmd = f'matlab -nodisplay -nodesktop -r "addpath(\'{MATLAB_SCRIPT_PATH}\'); '
    
    function_call = 'hcp_krr_cov(\'{CBIG_CODE_DIR}\', \'{subject_list}\', \'{phe_csv}\', ' \
                   '\'{feature_file}\', \'{rngs}\', \'{phe}\', \'{output_dir}\')'.format(
        CBIG_CODE_DIR=YEOLAB_PATH,
        subject_list=subject_file,
        phe_csv=csv_file,
        feature_file=feature_file,
        rngs=rng,
        phe=pred_name,
        output_dir=task_save_path
    )
    
    full_cmd = matlab_cmd + function_call + '; exit;"'
    
    print(f"  执行MATLAB命令...")
    os.system(full_cmd)


# ============================================================================
# 主程序执行
# ============================================================================

if __name__ == '__main__':
    
    # 单个任务示例（已注释）
    # single_h5_path = '/data100/home/ghost/HCP_result/Short/Consciousness/FC/data/ses-1_task-Rest_run-1_preprocess-icafix_gs_nofilter_high.h5'
    # single_output = '/data100/home/ghost/HCP_result/Short/Consciousness/FC/result'
    # single_rng = 10
    # single_pred_name = 'PMAT24_A_CR'
    # prepare_task_data(single_h5_path, single_output, single_rng, single_pred_name)
    
    print("开始批量处理HCP功能连接数据...")
    
    # 获取所有H5文件
    h5_files = glob.glob(H5_DATA_PATTERN)
    print(f"找到 {len(h5_files)} 个H5文件")
    
    # 读取预测变量列表
    with open(PRED_FILE_PATH) as f:
        prediction_variables = f.read().split('\n')
    print(f"需要处理 {len(prediction_variables)} 个预测变量")
    
    # 批量处理
    total_tasks = len(h5_files) * len(prediction_variables)
    current_task = 0
    
    for h5_path in h5_files:
        for pred_name in prediction_variables:
            current_task += 1
            print(f"\n进度: {current_task}/{total_tasks}")
            
            try:
                prepare_task_data(h5_path, OUTPUT_BASE_PATH, DEFAULT_RNG, pred_name)
                print(f"  ✓ 完成: {os.path.basename(h5_path)} - {pred_name}")
            except Exception as e:
                print(f"  ✗ 错误: {os.path.basename(h5_path)} - {pred_name}: {e}")
                continue
    
    print(f"\n所有处理完成！共处理 {total_tasks} 个任务")