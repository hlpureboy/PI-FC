import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats
import pandas as pd
import h5py
import json
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from numba import jit, prange
import warnings
import os
from scipy.io import matlab
warnings.filterwarnings('ignore')

# 使用numba加速数值计算
@jit(nopython=True)
def fast_kernel_computation(X1, X2):
    """使用numba加速的核矩阵计算"""
    return np.dot(X1, X2.T)

@jit(nopython=True)
def fast_pearson_correlation(x, y):
    """使用numba加速的皮尔逊相关系数计算"""
    x_flat = x.flatten()
    y_flat = y.flatten()
    n = len(x_flat)
    
    sum_x = np.sum(x_flat)
    sum_y = np.sum(y_flat)
    sum_xx = np.sum(x_flat * x_flat)
    sum_yy = np.sum(y_flat * y_flat)
    sum_xy = np.sum(x_flat * y_flat)
    
    numerator = n * sum_xy - sum_x * sum_y
    denominator = np.sqrt((n * sum_xx - sum_x * sum_x) * (n * sum_yy - sum_y * sum_y))
    
    if denominator == 0:
        return 0.0
    return numerator / denominator

def load_h5_data(h5_path: str, subjects: List):
    """优化的h5数据加载函数"""
    FCS = []
    with h5py.File(h5_path, 'r') as f:
        for sub in subjects:
            FCS.append(f[sub][:])
    return np.asarray(FCS)



def krr_predict(kernel_train: np.ndarray, 
                kernel_test: np.ndarray, 
                y_train: np.ndarray,
                lambda_reg: float,
                with_bias: bool = True,
                min_lambda: float = 1e-8) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    鲁棒的Kernel Ridge Regression预测函数，处理奇异矩阵问题
    """
    n_train = kernel_train.shape[0]
    
    # 确保lambda_reg不会太小，避免奇异矩阵
    effective_lambda = max(lambda_reg, min_lambda)
    
    # 添加正则化项
    kernel_reg = kernel_train + effective_lambda * np.eye(n_train)
    
    if not with_bias:
        # 无偏置求解: y = K*alpha
        try:
            alpha = np.linalg.solve(kernel_reg, y_train)
        except np.linalg.LinAlgError:
            # 使用伪逆作为备选方案
            print(f"警告: 使用伪逆求解，lambda={effective_lambda}")
            alpha = np.linalg.pinv(kernel_reg) @ y_train
        return kernel_test @ alpha, alpha, None
    else:
        # 有偏置求解: y = K*alpha + beta
        ones = np.ones((n_train, 1))
        
        # 方法1: 尝试Cholesky分解
        try:
            L = np.linalg.cholesky(kernel_reg)
            inv_kern_ones = np.linalg.solve(L, ones)
            inv_kern_ones = np.linalg.solve(L.T, inv_kern_ones)
            
            inv_kern_y = np.linalg.solve(L, y_train)
            inv_kern_y = np.linalg.solve(L.T, inv_kern_y)
            
            beta = np.linalg.solve(ones.T @ inv_kern_ones, ones.T @ inv_kern_y)
            alpha = inv_kern_y - inv_kern_ones @ beta
            
        except np.linalg.LinAlgError:
            print(f"警告: Cholesky分解失败，尝试LU分解，lambda={effective_lambda}")
            
            # 方法2: 尝试LU分解
            try:
                inv_kern = np.linalg.inv(kernel_reg)
                beta = np.linalg.solve(ones.T @ inv_kern @ ones, ones.T @ inv_kern @ y_train)
                alpha = inv_kern @ (y_train - ones @ beta)
                
            except np.linalg.LinAlgError:
                print(f"警告: LU分解也失败，使用伪逆求解，lambda={effective_lambda}")
                
                # 方法3: 使用伪逆求解（最鲁棒但较慢）
                inv_kern = np.linalg.pinv(kernel_reg)
                
                # 计算beta
                temp_matrix = ones.T @ inv_kern @ ones
                if np.abs(temp_matrix) < 1e-12:
                    # 如果ones.T @ inv_kern @ ones接近零，设置beta为0
                    beta = np.zeros((1, y_train.shape[1]) if y_train.ndim > 1 else 1)
                else:
                    beta = (ones.T @ inv_kern @ y_train) / temp_matrix
                
                alpha = inv_kern @ (y_train - ones @ beta)
        
        return kernel_test @ alpha + np.ones((kernel_test.shape[0], 1)) @ beta, alpha, beta


def compute_accuracy(y_pred: np.ndarray, 
                    y_true: np.ndarray, 
                    is_binary: bool = False,
                    threshold: float = 0.0) -> float:
    """
    优化的准确率计算函数
    """
    if is_binary:
        # 预计算所有阈值的准确率
        thresholds = np.linspace(0, 1, 10)
        accuracies = []
        
        for threshold in thresholds:
            pred_labels = (y_pred > threshold).astype(int)
            acc = np.mean(pred_labels == y_true)
            accuracies.append(acc)
        
        return max(accuracies)
    else:
        # 使用优化的相关系数计算
        return fast_pearson_correlation(y_pred, y_true)

def krr_test_cv(kernel_params: List[Dict],
                lambda_set: np.ndarray,
                threshold_set: np.ndarray,
                train_data: Dict,
                test_data: Dict,
                binary: bool = False,
                with_bias: bool = True) -> Tuple[Dict, Dict]:
    """
    Kernel Ridge Regression交叉验证网格搜索
    """
    accuracies = {}
    predictions = {}
    
    # 网格搜索参数
    for k, kernel in enumerate(kernel_params):
        kernel_train = kernel['train'] 
        kernel_test = kernel['test']
        
        for l, lambda_val in enumerate(lambda_set):
            thresh_range = threshold_set if binary else [0]
            
            for t, threshold in enumerate(thresh_range):
                y_pred, alpha, beta = krr_predict(
                    kernel_train=kernel_train,
                    kernel_test=kernel_test, 
                    y_train=train_data['y'],
                    lambda_reg=lambda_val,
                    with_bias=with_bias
                )
                
                acc = compute_accuracy(
                    y_pred=y_pred,
                    y_true=test_data['y'],
                    is_binary=binary,
                    threshold=threshold
                )
                
                accuracies[(k,l,t)] = acc
                predictions[(k,l,t)] = {
                    'y_pred': y_pred,
                    'alpha': alpha,
                    'beta': beta
                }
    
    return accuracies, predictions

def generate_confounds(data: pd.DataFrame, confounds: List[str], kinds: List[str]) -> np.ndarray:
    """优化的混淆变量生成函数"""
    confounds_list = []
    for kind, confound in zip(kinds, confounds):
        if kind == 'continuous':
            confounds_list.append(data[confound].values.reshape(-1, 1))
        elif kind == 'categorical':
            confounds_list.append(pd.get_dummies(data[confound], drop_first=True).values.astype(int))
    return np.concatenate(confounds_list, axis=1)

def preprocess_confounds(train_df, test_df, confound_names, confound_types):
    """预处理混淆变量的辅助函数"""
    train_confounds = generate_confounds(train_df, confound_names, confound_types)
    test_confounds = generate_confounds(test_df, confound_names, confound_types)
    
    # 标准化
    scaler = StandardScaler()
    cov_train = scaler.fit_transform(train_confounds)
    cov_test = scaler.transform(test_confounds)
    
    # 添加截距项
    cov_train = np.column_stack([np.ones(len(cov_train)), cov_train])
    cov_test = np.column_stack([np.ones(len(cov_test)), cov_test])
    
    return cov_train, cov_test

def regress_out_confounds(train_y, test_y, cov_train, cov_test):
    """回归出混淆变量的辅助函数"""
    beta = np.linalg.solve(cov_train.T @ cov_train, cov_train.T @ train_y)
    regress_trainy = train_y - cov_train @ beta
    regress_testy = test_y - cov_test @ beta
    return regress_trainy, regress_testy

### update code after resting state to task state

# At first, we need to load kinds of h5df files from mix json file
def generate_new_feature(json_data):
    # generate new temp h5 file
    temp_h5_path = './temp_feature.h5'
    with h5py.File(temp_h5_path, 'w') as f:

        for old_h5path,subjects in json_data.items():
            fcs = load_h5_data(old_h5path, subjects)
            for i, subject in enumerate(subjects):
                f[subject] = fcs[i]
    return temp_h5_path

def la_get_family_kfolds(group, n_splits, seed=1):
    
    family_id = 'Family_ID'
    data = pd.DataFrame({'index': range(len(group)), 'Family_ID': group})
    cvs = []
    unique_families = data[family_id].unique()
    np.random.seed(seed)
    np.random.shuffle(unique_families)
    
    folds = [[] for _ in range(n_splits)]
    for i, family in enumerate(unique_families):
        folds[i % n_splits].extend([data.index.tolist().index(s) for s in data[data[family_id] == family].index.tolist()])

    for i in range(n_splits):
        cvs.append([])  
        cvs[i].append(list(set(list(np.concatenate(folds))) - set(folds[i])))
        cvs[i].append(folds[i])
    return cvs

def generate_new_json(json_data,n_splits=5,seed=2025):
    subjects = np.concatenate([v for v in json_data.values()])
    hcp_df = pd.read_csv('/data100/home/ghost/HCP_result/Long/CrossTask/krr/hcp.csv')
    Family_ID = hcp_df['Family_ID'].values
    cvs = la_get_family_kfolds(Family_ID, n_splits, seed=seed)
    d = {}
    for i in range(n_splits):
        dd = {}
        dd['train_subjects'] = hcp_df[hcp_df['Family_ID'].isin(Family_ID[cvs[i][0]])].Subject.values.astype('str').tolist()
        dd['test_subjects'] = hcp_df[hcp_df['Family_ID'].isin(Family_ID[cvs[i][1]])].Subject.values.astype('str').tolist()
        train_family_id = hcp_df['Family_ID'].values[cvs[i][0]]
        train_val_csvs = la_get_family_kfolds(train_family_id, 5, seed=seed)
        ddd = {}
        for index,(train_indexm, val_index) in enumerate(train_val_csvs):
            ddd['train_subjects_{}'.format(index)] = hcp_df[hcp_df['Family_ID'].isin(train_family_id[train_indexm])].Subject.values.astype('str').tolist()
            ddd['val_subjects_{}'.format(index)] = hcp_df[hcp_df['Family_ID'].isin(train_family_id[val_index])].Subject.values.astype('str').tolist()
            #print(set(d['train_subjects_{}_{}'.format(i,index)]) & set(d['val_subjects_{}_{}'.format(i,index)]))
        dd['inner_split'] = ddd
        d['outer_split_{}'.format(i)] = dd
    return d 








def workflow(json_file, hcp_df, predy):
    """
    优化的主要工作流函数
    """
    # 预定义的alpha值
    alpha_values = np.array([0, 1e-05, 0.0001, 0.001, 0.004, 0.007, 0.01, 0.04, 0.07, 0.1, 
                            0.4, 0.7, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 10, 15, 20, 30, 40, 
                            50, 60, 70, 80, 100, 150, 200, 300, 500, 700, 1000, 10000, 
                            100000, 1000000])
    
    # 加载数据
    with open(json_file) as f:
        data = json.load(f)
    
    new_h5_path = generate_new_feature(data)
    print("new h5 path",new_h5_path)
    data = generate_new_json(data)

    print(data.keys())
    # 预处理数据框
    hcp_df_pure = hcp_df[['Subject', predy, 'Gender', 'Age_in_Yrs']].dropna()
    hcp_df_pure['Subject'] = hcp_df_pure['Subject'].astype(str)
    
    # 预加载所有需要的数据到内存中
    print("预加载数据...")
    all_subjects = data['outer_split_0']['train_subjects'] + data['outer_split_0']['test_subjects']
    all_data = load_h5_data(new_h5_path, all_subjects)
    subject_to_index = {subject: i for i, subject in enumerate(all_subjects)}
    
    accs = []
    predys = []
    true_ys = []
    outer_fold = len(data.keys())
    
    confound_names = ['Gender', 'Age_in_Yrs']
    confound_types = ['categorical', 'continuous']
    
    for i in range(outer_fold):
        print(f"处理外层fold {i+1}/{outer_fold}")
        
        inner_dict = data[f'outer_split_{i}']['inner_split']
        train_subjects = data[f'outer_split_{i}']['train_subjects']
        test_subjects = data[f'outer_split_{i}']['test_subjects']
        inner_fold = int(len(inner_dict.keys()) / 2)
        
        best_alpha = 0
        best_acc = -2
        
        # 内层交叉验证
        for inner_i in range(inner_fold):
            inner_train_subjects = inner_dict[f'train_subjects_{inner_i}']
            inner_val_subjects = inner_dict[f'val_subjects_{inner_i}']
            
            # 获取数据框子集
            new_train_df = hcp_df_pure[hcp_df_pure['Subject'].isin(inner_train_subjects)]
            new_val_df = hcp_df_pure[hcp_df_pure['Subject'].isin(inner_val_subjects)]
            
            # 处理混淆变量
            cov_train, cov_test = preprocess_confounds(
                new_train_df, new_val_df, confound_names, confound_types
            )
            
            # 获取目标变量
            train_y = new_train_df[predy].values.reshape(-1, 1)
            val_y = new_val_df[predy].values.reshape(-1, 1)
            
            # 回归出混淆变量
            regress_trainy, regress_valy = regress_out_confounds(
                train_y, val_y, cov_train, cov_test
            )
            
            # 获取特征数据（使用预加载的数据）
            inner_train_indices = [subject_to_index[sub] for sub in new_train_df['Subject'].values]
            inner_val_indices = [subject_to_index[sub] for sub in new_val_df['Subject'].values]
            
            inner_train_x = all_data[inner_train_indices]
            inner_val_x = all_data[inner_val_indices]
            
            # 标准化特征
            train_scaler = StandardScaler()
            inner_train_x = train_scaler.fit_transform(inner_train_x)
            inner_val_x = train_scaler.transform(inner_val_x)
            
            # 计算核矩阵
            kernel_inner_train = fast_kernel_computation(inner_train_x, inner_train_x)
            kernel_inner_val = fast_kernel_computation(inner_val_x, inner_train_x)
            
            # 网格搜索最佳alpha
            for alpha_val in alpha_values:
                y_pred, alpha, beta = krr_predict(
                    kernel_train=kernel_inner_train,
                    kernel_test=kernel_inner_val, 
                    y_train=regress_trainy,
                    lambda_reg=alpha_val,
                    with_bias=True
                )
                
                acc = compute_accuracy(
                    y_pred=y_pred,
                    y_true=regress_valy,
                    is_binary=False,
                    threshold=0
                )
                
                if acc > best_acc:
                    best_acc = acc
                    best_alpha = alpha_val
        
        # 使用最佳alpha在外层数据上训练和测试
        new_train_df = hcp_df_pure[hcp_df_pure['Subject'].isin(train_subjects)]
        new_test_df = hcp_df_pure[hcp_df_pure['Subject'].isin(test_subjects)]
        
        # 处理混淆变量
        cov_train, cov_test = preprocess_confounds(
            new_train_df, new_test_df, confound_names, confound_types
        )
        
        # 获取目标变量
        train_y = new_train_df[predy].values.reshape(-1, 1)
        test_y = new_test_df[predy].values.reshape(-1, 1)
        
        # 回归出混淆变量
        regress_trainy, regress_testy = regress_out_confounds(
            train_y, test_y, cov_train, cov_test
        )
        
        
        # 如果训练和测试使用同一个文件，使用预加载的数据
        train_indices = [subject_to_index[sub] for sub in new_train_df['Subject'].values]
        test_indices = [subject_to_index[sub] for sub in new_test_df['Subject'].values]
        
        train_x = all_data[train_indices]
        test_x = all_data[test_indices]
        
        
        # 标准化特征
        train_scaler = StandardScaler()
        train_x = train_scaler.fit_transform(train_x)
        test_x = train_scaler.transform(test_x)
        
        # 计算核矩阵
        kernel_train = fast_kernel_computation(train_x, train_x)
        kernel_test = fast_kernel_computation(test_x, train_x)
        
        # 最终预测
        y_pred, alpha, beta = krr_predict(
            kernel_train=kernel_train,
            kernel_test=kernel_test, 
            y_train=regress_trainy,
            lambda_reg=best_alpha,
            with_bias=True
        )
        
        acc = compute_accuracy(
            y_pred=y_pred,
            y_true=regress_testy,
            is_binary=False,
            threshold=0
        )
        
        print(f'fold {i} ACC: {acc:.4f}, best_alpha: {best_alpha}')
        accs.append(acc)
        predys.append(y_pred)
        true_ys.append(regress_testy)
    
    # 计算总体准确率
    overall_acc = compute_accuracy(
        np.vstack(predys), 
        np.vstack(true_ys), 
        is_binary=False, 
        threshold=0
    )
    
    return accs, overall_acc,np.vstack(predys),np.vstack(true_ys)

def follow2flow(json_file,hcp_df,predy,outdir):

    seed = json_file.split('/')[-1].split('.')[0].split('_')[-1]
    outpath = os.path.join(outdir,'seed_{}'.format(seed))
    if not os.path.exists(outpath):
        os.makedirs(outpath,exist_ok=True)
    if os.path.exists(os.path.join(outpath,'optm_{}.mat'.format(predy))):
        return 
    accs, overall_acc,_predy,true_y =workflow(
        json_file,
        hcp_df,
        predy,
    )
    matlab.savemat(os.path.join(outpath,'optm_{}.mat'.format(predy)),
    {
        'mean_acc':np.mean(accs),
        'prey':_predy,
        'overall_acc':overall_acc,
        'accs':accs,
        'true_y':true_y
    }
    )



if __name__ == '__main__':
    accs, acc,p,t = workflow(
        '/data100/home/ghost/HCP_result/Long/MIX/FC/data/split_seed_0.json',
        pd.read_csv('/data100/home/ghost/HCP_result/Long/CrossTask/krr/hcp.csv'),
        'CogTotalComp_Unadj',
        
    )
    accs = np.mean(accs)
    print(f"Individual fold accuracies: {accs}")
    print(f"Overall accuracy: {acc:.4f}")

    accs, acc,p,t = workflow(
        '/data100/home/ghost/HCP_result/Long/MIX/EMBED_v1/datav2/split_seed_0.json',
        pd.read_csv('/data100/home/ghost/HCP_result/Long/CrossTask/krr/hcp.csv'),
        'CogTotalComp_Unadj',
    )
    accs = np.mean(accs)
    print(f"Individual fold accuracies: {accs}")
    print(f"Overall accuracy: {acc:.4f}")

    accs, acc,p,t = workflow(
        '/data100/home/ghost/HCP_result/Long/MIX/EMBED_v2/data/split_seed_0.json',
        pd.read_csv('/data100/home/ghost/HCP_result/Long/CrossTask/krr/hcp.csv'),
        'CogTotalComp_Unadj',
    )
    accs = np.mean(accs)
    print(f"Individual fold accuracies: {accs}")
    print(f"Overall accuracy: {acc:.4f}")
    