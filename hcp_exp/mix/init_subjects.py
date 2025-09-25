import h5py
import numpy as np
import os
import glob
import json
import pandas as pd

# ============================================================================
# 配置和变量定义
# ============================================================================

# 文件路径配置
h5_data_path = 'data/*.h5'
split_output_dir = '../data/'
csv_input_path = 'hcp.csv'
csv_output_path = 'outputhcp.csv'

# 分割参数
num_random_seeds = 100
random_seeds = list(range(num_random_seeds))

# 获取所有h5文件
h5_files = glob.glob(h5_data_path)

# ============================================================================
# 查找所有h5文件中的共同被试
# ============================================================================

print("正在查找所有h5文件中的共同被试...")
inner_subjects = []

for h5_file in h5_files:
    with h5py.File(h5_file, 'r') as f:
        inner_subjects.append(list(f.keys()))

# 获取所有文件共同的被试
inner_subjects = list(set.intersection(*map(set, inner_subjects)))
print(f'所有共同被试数量: {len(inner_subjects)}')

# ============================================================================
# 随机分割函数定义
# ============================================================================

def random_split(subjects_list, n_splits, seed=0):
    """
    将被试列表随机分割成n_splits组
    
    Args:
        subjects_list: 被试列表
        n_splits: 分割数量
        seed: 随机种子
    
    Returns:
        splits: 分割后的列表
    """
    rng = np.random.RandomState(seed)
    rng.shuffle(subjects_list)
    n = len(subjects_list)
    split_size = n // n_splits
    splits = []
    
    for i in range(n_splits):
        if i == n_splits - 1:  # 最后一组包含剩余所有被试
            splits.append(subjects_list[i * split_size:])
        else:
            splits.append(subjects_list[i * split_size:(i + 1) * split_size])
    
    return splits

# ============================================================================
# 生成和保存分割文件
# ============================================================================

n_splits = len(h5_files)

print(f"正在生成{num_random_seeds}个随机分割...")
for random_seed in random_seeds:
    # 生成当前种子的分割
    splits = random_split(inner_subjects, n_splits, random_seed)
    
    # 构建结果字典
    result = {}
    for i, h5_file in enumerate(h5_files):
        result[h5_file] = splits[i]
    
    # 保存为JSON文件
    split_filename = f'{split_output_dir}split_seed_{random_seed}.json'
    with open(split_filename, 'w') as f:
        json.dump(result, f)
    
    print(f'已保存: split_seed_{random_seed}.json')

# ============================================================================
# 处理CSV文件并添加家庭ID
# ============================================================================

print("正在处理CSV文件...")

# 读取原始CSV文件
df = pd.read_csv(csv_input_path)
df['Subject'] = df['Subject'].astype(str)

# 筛选出共同被试的数据
new_df = df[df['Subject'].isin(inner_subjects)]

# 创建家庭ID
family_id = new_df['Mother_ID_x'] + new_df['Father_ID_x']
new_df['Family_ID'] = family_id

# 保存处理后的CSV文件
new_df.to_csv(csv_output_path, index=False)

print(f"CSV处理完成，已保存到: {csv_output_path}")
print(f"处理后的数据包含 {len(new_df)} 条记录")

print("所有处理完成！")