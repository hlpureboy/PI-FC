import sys
sys.path.append('./')
from hcp_cov_krr import follow2flow
from glob import glob
import os
import pandas as pd

# ============================================================================
# 配置和变量定义
# ============================================================================

# 文件路径配置
save_path = './result/'
label_file_path = 'predy path'
csv_file_path = 'hcp phenotypes csv path'

# 处理参数
num_seeds = 100

# 读取标签文件
with open(label_file_path) as f:
    labels = f.read().split('\n')

# 获取所有h5文件
h5files = glob('*.h5')
rest_h5files = [h5 for h5 in h5files if 'Rest' in h5]      # Rest文件用于训练
h5files = [h5 for h5 in h5files if 'Rest' not in h5]       # 非Rest文件用于测试

# 加载CSV数据（在循环外加载以提高效率）
csv_data = pd.read_csv(csv_file_path)

# 创建输出目录
os.makedirs(save_path, exist_ok=True)

# ============================================================================
# 主处理循环
# ============================================================================

for i in range(num_seeds):
    print(f"Processing seed {i}/{num_seeds}")
    
    # 当前种子的JSON文件路径
    json_file = f'*/split_seed_{i}.json'
    
    # 检查JSON文件是否存在
    if not os.path.exists(json_file):
        print(f"Warning: JSON file {json_file} not found, skipping seed {i}")
        continue
    
    # 遍历用于训练的Rest文件
    for train_h5 in rest_h5files:
        # 为当前训练h5文件创建输出目录
        train_h5_name = os.path.basename(train_h5).split('.')[0]
        train_h5_outdir = os.path.join(save_path, train_h5_name)
        
        if not os.path.exists(train_h5_outdir):
            os.makedirs(train_h5_outdir, exist_ok=True)
        
        # 处理每个标签
        for label in labels:
            # 在所有h5文件上进行测试
            for test_h5 in h5files:
                try:
                    print(f"  Train: {os.path.basename(train_h5)}, "
                          f"Test: {os.path.basename(test_h5)}, Label: {label}")
                    
                    follow2flow(
                        json_file,
                        csv_data,
                        label,
                        train_h5,
                        test_h5,
                        outdir=train_h5_outdir
                    )
                
                except Exception as e:
                    print(f"Error processing {train_h5} -> {test_h5}: {e}")
                    continue

print("Processing complete!")