import sys
sys.path.append("/data100/home/ghost/Project/downstream_scripts/py_scripts")
from downstream import load_XY,run_downstream
import argparse
args = argparse.ArgumentParser()
args.add_argument('--dataset', type=str, default='adni', help='dataset name')
args.add_argument('--inner_fold', type=int, default=5, help='inner fold number')
args.add_argument('--outer_fold', type=int, default=5, help='outer fold number')
args.add_argument('--save_path', type=str, default='/data100/home/ghost/Project/downstream_scripts/py_scripts/save_model', help='save path')
args.add_argument('--seeds', type=int, default=10, help='random seed')

parser = args.parse_args()


if __name__ == '__main__':
    # 1. load data
    dataset = parser.dataset
    inner_fold = parser.inner_fold
    outer_fold = parser.outer_fold
    save_path = parser.save_path
    seeds = parser.seeds

    # 2. load data
    X,Y,sites,covs_values,subjects,run_obj = load_XY(dataset,inner_fold,outer_fold)
    print(X.shape,Y.shape)
    ######################################
    run_downstream(dataset,X,Y,sites,covs_values,subjects,run_obj,seeds=seeds,save_path=save_path)
    
