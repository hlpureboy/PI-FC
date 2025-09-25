from .camcan import CAMCAN
from .gsp import GSP
from .hbn import HBN
from .hcp import HCP
from .hcpd import HCPD
from .ukb import UKB
from .chcp import CHCP
from .hcpep import HCPEP
from .csv_loader import *
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import pandas as pd
from torch.utils.data import Dataset
from pathlib import Path

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import pandas as pd
from torch.utils.data import Dataset
from pathlib import Path
import traceback

@dataclass
class DatasetConfig:
    """Configuration for each dataset."""
    path: str
    time_series_path: Optional[str] = None
    
    def __post_init__(self):
        self.path = Path(self.path)
        if self.time_series_path:
            self.time_series_path = Path(self.time_series_path)

class DatasetRegistry:
    """Central registry for dataset configurations and handlers."""
    CONFIGS = {
        'camcan': {
            #'config': DatasetConfig('/share/data/dataset/camcan/result/timeseries'),
            'config': DatasetConfig('/deep_data/ghost/dataset/camcan/timeseries'),
            'dataset_class': CAMCAN,
            'csv_loader': camcan_csv_loader
        },
        'gsp': {
            #'config': DatasetConfig('/data100/dataset/GSP/ghost_postprocess_format/'),
            'config': DatasetConfig('/deep_data/ghost/dataset/GSP'),
            'dataset_class': GSP,
            'csv_loader': gsp_csv_loader
        },
        'hbn': {
            #'config': DatasetConfig('/share/data/dataset/hbn/ghost_process/result/timeseries/'),
            'config': DatasetConfig('/deep_data/ghost/dataset/hbn/'),
            'dataset_class': HBN,
            'csv_loader': hbn_csv_loader
        },
        'hcp': {
            #'config': DatasetConfig('/data100/home/ghost/ghost_hcp/time_series/'),
            'config': DatasetConfig('/deep_data/ghost/dataset/hcp/roi271/'),
            'dataset_class': HCP,
            'csv_loader': hcp_csv_loader
        },
        'hcpd': {
            #'config': DatasetConfig('/data100/home/ghost/hcpd'),
            'config': DatasetConfig('/deep_data/ghost/dataset/hcpd'),
            'dataset_class': HCPD,
            'csv_loader': hcpd_csv_loader
        },
        'ukb': {
            # 'config': DatasetConfig(
            #     '/data100/home/ghost/Project/UKbiobank/UKB_FC/UKB_FC_gs.h5',
            #     '/localdata/data/dataset/UKBDataSet/timeseries/ica_2.0'
            # ),
             'config': DatasetConfig(
                '/data100/home/ghost/Project/UKbiobank/UKB_FC/UKB_FC_gs.h5',
                '/deep_data/ghost/dataset/ukb'
            ),
            'dataset_class': UKB,
            'csv_loader': ukb_csv_loader
        },
        'chcp': {
            'config': DatasetConfig(
            '/deep_data/ghost/dataset/chcp',
            '/deep_data/ghost/dataset/chcp'
            ),
            'dataset_class': CHCP,
            'csv_loader': chcp_csv_loader
        },
        'hcpep':{
            'config': DatasetConfig(
                '/localdata/user_data/ghost/Project/hcp_ep_process/hcpep/timeseries/roi_271_gs',
                '/localdata/user_data/ghost/Project/hcp_ep_process/hcpep/timeseries/roi_271',
            ),
            'dataset_class': HCPEP,
            'csv_loader': hcpep_csv_loader
        }
        
    }

class FCDataset(Dataset):
    """Functional Connectivity Dataset handling multiple neuroimaging datasets."""
    
    def __init__(
        self,
        subjects_dict: Dict[str, List[str]],
        short_time_windows: int,
        long_time_windows: int,
        static_fc: bool = False,
        task_filters: Dict[str, List[str]] = None  # 新增参数，用于过滤各数据集的任务
    ):
        super().__init__()
        self.short_time_windows = short_time_windows
        self.long_time_windows = long_time_windows
        self.static_fc = static_fc
        self.task_filters = task_filters or {}  # 如果为None，初始化为空字典
        
        # Initialize dataset handlers and subjects
        self.dataset_handlers = {}
        self.subjects = []
        self._initialize_datasets(subjects_dict)
        self.subjects = pd.DataFrame(self.subjects)
    
    def _initialize_datasets(self, subjects_dict: Dict[str, List[str]]) -> None:
        """Initialize all dataset handlers."""
        for dataset_name, subjects in subjects_dict.items():
            if not subjects:  # Skip empty subject lists
                continue
                
            try:
                self._init_single_dataset(dataset_name, subjects)
            except Exception as e:
                print(f"Failed to initialize {dataset_name}: {str(e)}")
                traceback.print_exc()
    
    def _init_single_dataset(self, dataset_name: str, subjects: List[str]) -> None:
        """Initialize a single dataset handler."""
        if dataset_name not in DatasetRegistry.CONFIGS:
            raise ValueError(f"Unknown dataset: {dataset_name}")
            
        dataset_info = DatasetRegistry.CONFIGS[dataset_name]
        config = dataset_info['config']
        dataset_class = dataset_info['dataset_class']
        csv_loader_func = dataset_info['csv_loader']
        
        # 获取该数据集的task_filter
        task_filter = self.task_filters.get(dataset_name)
        #print(subjects)
        # Load CSV data
        csv_data = csv_loader_func(subjects=subjects)
        print(csv_data)
        # Initialize dataset handler
        new_subjects = csv_data['subject'].tolist()
        #print(new_subjects)
        handler = dataset_class(
            config.path,
            config.time_series_path or config.path,
            new_subjects,
            self.short_time_windows,
            self.long_time_windows,
            task_filter=task_filter  # 传递task_filter参数
        )
        handler.csv_data = csv_data
        # Store handler and update subjects list
        self.dataset_handlers[dataset_name] = handler
        
        self.subjects.extend([
            {'subject': sub, 'dataset': dataset_name, 'dataset_id': i}
            for i, sub in enumerate(new_subjects)
        ])
    
    def __len__(self) -> int:
        return len(self.subjects)
    
    def __getitem__(self, idx: int) -> Dict:
        """Get item from dataset."""
        subject_info = self.subjects.iloc[idx]
        subject = subject_info['subject']
        dataset = subject_info['dataset']
        
        handler = self.dataset_handlers[dataset]
        
        subject_csv = handler.csv_data[handler.csv_data['subject'] == subject]
        age = subject_csv['Age'].values[0]
        gender = subject_csv['Gender'].values[0]
        behavior = subject_csv.drop(['subject', 'Age', 'Gender'], axis=1).values.reshape(1, -1)

        
        # Get static FC
        static_fc = handler.get_static_fc([subject])
        
        # Get views and short FC
        view1, view2 = handler.get_select_runs([subject])
        short_fc = handler.get_short_fc([subject], view1)
        # short_fc = np.nan_to_num(short_fc)
        static_fc = np.nan_to_num(static_fc)
        if self.static_fc:
            return {
                'static_fc': static_fc,
                'short_fc': short_fc,
                'long_fc': static_fc,
                'age': age,
                'gender':gender,
                'behavior':behavior,
                'dataset': dataset
            }
        # Get long FC if needed
        long_fc = handler.get_long_fc([subject], view2)
        # long_fc = np.nan_to_num(long_fc)
        return {
            'static_fc': static_fc,
            'short_fc': short_fc,
            'long_fc': long_fc,
            'age': age,
            'gender':gender,
            'behavior':behavior,
            'dataset': dataset
        }
        
