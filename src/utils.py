import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from typing import Tuple
import subprocess

from .simulate import simulate_nan

def build_bipartite_graph(mask: np.ndarray) -> Tuple:

    # 找到观测值和缺失值的索引
    observed_indices = np.where(mask == 0)
    missing_indices = np.where(mask == 1)

    # 转换为PyG的edge_index格式
    observed_edge_index = torch.from_numpy(np.vstack(observed_indices)).long()
    missing_edge_index = torch.from_numpy(np.vstack(missing_indices)).long()
    
    return observed_edge_index, missing_edge_index


def preprocess_data(data: np.ndarray) -> Tuple:

    mask = np.isnan(data).astype(int)
    
    scaler = StandardScaler()
    observed_data = data[mask == 0]
    scaler.fit(observed_data.reshape(-1, 1))
    
    data_scaled = np.copy(data)
    data_scaled[mask == 0] = scaler.transform(data[mask == 0].reshape(-1, 1)).flatten()
    
    data_filled = np.nan_to_num(data_scaled, nan=0.0)
    
    data_filled_tensor = torch.from_numpy(data_filled).float()
    mask_tensor = torch.from_numpy(mask).float()
    
    return data_filled_tensor, mask_tensor, scaler


def create_initial_node_features(num_samples: int, num_features: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:

    feature_node_features = F.one_hot(torch.arange(num_features, device=device)).float()

    sample_node_features = torch.ones(num_samples, num_features, device=device).float()
    
    return sample_node_features, feature_node_features

def simulate_scenarios(
    x: pd.DataFrame,
    mechanism: str,
    p_miss: float,
    column_limit: int = 8,
    sample_columns: bool = True,
) -> tuple:
    columns = x.columns
    column_limit = min(len(columns), column_limit)

    if sample_columns:
        sampled_columns = columns[
            np.random.choice(len(columns), size=column_limit, replace=False)
        ]
    else:
        sampled_columns = columns[list(range(column_limit))]

    x_simulated = simulate_nan(
        x[sampled_columns].values, p_miss, mechanism, sample_columns=sample_columns
    )

    isolated_mask = pd.DataFrame(x_simulated["mask"], columns=sampled_columns)
    isolated_x_miss = pd.DataFrame(x_simulated["X_incomp"], columns=sampled_columns)

    mask = pd.DataFrame(np.zeros(x.shape), columns=columns)
    mask[sampled_columns] = pd.DataFrame(isolated_mask, columns=sampled_columns)

    x_miss = pd.DataFrame(x.copy(), columns=columns)
    x_miss[sampled_columns] = isolated_x_miss

    return (
        pd.DataFrame(x, columns=columns),
        x_miss,
        mask,
    )

def nan_normalize(
    x_miss:np.ndarray,
    x_gt:np.ndarray,
    norm:str = 'minmax',
    preimpute:str = 'median'

) -> tuple:
    if preimpute == 'mean':
        x_miss = np.where(np.isnan(x_miss), np.nanmean(x_miss, axis=0), x_miss)
    elif preimpute == 'median':
        x_miss = np.where(np.isnan(x_miss), np.nanmedian(x_miss, axis=0), x_miss)
    elif preimpute == 'none':
        pass
    else:
        raise ValueError("preimpute method not recognized. Use 'mean', 'median'.")


    if norm == 'minmax':
        x_miss_min = np.nanmin(x_miss, axis=0)
        x_miss_max = np.nanmax(x_miss, axis=0)
        x_miss = (x_miss - x_miss_min) / (x_miss_max - x_miss_min)

        x_gt = (x_gt - x_miss_min) / (x_miss_max - x_miss_min)
    elif norm == 'standard':
        x_miss_mean = np.nanmean(x_miss, axis=0)
        x_miss_std = np.nanstd(x_miss, axis=0)
        x_miss = (x_miss - x_miss_mean) / x_miss_std

        x_gt = (x_gt - x_miss_mean) / x_miss_std
    elif norm == '0-center':
        x_miss_mean = np.nanmean(x_miss, axis=0)
        x_miss = x_miss - x_miss_mean

        x_gt = x_gt - x_miss_mean
    elif norm == 'none':
        pass
    else:
        raise ValueError("Normalization method not recognized. Use 'minmax', 'standard', or '0-center'.")
    
    return x_gt, x_miss

def RMSE(x_gt, x_imputed, miss_mask):

    x_gt = x_gt[miss_mask == 1]
    x_imputed = x_imputed[miss_mask == 1]
    return np.sqrt(np.mean((x_gt - x_imputed) ** 2))

def MAE(x_gt, x_imputed, miss_mask):

    x_gt = x_gt[miss_mask == 1]
    x_imputed = x_imputed[miss_mask == 1]
    return np.mean(np.abs(x_gt - x_imputed))


def get_gpu_memory_map():
    """Get the current gpu usage.

    Returns
    -------
    usage: dict
        Keys are device ids as integers.
        Values are memory usage as integers in MB.
    """
    result = subprocess.check_output(
        [
            'nvidia-smi', '--query-gpu=memory.used',
            '--format=csv,nounits,noheader'
        ], encoding='utf-8')
    # Convert lines into a dictionary
    gpu_memory = np.array([int(x) for x in result.strip().split('\n')])
    # gpu_memory_map = dict(zip(range(len(gpu_memory)), gpu_memory))
    return gpu_memory

def auto_select_gpu(memory_threshold = 7000, smooth_ratio=200, strategy='greedy'):
    gpu_memory_raw = get_gpu_memory_map() + 10
    if strategy=='random':
        gpu_memory = gpu_memory_raw/smooth_ratio
        gpu_memory = gpu_memory.sum() / (gpu_memory+10)
        gpu_memory[gpu_memory_raw>memory_threshold] = 0
        gpu_prob = gpu_memory / gpu_memory.sum()
        cuda = str(np.random.choice(len(gpu_prob), p=gpu_prob))
        print('GPU select prob: {}, Select GPU {}'.format(gpu_prob, cuda))
    elif strategy == 'greedy':
        cuda = np.argmin(gpu_memory_raw)
        print('GPU mem: {}, Select GPU {}'.format(gpu_memory_raw[cuda], cuda))
    return cuda


def build_sample_graph(data: np.ndarray, k: int) -> Tuple[torch.Tensor, torch.Tensor]:

    adj_matrix = kneighbors_graph(data, n_neighbors=k, mode='distance', include_self=False)

    coo = coo_matrix(adj_matrix)
    edge_index = torch.from_numpy(np.vstack((coo.row, coo.col))).long()
    
    edge_attr = torch.from_numpy(coo.data).float().unsqueeze(1)
    
    return edge_index, edge_attr
