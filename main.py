import os
import numpy as np
import pandas as pd
import argparse
import delu
from sklearn import preprocessing

from src.utils import *
from train import *


def main(args):
    delu.random.seed(args.seed)
    dataset_name = args.dataset
    df_np = np.loadtxt('./raw_data/{}/data/data.txt'.format(dataset_name))
    X = pd.DataFrame(df_np[:, :-1])
    y = pd.DataFrame(df_np[:, -1:])

    min_max_scaler = preprocessing.MinMaxScaler()
    x_scaled = min_max_scaler.fit_transform(X)
    X = pd.DataFrame(x_scaled)

    x_gt, x_miss, miss_mask = simulate_scenarios(X, args.scenario, args.missing_ratio)
    x_gt, x_miss, miss_mask = x_gt.to_numpy(), x_miss.to_numpy(), miss_mask.to_numpy()

    imputed_data = run_experiment(x_miss, miss_mask.astype(int), args)

    mae = MAE(x_gt, imputed_data, miss_mask)
    rmse = RMSE(x_gt, imputed_data, miss_mask)
    
    print(f"MAE: {mae}, RMSE: {rmse}")
    return mae, rmse


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    #training
    parser.add_argument("--n_trials", type=int, default=5, help="Number of trials to run")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use for computation')
    #dataset
    parser.add_argument('--dataset', type=str, default='diabetes', help='Dataset name')
    parser.add_argument('--missing_ratio', type=float, default=0.3, help='Missing data ratio')
    parser.add_argument('--scenario', type=str, default='MCAR', help='Missing data scenario')

    #aggregation
    parser.add_argument('--topK', type=int, default=10, help='Number of neighbors for graph construction')

    #B-net
    parser.add_argument('--b_net_layers', type=int, default=3, help='Number of layers in B-Net')
    parser.add_argument('--embed_dim', type=int, default=128, help='Embedding dimension for nodes')
    parser.add_argument('--edge_dim', type=int, default=64, help='Embedding dimension for edges')
    parser.add_argument('--known_ratio', type=float, default=0.7, help='Known data ratio for training')
    #decoder
    parser.add_argument('--decoder_hidden_dim', type=int, default=256, help='Hidden dimension for decoder')

    parser.add_argument('--epochs', type=int, default=20000, help='Number of epochs for training')
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='Learning rate for optimizer')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay for optimizer')
    parser.add_argument('--inner_iter', type=int, default=10, help='Number of inner iterations for imputation')
    parser.add_argument('--batch_size', type=int, default=30000, help='Sample batch size for mini-batch training and imputation')
    parser.add_argument('--contrastive_batch_size', type=int, default=2048, help='Maximum number of sample nodes used in InfoNCE each step')

    #contrastive learning
    parser.add_argument('--projection_dim', type=int, default=128, help='Projection dimension for contrastive learning')
    parser.add_argument('--contrastive_weight', type=float, default=0.05, help='Weight for contrastive loss')
    parser.add_argument('--temperature', type=float, default=0.3, help='Temperature for contrastive loss')

    args = parser.parse_args()

    cuda = auto_select_gpu()
    args.device = torch.device("cuda:{}".format(cuda) if torch.cuda.is_available() else "cpu")

    main(args)
