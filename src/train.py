import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from .modules import GACR
from .utils import (
    preprocess_data,
    create_initial_node_features,
    build_sample_graph,
)


CKPT_DIR = Path(__file__).resolve().parent / "ckpt"


def info_nce_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    temperature: float = 0.1,
    max_samples: int | None = None,
) -> torch.Tensor:

    if z1.size(0) <= 1:
        return z1.new_tensor(0.0)

    if max_samples is not None and max_samples > 0 and z1.size(0) > max_samples:
        sampled_idx = torch.randperm(z1.size(0), device=z1.device)[:max_samples]
        z1 = z1[sampled_idx]
        z2 = z2[sampled_idx]

    z1 = F.normalize(z1, p=2, dim=-1)
    z2 = F.normalize(z2, p=2, dim=-1)

    sim_matrix = torch.mm(z1, z2.t()) / temperature
    labels = torch.arange(sim_matrix.size(0), device=sim_matrix.device)
    return F.cross_entropy(sim_matrix, labels)


def _resolve_batch_size(batch_size: int, num_samples: int) -> int:
    if batch_size is None or batch_size <= 0:
        return num_samples
    return min(batch_size, num_samples)


def _create_sample_batches(
    num_samples: int,
    batch_size: int,
    shuffle: bool,
) -> List[np.ndarray]:
    sample_indices = np.arange(num_samples)
    if shuffle:
        np.random.shuffle(sample_indices)

    return [
        sample_indices[start:start + batch_size]
        for start in range(0, num_samples, batch_size)
    ]


def _build_edge_index_from_mask(
    miss_mask: np.ndarray,
    batch_sample_indices: np.ndarray,
    target_value: int,
) -> torch.Tensor:
    batch_mask = miss_mask[batch_sample_indices]
    local_sample_idx, feature_idx = np.where(batch_mask == target_value)

    if local_sample_idx.size == 0:
        return torch.empty((2, 0), dtype=torch.long)

    global_sample_idx = batch_sample_indices[local_sample_idx]
    edge_index = np.vstack((global_sample_idx, feature_idx))
    return torch.from_numpy(edge_index).long()


def _prepare_batch_edges(
    current_imputed_data: torch.Tensor,
    miss_mask: np.ndarray,
    batch_sample_indices: np.ndarray,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    observed_edge_index = _build_edge_index_from_mask(
        miss_mask, batch_sample_indices, target_value=0
    ).to(device)
    missing_edge_index = _build_edge_index_from_mask(
        miss_mask, batch_sample_indices, target_value=1
    ).to(device)

    if observed_edge_index.shape[1] == 0:
        observed_labels = current_imputed_data.new_empty((0,))
        observed_edge_attr = current_imputed_data.new_empty((0, 1))
    else:
        obs_sample_idx, obs_feature_idx = observed_edge_index
        observed_labels = current_imputed_data[obs_sample_idx, obs_feature_idx]
        observed_edge_attr = observed_labels.unsqueeze(1)

    return observed_edge_index, observed_edge_attr, observed_labels, missing_edge_index


def _build_checkpoint_prefix(args: argparse.Namespace) -> str:
    dataset = getattr(args, "dataset", "dataset")
    scenario = getattr(args, "scenario", "scenario")
    seed = getattr(args, "seed", "seed")
    return f"{dataset}_{scenario}_seed{seed}"


def _save_checkpoint(
    save_path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    config: dict,
    args: argparse.Namespace,
    current_imputed_data: torch.Tensor,
    iter_idx: int,
    steps_per_inner_iter: int,
    best_total_loss: float,
) -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "config": config,
        "dataset": getattr(args, "dataset", None),
        "scenario": getattr(args, "scenario", None),
        "seed": getattr(args, "seed", None),
        "iter_idx": iter_idx,
        "steps_per_inner_iter": steps_per_inner_iter,
        "best_total_loss": best_total_loss,
        "current_imputed_data": current_imputed_data.detach().cpu(),
    }
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")


def run_experiment(x_miss: np.ndarray, miss_mask: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    config = {
        "topK": args.topK,
        "embed_dim": args.embed_dim,
        "edge_dim": args.edge_dim,
        "b_net_layers": args.b_net_layers,
        "decoder_hidden_dim": args.decoder_hidden_dim,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "known_ratio": args.known_ratio,
        "epochs": args.epochs,
        "inner_iter": args.inner_iter,
        "batch_size": args.batch_size,
        "contrastive_batch_size": args.contrastive_batch_size,
        "projection_dim": args.projection_dim,
        "contrastive_weight": args.contrastive_weight,
        "temperature": args.temperature,
    }

    device = args.device
    data_tensor, _, scaler = preprocess_data(x_miss)
    n_samples, n_features = data_tensor.shape
    effective_batch_size = _resolve_batch_size(config["batch_size"], n_samples)
    steps_per_inner_iter = max(1, int(np.ceil(config["epochs"] / config["inner_iter"])))
    ckpt_prefix = _build_checkpoint_prefix(args)
    latest_ckpt_path = CKPT_DIR / f"{ckpt_prefix}_latest.pt"
    best_ckpt_path = CKPT_DIR / f"{ckpt_prefix}_best.pt"
    final_ckpt_path = CKPT_DIR / f"{ckpt_prefix}_final.pt"

    s_feats, f_feats = create_initial_node_features(n_samples, n_features, device)
    s_input_dim, f_input_dim = s_feats.shape[1], f_feats.shape[1]

    model = GACR(
        num_samples=n_samples,
        num_features=n_features,
        s_input_dim=s_input_dim,
        f_input_dim=f_input_dim,
        embed_dim=config["embed_dim"],
        edge_dim=config["edge_dim"],
        num_gnn_layers=config["b_net_layers"],
        decoder_hidden_dim=config["decoder_hidden_dim"],
        projection_dim=config["projection_dim"],
    ).to(device)

    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    recon_criterion = nn.MSELoss()

    print(f"Using sample batch size: {effective_batch_size} / {n_samples}")

    current_imputed_data = data_tensor.clone().to(device)
    updated_data = current_imputed_data.clone()
    best_total_loss = float("inf")

    for iter_idx in range(config["inner_iter"]):
        print(f"Inner Iteration {iter_idx + 1}/{config['inner_iter']}")

        data_for_graph = current_imputed_data.detach().cpu().numpy()
        sample_edge_index, sample_edge_attr = build_sample_graph(data_for_graph, config["topK"])
        sample_graph = (sample_edge_index.to(device), sample_edge_attr.to(device))

        train_batches = _create_sample_batches(n_samples, effective_batch_size, shuffle=True)
        iter_best_loss = float("inf")

        for step_idx in range(steps_per_inner_iter):
            if step_idx % len(train_batches) == 0:
                train_batches = _create_sample_batches(n_samples, effective_batch_size, shuffle=True)

            batch_sample_indices = train_batches[step_idx % len(train_batches)]
            batch_sample_indices_t = torch.from_numpy(batch_sample_indices).long().to(device)

            observed_edge_index, observed_edge_attr, observed_labels, _ = _prepare_batch_edges(
                current_imputed_data=current_imputed_data,
                miss_mask=miss_mask,
                batch_sample_indices=batch_sample_indices,
                device=device,
            )

            num_observed_edges = observed_edge_index.shape[1]
            if num_observed_edges == 0:
                continue

            num_message_passing_edges = max(1, int(num_observed_edges * config["known_ratio"]))

            perm1 = torch.randperm(num_observed_edges, device=device)
            mp_indices_1 = perm1[:num_message_passing_edges]
            mp_edge_index_1 = observed_edge_index[:, mp_indices_1]
            mp_edge_attr_1 = observed_edge_attr[mp_indices_1]

            perm2 = torch.randperm(num_observed_edges, device=device)
            mp_indices_2 = perm2[:num_message_passing_edges]
            mp_edge_index_2 = observed_edge_index[:, mp_indices_2]
            mp_edge_attr_2 = observed_edge_attr[mp_indices_2]

            model.train()
            optimizer.zero_grad()

            preds_on_observed, proj_emb1 = model(
                initial_sample_features=s_feats,
                initial_feature_features=f_feats,
                sample_graph=sample_graph,
                bipartite_edge_index=mp_edge_index_1,
                bipartite_edge_attr=mp_edge_attr_1,
                impute_edge_index=observed_edge_index,
            )

            _, proj_emb2 = model(
                initial_sample_features=s_feats,
                initial_feature_features=f_feats,
                sample_graph=sample_graph,
                bipartite_edge_index=mp_edge_index_2,
                bipartite_edge_attr=mp_edge_attr_2,
                impute_edge_index=observed_edge_index,
            )

            recon_loss = recon_criterion(preds_on_observed, observed_labels)

            contrastive_loss = info_nce_loss(
                proj_emb1[batch_sample_indices_t],
                proj_emb2[batch_sample_indices_t],
                temperature=config["temperature"],
                max_samples=config["contrastive_batch_size"],
            )

            total_loss = recon_loss + config["contrastive_weight"] * contrastive_loss
            total_loss_value = float(total_loss.item())
            iter_best_loss = min(iter_best_loss, total_loss_value)
            total_loss.backward()
            optimizer.step()

            if (step_idx + 1) % 100 == 0:
                print(
                    f"Iter [{iter_idx + 1}/{config['inner_iter']}], "
                    f"Step [{step_idx + 1}/{steps_per_inner_iter}], "
                    f"Total Loss: {total_loss_value:.4f}, "
                    f"Recon Loss: {recon_loss.item():.4f}, "
                    f"Cons Loss: {contrastive_loss.item():.4f}"
                )

        model.eval()
        updated_data = current_imputed_data.clone()
        eval_batches = _create_sample_batches(n_samples, effective_batch_size, shuffle=False)

        with torch.no_grad():
            for batch_sample_indices in eval_batches:
                observed_edge_index, observed_edge_attr, _, missing_edge_index = _prepare_batch_edges(
                    current_imputed_data=current_imputed_data,
                    miss_mask=miss_mask,
                    batch_sample_indices=batch_sample_indices,
                    device=device,
                )

                if missing_edge_index.shape[1] == 0:
                    continue

                imputed_values, _ = model(
                    initial_sample_features=s_feats,
                    initial_feature_features=f_feats,
                    sample_graph=sample_graph,
                    bipartite_edge_index=observed_edge_index,
                    bipartite_edge_attr=observed_edge_attr,
                    impute_edge_index=missing_edge_index,
                )

                miss_sample_indices, miss_feature_indices = missing_edge_index
                updated_data[miss_sample_indices, miss_feature_indices] = imputed_values

        current_imputed_data = updated_data.detach().clone()

        _save_checkpoint(
            save_path=latest_ckpt_path,
            model=model,
            optimizer=optimizer,
            config=config,
            args=args,
            current_imputed_data=current_imputed_data,
            iter_idx=iter_idx + 1,
            steps_per_inner_iter=steps_per_inner_iter,
            best_total_loss=min(best_total_loss, iter_best_loss),
        )

        if iter_best_loss < best_total_loss:
            best_total_loss = iter_best_loss
            _save_checkpoint(
                save_path=best_ckpt_path,
                model=model,
                optimizer=optimizer,
                config=config,
                args=args,
                current_imputed_data=current_imputed_data,
                iter_idx=iter_idx + 1,
                steps_per_inner_iter=steps_per_inner_iter,
                best_total_loss=best_total_loss,
            )

    _save_checkpoint(
        save_path=final_ckpt_path,
        model=model,
        optimizer=optimizer,
        config=config,
        args=args,
        current_imputed_data=updated_data,
        iter_idx=config["inner_iter"],
        steps_per_inner_iter=steps_per_inner_iter,
        best_total_loss=best_total_loss,
    )
    result = scaler.inverse_transform(updated_data.detach().cpu().numpy())
    return result
