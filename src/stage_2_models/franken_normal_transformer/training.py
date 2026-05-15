"""Training, hyperparameter tuning, and evaluation for the Franken-Normal
Tabular Transformer.

Provides ``FrankenNormalTransformerTrainer`` for single-model training with
early stopping, ``tune_hyperparameters`` for random search, and evaluation
utilities.

All model selection decisions use **validation quantile loss** as the primary
objective.  Brier score is reported for context but does not drive selection.
"""

from __future__ import annotations

import copy
import logging
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.stage_2_models.franken_normal_transformer.dataset import (
    FeaturePreprocessor,
    FrankenTransformerDataset,
    collate_fn,
)
from src.stage_2_models.franken_normal_transformer.model import (
    CompositeQuantileLoss,
    FrankenNormalTransformer,
    HessianFrobeniusPenalty,
    L1L2Regularization,
    franken_normal_win_prob,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EMBEDDING_DIM_TO_HEADS: dict[int, int] = {
    8: 2,    # d_head = 4
    16: 2,   # d_head = 8
    24: 3,   # d_head = 8
}

_CURV_WARMUP: int = 12
_CURV_RAMP: int = 8


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class FrankenNormalTransformerTrainer:
    """Training loop for the Franken-Normal Tabular Transformer.

    Parameters
    ----------
    model : FrankenNormalTransformer
        The model to train.
    device : torch.device
        CPU or CUDA device.
    l1_lambda : float
        L1 regularisation coefficient on weights.
    l2_lambda : float
        L2 regularisation coefficient on weights.
    lambda_curv : float
        Hessian Frobenius norm penalty coefficient.
    lr : float
        Initial learning rate for AdamW.
    lr_min : float
        Minimum learning rate for cosine annealing.
    batch_size : int
        Mini-batch size.
    max_epochs : int
        Maximum training epochs.
    patience : int
        Early-stopping patience (epochs without val improvement).
    grad_clip_norm : float
        Max norm for gradient clipping.
    quantiles : tuple[float, ...]
        Quantiles for the composite pinball loss.
    curv_warmup : int
        Epochs before curvature penalty begins.
    curv_ramp : int
        Epochs to linearly ramp curvature penalty to full strength.
    """

    def __init__(
        self,
        model: FrankenNormalTransformer,
        device: torch.device,
        l1_lambda: float = 0.001,
        l2_lambda: float = 0.001,
        lambda_curv: float = 0.0,
        lr: float = 1e-3,
        lr_min: float = 1e-5,
        batch_size: int = 128,
        max_epochs: int = 300,
        patience: int = 25,
        grad_clip_norm: float = 1.0,
        quantiles: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9),
        curv_warmup: int = _CURV_WARMUP,
        curv_ramp: int = _CURV_RAMP,
    ) -> None:
        self.device = device
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm
        self.lambda_curv = lambda_curv
        self.curv_warmup = curv_warmup
        self.curv_ramp = curv_ramp

        self.model = model.to(device)
        self.composite_loss = CompositeQuantileLoss(quantiles=quantiles,weights=(0.16,0.19,0.3,0.19,0.16)).to(device)
        self.regularization = L1L2Regularization(
            model, l1_lambda, l2_lambda,
            group_lambdas={
                "nan_embedding": (l1_lambda * 2, l2_lambda * 5),
            },
        ).to(device)

        self.hessian_penalty: HessianFrobeniusPenalty | None = None
        if lambda_curv > 0.0:
            self.hessian_penalty = HessianFrobeniusPenalty(
                top_fraction=0.1,
            ).to(device)

        self.optimizer = AdamW(
            model.parameters(), lr=lr, weight_decay=0.0,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=max_epochs, eta_min=lr_min,
        )

    # ------------------------------------------------------------------ #
    #  Curvature warmup schedule
    # ------------------------------------------------------------------ #

    def _effective_lambda_curv(self, epoch: int) -> float:
        if self.lambda_curv <= 0.0:
            return 0.0
        if epoch <= self.curv_warmup:
            return 0.0
        ramp_epoch = epoch - self.curv_warmup
        if ramp_epoch >= self.curv_ramp:
            return self.lambda_curv
        return self.lambda_curv * ramp_epoch / self.curv_ramp

    # ------------------------------------------------------------------ #
    #  Train with early stopping
    # ------------------------------------------------------------------ #

    def train_with_early_stopping(
        self,
        train_ds: FrankenTransformerDataset,
        val_ds: FrankenTransformerDataset,
    ) -> dict[str, Any]:
        """Train with early stopping on validation quantile loss.

        Parameters
        ----------
        train_ds : FrankenTransformerDataset
            Training dataset (typically augmented).
        val_ds : FrankenTransformerDataset
            Validation dataset (non-augmented).

        Returns
        -------
        dict with keys: best_epoch, best_val_qloss, best_val_brier, history.
        """
        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True,
            collate_fn=collate_fn,
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.batch_size, shuffle=False,
            collate_fn=collate_fn,
        )

        best_val_qloss = float("inf")
        best_val_brier = float("inf")
        best_epoch = 0
        best_state: dict | None = None
        patience_counter = 0
        cumulative_skipped = 0
        diverged_epochs = 0
        history: list[dict] = []

        for epoch in range(1, self.max_epochs + 1):
            eff_curv = self._effective_lambda_curv(epoch)
            train_qloss, train_reg, train_curv, n_skipped = self._train_epoch(
                train_loader, eff_curv,
            )
            cumulative_skipped += n_skipped

            if math.isnan(train_qloss) or math.isinf(train_qloss):
                logger.warning(
                    "Epoch %d: NaN/Inf train loss — stopping early", epoch,
                )
                break

            # Divergence detection.
            n_train_batches = len(train_loader)
            if n_skipped > max(1, n_train_batches // 4):
                diverged_epochs += 1
                if diverged_epochs >= 3:
                    logger.warning(
                        "Epoch %d: %d diverged epochs — abandoning", epoch,
                        diverged_epochs,
                    )
                    break
            if cumulative_skipped >= 15:
                logger.warning(
                    "Epoch %d: %d cumulative skipped batches — abandoning",
                    epoch, cumulative_skipped,
                )
                break

            val_qloss, val_brier = self._eval_epoch(val_loader)
            self.scheduler.step()

            history.append({
                "epoch": epoch,
                "train_qloss": train_qloss,
                "train_reg": train_reg,
                "train_curv": train_curv,
                "val_qloss": val_qloss,
                "val_brier": val_brier,
            })

            if val_qloss < best_val_qloss:
                best_val_qloss = val_qloss
                best_val_brier = val_brier
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch == 1 or epoch % 25 == 0 or patience_counter == 0:
                logger.info(
                    "Epoch %3d — train_qloss: %.4f  reg: %.6f  curv: %.6f | "
                    "val_qloss: %.4f  val_brier: %.4f  (best_qloss: %.4f @ %d)",
                    epoch, train_qloss, train_reg, train_curv,
                    val_qloss, val_brier, best_val_qloss, best_epoch,
                )

            if patience_counter >= self.patience:
                logger.info(
                    "Early stopping at epoch %d (patience=%d). "
                    "Best val_qloss=%.4f at epoch %d.",
                    epoch, self.patience, best_val_qloss, best_epoch,
                )
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {
            "best_epoch": best_epoch,
            "best_val_qloss": best_val_qloss,
            "best_val_brier": best_val_brier,
            "history": history,
        }

    # ------------------------------------------------------------------ #
    #  Retrain (fixed epochs, no validation)
    # ------------------------------------------------------------------ #

    def retrain(
        self,
        train_ds: FrankenTransformerDataset,
        n_epochs: int,
    ) -> dict[str, Any]:
        """Retrain on combined data with fixed epoch count.

        Parameters
        ----------
        train_ds : FrankenTransformerDataset
            Combined train+val dataset (augmented).
        n_epochs : int
            Number of training epochs.

        Returns
        -------
        dict with keys: history, diverged.
        """
        # Reset optimizer and scheduler for fresh training.
        for group in self.optimizer.param_groups:
            lr = group["lr"]
        self.optimizer = AdamW(
            self.model.parameters(), lr=lr, weight_decay=0.0,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=n_epochs, eta_min=1e-5,
        )

        loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True,
            collate_fn=collate_fn,
        )
        history: list[dict] = []
        diverged = False

        for epoch in range(1, n_epochs + 1):
            eff_curv = self._effective_lambda_curv(epoch)
            train_qloss, train_reg, train_curv, _ = self._train_epoch(
                loader, eff_curv,
            )

            if math.isnan(train_qloss) or math.isinf(train_qloss):
                logger.warning(
                    "Retrain epoch %d: NaN/Inf loss — stopping", epoch,
                )
                diverged = True
                break

            self.scheduler.step()
            history.append({
                "epoch": epoch,
                "train_qloss": train_qloss,
                "train_reg": train_reg,
                "train_curv": train_curv,
            })

            if epoch == 1 or epoch % 25 == 0 or epoch == n_epochs:
                logger.info(
                    "Retrain epoch %3d/%d — qloss: %.4f  reg: %.6f  curv: %.6f",
                    epoch, n_epochs, train_qloss, train_reg, train_curv,
                )

        return {"history": history, "diverged": diverged}

    # ------------------------------------------------------------------ #
    #  Evaluate
    # ------------------------------------------------------------------ #

    def evaluate(
        self,
        dataset: FrankenTransformerDataset,
    ) -> dict[str, Any]:
        """Evaluate model on a dataset.

        Returns
        -------
        dict with keys: quantile_loss (primary), brier, accuracy, log_loss,
        mae_mu, probs, params.
        """
        loader = DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False,
            collate_fn=collate_fn,
        )

        all_mu: list[np.ndarray] = []
        all_log_su: list[np.ndarray] = []
        all_log_sd: list[np.ndarray] = []
        all_target_diff: list[np.ndarray] = []
        all_target_wins: list[np.ndarray] = []
        total_qloss = 0.0
        n_batches = 0

        self.model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = self._to_device(batch)
                out = self.model(batch)
                mu = out["mu"]
                log_su = out["log_sigma_u"]
                log_sd = out["log_sigma_d"]
                y_diff = batch["target_diff"]

                qloss = self.composite_loss(mu, log_su, log_sd, y_diff)
                total_qloss += qloss.item()
                n_batches += 1

                all_mu.append(mu.cpu().numpy())
                all_log_su.append(log_su.cpu().numpy())
                all_log_sd.append(log_sd.cpu().numpy())
                all_target_diff.append(y_diff.cpu().numpy())
                all_target_wins.append(batch["target_wins"].cpu().numpy())

        mu_arr = np.concatenate(all_mu)
        log_su_arr = np.concatenate(all_log_su)
        log_sd_arr = np.concatenate(all_log_sd)
        y_diff_arr = np.concatenate(all_target_diff)
        y_wins_arr = np.concatenate(all_target_wins)

        # Win probabilities from distribution parameters.
        sigma_u = np.maximum(np.exp(log_su_arr), _EPSILON)
        sigma_d = np.maximum(np.exp(log_sd_arr), _EPSILON)
        from scipy.stats import norm as scipy_norm
        z = np.where(mu_arr >= 0, mu_arr / sigma_d, mu_arr / sigma_u)
        z = np.clip(z, -10.0, 10.0)
        probs = scipy_norm.cdf(z)

        avg_qloss = total_qloss / max(n_batches, 1)
        brier = float(np.mean((probs - y_wins_arr) ** 2))
        preds = (probs > 0.5).astype(int)
        accuracy = float(np.mean(preds == y_wins_arr))

        probs_clipped = np.clip(probs, 1e-15, 1.0 - 1e-15)
        log_loss = -float(np.mean(
            y_wins_arr * np.log(probs_clipped)
            + (1.0 - y_wins_arr) * np.log(1.0 - probs_clipped)
        ))

        mae_mu = float(np.mean(np.abs(mu_arr - y_diff_arr)))

        return {
            "quantile_loss": avg_qloss,
            "brier": brier,
            "accuracy": accuracy,
            "log_loss": log_loss,
            "mae_mu": mae_mu,
            "probs": probs,
            "params": {
                "mu": mu_arr,
                "log_sigma_u": log_su_arr,
                "log_sigma_d": log_sd_arr,
            },
        }

    # ------------------------------------------------------------------ #
    #  Predict
    # ------------------------------------------------------------------ #

    def predict_proba(
        self, dataset: FrankenTransformerDataset,
    ) -> np.ndarray:
        """Predict P(team A wins) for all samples."""
        result = self.evaluate(dataset)
        return result["probs"]

    def predict_params(
        self, dataset: FrankenTransformerDataset,
    ) -> dict[str, np.ndarray]:
        """Predict raw Franken-Normal parameters for all samples."""
        result = self.evaluate(dataset)
        return result["params"]

    # ------------------------------------------------------------------ #
    #  Internal helpers
    # ------------------------------------------------------------------ #

    def _to_device(self, batch: dict[str, torch.Tensor]) -> dict:
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }

    def _train_epoch(
        self,
        loader: DataLoader,
        effective_lambda_curv: float,
    ) -> tuple[float, float, float, int]:
        """Run one training epoch.

        Returns (mean_qloss, mean_reg, mean_curv, n_skipped_batches).
        """
        self.model.train()
        total_qloss = 0.0
        total_reg = 0.0
        total_curv = 0.0
        n_batches = 0
        n_skipped = 0
        use_curv = effective_lambda_curv > 0.0

        for batch in loader:
            batch = self._to_device(batch)

            out = self.model(batch, return_numeric_inputs=use_curv)
            mu = out["mu"]
            log_su = out["log_sigma_u"]
            log_sd = out["log_sigma_d"]
            y_diff = batch["target_diff"]

            qloss = self.composite_loss(mu, log_su, log_sd, y_diff)
            reg = self.regularization()
            loss = qloss + reg

            curv_val = 0.0
            if use_curv and self.hessian_penalty is not None:
                numeric_inputs = out["numeric_inputs"]
                curv = self.hessian_penalty(mu, numeric_inputs)
                loss = loss + effective_lambda_curv * curv
                curv_val = curv.item()

            # Check for NaN/Inf before backward.
            if math.isnan(loss.item()) or math.isinf(loss.item()):
                n_skipped += 1
                self.optimizer.zero_grad()
                continue

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip_norm,
            )
            self.optimizer.step()

            total_qloss += qloss.item()
            total_reg += reg.item()
            total_curv += curv_val
            n_batches += 1

        denom = max(n_batches, 1)
        return (
            total_qloss / denom,
            total_reg / denom,
            total_curv / denom,
            n_skipped,
        )

    def _eval_epoch(
        self, loader: DataLoader,
    ) -> tuple[float, float]:
        """Evaluate on data. Returns (quantile_loss, brier_score)."""
        self.model.eval()
        total_qloss = 0.0
        all_probs: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []
        n_batches = 0

        with torch.no_grad():
            for batch in loader:
                batch = self._to_device(batch)
                out = self.model(batch)
                mu = out["mu"]
                log_su = out["log_sigma_u"]
                log_sd = out["log_sigma_d"]
                y_diff = batch["target_diff"]

                qloss = self.composite_loss(mu, log_su, log_sd, y_diff)
                total_qloss += qloss.item()
                n_batches += 1

                probs = franken_normal_win_prob(
                    mu, log_su, log_sd,
                ).cpu().numpy()
                all_probs.append(probs)
                all_targets.append(batch["target_wins"].cpu().numpy())

        avg_qloss = total_qloss / max(n_batches, 1)
        probs_arr = np.concatenate(all_probs)
        targets_arr = np.concatenate(all_targets)
        brier = float(np.mean((probs_arr - targets_arr) ** 2))

        return avg_qloss, brier


# ---------------------------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------------------------

_DEFAULT_PARAM_GRID: dict[str, list] = {
    "embedding_dim": [8, 16],
    "dropout": [0.1, 0.15, 0.2],
    "drop_key": [0.0, 0.05, 0.1],
    "l1_lambda": [0.0, 0.0005, 0.001],
    "l2_lambda": [0.0005, 0.001, 0.002],
    "lambda_curv": [0.0, 0.001, 0.005],
    # "lr": [5e-4, 1e-3, 2e-3],
    "lr": [1.5e-3, 4e-3, 8e-3],
}

_DEFAULT_N_CONFIGS: int = 30
_TUNING_MAX_EPOCHS: int = 300
_TUNING_PATIENCE: int = 25
_SEED: int = 42

# Continuous HPs eligible for median aggregation.
_CONTINUOUS_HPS: set[str] = {
    "dropout", "drop_key", "l1_lambda", "l2_lambda", "lambda_curv", "lr",
}

_EPSILON = 1e-8


def tune_hyperparameters(
    train_df: Any,
    val_df: Any,
    device: torch.device,
    param_grid: dict[str, list] | None = None,
    n_configs: int = _DEFAULT_N_CONFIGS,
    max_epochs: int = _TUNING_MAX_EPOCHS,
    patience: int = _TUNING_PATIENCE,
    seed: int = _SEED,
    batch_size: int = 128,
) -> tuple[dict, float, int, list]:
    """Random search hyperparameter tuning.

    Parameters
    ----------
    train_df : pd.DataFrame
        Training split (raw, with point_diff).
    val_df : pd.DataFrame
        Validation split (raw, with point_diff).
    device : torch.device
    param_grid : dict | None
        Search space. Uses default if None.
    n_configs : int
        Number of random configs to evaluate.
    max_epochs : int
    patience : int
    seed : int
    batch_size : int

    Returns
    -------
    (best_config, best_val_qloss, best_epoch, all_results)
    """
    import itertools

    grid = param_grid or _DEFAULT_PARAM_GRID
    all_keys = list(grid.keys())
    all_values = list(grid.values())
    full_grid = list(itertools.product(*all_values))

    rng = np.random.RandomState(seed)
    sample_idx = rng.choice(
        len(full_grid),
        size=min(n_configs, len(full_grid)),
        replace=False,
    )
    sampled_configs = [dict(zip(all_keys, full_grid[i])) for i in sample_idx]
    logger.info(
        "Sampled %d configs from grid of %d total",
        len(sampled_configs), len(full_grid),
    )

    results: list[tuple[dict, float, float, int]] = []

    for i, config in enumerate(sampled_configs, 1):
        logger.info("Config %d/%d: %s", i, len(sampled_configs), config)
        torch.manual_seed(seed)
        np.random.seed(seed)

        # Fit preprocessor on training data.
        preprocessor = FeaturePreprocessor()
        preprocessor.fit(train_df)

        # Build datasets.
        train_ds = FrankenTransformerDataset(
            train_df, preprocessor, augment=True,
        )
        val_ds = FrankenTransformerDataset(
            val_df, preprocessor, augment=False,
        )

        # Build model.
        emb_dim = config["embedding_dim"]
        n_heads = _EMBEDDING_DIM_TO_HEADS.get(emb_dim, 2)
        model = FrankenNormalTransformer(
            embedding_dim=emb_dim,
            n_heads=n_heads,
            dropout=config["dropout"],
            drop_key=config["drop_key"],
        )

        trainer = FrankenNormalTransformerTrainer(
            model=model,
            device=device,
            l1_lambda=config["l1_lambda"],
            l2_lambda=config["l2_lambda"],
            lambda_curv=config["lambda_curv"],
            lr=config["lr"],
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
        )

        result = trainer.train_with_early_stopping(train_ds, val_ds)

        val_qloss = result["best_val_qloss"]
        val_brier = result["best_val_brier"]
        best_epoch = result["best_epoch"]

        logger.info(
            "  → val_qloss=%.4f  val_brier=%.4f  best_epoch=%d",
            val_qloss, val_brier, best_epoch,
        )
        results.append((config, val_qloss, val_brier, best_epoch))

    # Select best config.
    best_config, best_val_qloss, median_epoch = _select_best_config(
        results, top_k=5,
    )

    return best_config, best_val_qloss, median_epoch, results


def _select_best_config(
    results: list[tuple[dict, float, float, int]],
    top_k: int = 5,
) -> tuple[dict, float, int]:
    """Select best config from tuning results.

    For continuous HPs, takes median of top-K. For categorical HPs,
    takes the value from the single best config. Epoch count is the
    median of top-K best_epoch values.

    Returns (selected_config, best_val_qloss, median_best_epoch).
    """
    sorted_results = sorted(results, key=lambda r: r[1])  # sort by val_qloss
    top_k = min(top_k, len(sorted_results))
    top_results = sorted_results[:top_k]

    logger.info(
        "Top-%d val qloss range: [%.4f, %.4f]",
        top_k, top_results[0][1], top_results[-1][1],
    )
    for i, (cfg, qloss, brier, n_ep) in enumerate(top_results, 1):
        logger.info(
            "  #%d: val_qloss=%.4f val_brier=%.4f best_epoch=%d %s",
            i, qloss, brier, n_ep, cfg,
        )

    best_cfg = top_results[0][0]

    selected: dict = {}
    for hp in best_cfg:
        if hp in _CONTINUOUS_HPS:
            values = [r[0][hp] for r in top_results]
            selected[hp] = float(np.median(values))
        else:
            selected[hp] = best_cfg[hp]

    epoch_values = [r[3] for r in top_results]
    median_epoch = int(round(float(np.median(epoch_values))))

    best_val_qloss = top_results[0][1]

    logger.info("Selected config (median of top-%d): %s", top_k, selected)
    logger.info("Median best_epoch: %d", median_epoch)
    return selected, best_val_qloss, median_epoch
