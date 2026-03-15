from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from face_parsing.engine.evaluator import evaluate
from face_parsing.losses.boundary import boundary_bce_from_logits
from face_parsing.utils.checkpoint import save_checkpoint
from face_parsing.utils.flip_pairs import get_flip_pairs_from_cfg
from face_parsing.utils.plotting import plot_training_curve


def _mask_to_boundary_target(mask: torch.Tensor) -> torch.Tensor:
    """Convert class masks into a binary boundary target.

    通过比较上下左右相邻像素的类别是否变化，
    构造一个 0/1 边界监督图。
    """
    edge = torch.zeros_like(mask, dtype=torch.bool)
    edge[:, 1:, :] |= mask[:, 1:, :] != mask[:, :-1, :]
    edge[:, :-1, :] |= mask[:, :-1, :] != mask[:, 1:, :]
    edge[:, :, 1:] |= mask[:, :, 1:] != mask[:, :, :-1]
    edge[:, :, :-1] |= mask[:, :, :-1] != mask[:, :, 1:]
    return edge.unsqueeze(1).float()


def train_one_epoch(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    cfg: Dict,
    use_amp: bool = True,
    epoch: int = 0,
    epochs: int = 0,
) -> Dict[str, float]:
    """Run one training epoch.

    每个 batch 会前向、计算主损失、可选边界损失、反向传播并更新参数。
    """
    model.train()
    amp_enabled = use_amp and device.type == "cuda"

    # Boundary loss is computed from the main segmentation output,
    # but only starts contributing to the total loss after warmup.
    # Boundary loss 来自主分割输出，但在 warmup 结束后才真正加入总损失。
    boundary_cfg = cfg.get("loss", {}).get("boundary", {})
    boundary_enabled = bool(boundary_cfg.get("enabled", False))
    boundary_weight = float(boundary_cfg.get("weight", 0.05))
    boundary_pos_weight = boundary_cfg.get("pos_weight", 4.0)
    boundary_pred_scale = float(boundary_cfg.get("pred_scale", 4.0))
    boundary_warmup_epochs = int(boundary_cfg.get("warmup_epochs", 0))
    boundary_active = boundary_enabled and epoch >= boundary_warmup_epochs

    total_losses = []
    ce_losses = []
    dice_losses = []
    boundary_losses = []

    progress = tqdm(data_loader, desc=f"train {epoch + 1}/{epochs}", leave=False)
    for batch in progress:
        # Batch contract: images are normalized float tensors, masks are int class IDs.
        # Batch 约定：image 是归一化后的浮点张量，mask 是整型类别 ID。
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss, comp = criterion(logits, masks)

            boundary_loss = torch.zeros((), device=device)
            if boundary_enabled:
                boundary_target = _mask_to_boundary_target(masks)
                boundary_loss = boundary_bce_from_logits(
                    logits,
                    boundary_target,
                    pos_weight=boundary_pos_weight,
                    pred_scale=boundary_pred_scale,
                )
                if boundary_active:
                    loss = loss + boundary_weight * boundary_loss

            # Standard AMP training update.
            # 标准 AMP 训练更新流程。
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_losses.append(float(loss.detach().item()))
        ce_losses.append(float(comp["ce"].item()))
        dice_losses.append(float(comp["dice"].item()))
        boundary_losses.append(float(boundary_loss.detach().item()))
        progress.set_postfix(loss=f"{np.mean(total_losses):.4f}")

    return {
        "loss": float(np.mean(total_losses)),
        "ce": float(np.mean(ce_losses)),
        "dice": float(np.mean(dice_losses)),
        "boundary": float(np.mean(boundary_losses)),
        "boundary_active": 1.0 if boundary_active else 0.0,
    }


def fit(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: Optional[torch.utils.data.DataLoader],
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    scaler: torch.cuda.amp.GradScaler,
    device: torch.device,
    cfg: Dict,
    save_dir: Path,
) -> None:
    """Full training loop with validation and checkpointing.

    这是整个项目的主闭环：
    训练一轮 -> 验证 -> 存档 -> 记录历史 -> 下一轮。
    """
    num_classes = int(cfg["data"]["num_classes"])
    epochs = int(cfg["train"]["epochs"])
    use_amp = bool(cfg["train"]["use_amp"])
    inference_cfg = cfg.get("inference", {})
    val_cfg = cfg.get("validation", {})
    val_use_tta = bool(val_cfg.get("use_tta", True))
    tta_enabled = bool(inference_cfg.get("tta_enabled", True))
    tta_flip = bool(inference_cfg.get("tta_flip", False))
    tta_scales = inference_cfg.get("tta_scales", [1.0])
    flip_pairs = get_flip_pairs_from_cfg(cfg, num_classes=num_classes)

    if val_loader is not None:
        print(
            "Validation TTA: "
            f"enabled={bool(val_use_tta and tta_enabled)}, flip={tta_flip}, scales={tta_scales}"
        )

    best_score = -float("inf")
    history = []

    for epoch in range(epochs):
        # First optimize on the training set.
        # 先在训练集上更新模型参数。
        train_metrics = train_one_epoch(
            model=model,
            data_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            cfg=cfg,
            use_amp=use_amp,
            epoch=epoch,
            epochs=epochs,
        )
        scheduler.step()

        # Then evaluate generalization on validation data.
        # 再在验证集上评估泛化表现。
        if val_loader is not None:
            val_metrics = evaluate(
                model=model,
                data_loader=val_loader,
                criterion=criterion,
                device=device,
                num_classes=num_classes,
                use_amp=use_amp,
                tta_enabled=bool(val_use_tta and tta_enabled),
                tta_flip=tta_flip,
                tta_scales=tta_scales,
                flip_pairs=flip_pairs,
                desc=f"val {epoch + 1}/{epochs}",
            )
            current_score = float(val_metrics["f_score"])
        else:
            val_metrics = {}
            current_score = -train_metrics["loss"]

        # Every epoch writes a recoverable snapshot.
        # 每轮都保存可恢复的训练快照。
        checkpoint = {
            "epoch": epoch + 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "config": cfg,
        }
        save_checkpoint(checkpoint, save_dir / "last.pt")

        # best.pt is selected by validation F-score, not by train loss.
        # best.pt 按验证集 F-score 选择，而不是按训练损失选择。
        is_best = current_score > best_score
        if is_best:
            best_score = current_score
            save_checkpoint(checkpoint, save_dir / "best.pt")

        row = {
            "epoch": epoch + 1,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "val": val_metrics,
            "best_score": best_score,
        }
        history.append(row)
        print(
            f"Epoch {epoch + 1:03d} | "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_f_score={val_metrics.get('f_score', float('nan')):.4f} "
            f"best={'yes' if is_best else 'no'}"
        )

    with open(save_dir / "history.json", "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    plot_path = save_dir / "val_fscore_curve.png"
    created = plot_training_curve(history, plot_path)
    if created:
        print(f"Saved training curve to: {plot_path}")