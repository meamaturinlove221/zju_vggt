# train_view_decoder.py

import os
from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder

from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

ZJU_ROOT = r"F:\datasets\ZJU_MoCap\data\zju_mocap"


def save_debug(pred, tgt, step, out_dir="debug_viewdec"):
    """
    pred: (B, 3, H, W)
    tgt:  (B, 3, H, W)
    """
    os.makedirs(out_dir, exist_ok=True)

    # 只取 batch 中的第一个样本做可视化
    pred = pred.detach().cpu().clamp(0, 1)[0]  # (3,H,W)
    tgt = tgt.detach().cpu().clamp(0, 1)[0]

    pred_img = (pred * 255).permute(1, 2, 0).byte().numpy()  # (H,W,3) uint8
    tgt_img = (tgt * 255).permute(1, 2, 0).byte().numpy()

    # 单张保存
    Image.fromarray(pred_img).save(
        os.path.join(out_dir, f"pred_step{step:06d}.png"))
    Image.fromarray(tgt_img).save(
        os.path.join(out_dir, f"tgt_step{step:06d}.png"))

    # 再拼一张 2×1 的对比图
    cat = np.concatenate([pred_img, tgt_img], axis=1)
    Image.fromarray(cat).save(os.path.join(out_dir, f"cat_step{step:06d}.png"))


def main():
    # 1) Dataset & DataLoader
    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        split="train",
        num_src_views=4,
    )
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    # 2) 模型 & 优化器
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleViewDecoder().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    num_epochs = 30
    os.makedirs("ckpts", exist_ok=True)
    best_mean_loss = float("inf")
    global_step = 0

    # 一个很简单的“没变好多少就认为收敛”的门限
    min_improve = 1e-4
    epochs_no_improve = 0
    max_patience = 3

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        lambda_conf = 0.01  # 可以先从一个很小的数开始

        for batch in loader:
            src_imgs = batch["src_imgs"].to(device)   # (B,S,3,H,W)
            src_depth = batch["src_depth"].to(device)  # (B,S,1,H,W)
            tgt_img = batch["tgt_img"].to(device)     # (B,3,H,W)

            pred_rgb, pred_conf = model(
                src_imgs, src_depth)  # (B,3,H,W), (B,1,H,W)

            # 1) 重建误差：L1 loss
            recon_loss = F.l1_loss(pred_rgb, tgt_img)

            # 2) confidence 正则：惩罚“犹豫”的 0.5 区域
            #    p*(1-p) 在 p=0 或 1 时为 0，在 0.5 时最大
            conf_reg = (pred_conf * (1.0 - pred_conf)).mean()

            loss = recon_loss + lambda_conf * conf_reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 可视化的时候仍然用 RGB 即可
            if global_step % 200 == 0:
                save_debug(pred_rgb, tgt_img, global_step)

        # ---- 每个 epoch 结束后统计 mean loss ----
        mean_loss = epoch_loss / len(loader)
        print(f"[Epoch {epoch:02d}] mean L1 = {mean_loss:.4f}")

        # ---- checkpoint 逻辑：只要明显变好，就覆盖 best ----
        if best_mean_loss - mean_loss > min_improve:
            best_mean_loss = mean_loss
            epochs_no_improve = 0
            ckpt_path = os.path.join(
                "ckpts", f"viewdec_best_epoch{epoch:02d}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> loss 明显下降，保存新 best: {ckpt_path}")
        else:
            epochs_no_improve += 1
            print(f"  -> loss 没明显下降 (no_improve = {epochs_no_improve})")

            # 可选：简单 early stop
            # if epochs_no_improve >= max_patience:
            #    print("  -> 连续几轮没变好，认为基本收敛，可以停了")
            #    break


if __name__ == "__main__":
    # 对于某些 PyTorch 版本，可以显式指定 spawn（Windows 默认就是 spawn）
    # torch.multiprocessing.set_start_method("spawn", force=True)
    main()
