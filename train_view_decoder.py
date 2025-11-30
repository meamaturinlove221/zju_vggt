# train_view_decoder.py

import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder


# 数据根目录（按你自己的路径来）
ZJU_ROOT = r"F:\datasets\ZJU_MoCap\data\zju_mocap"


# -------- 可视化：把预测图做对比度拉伸后存下来 --------
def save_debug(pred, tgt, step, out_dir="debug_viewdec"):
    """
    pred, tgt: (B,3,H,W)，数值在 [0,1] 左右
    对 pred 做自适应归一化（按当前 batch 的 min/max 线性拉伸到 0~1），
    避免看起来全是“黑板”。
    """
    os.makedirs(out_dir, exist_ok=True)

    # 这里只看第 0 个样本
    p = pred[0].detach().cpu()  # (3,H,W)
    t = tgt[0].detach().cpu()   # (3,H,W)

    # 转成 (H,W,3)
    p = p.permute(1, 2, 0).numpy()
    t = t.permute(1, 2, 0).numpy()

    # 对 pred 做对比度拉伸
    p_min, p_max = p.min(), p.max()
    if p_max > p_min:
        p_norm = (p - p_min) / (p_max - p_min)
    else:
        p_norm = np.zeros_like(p)

    p_norm = np.clip(p_norm, 0.0, 1.0)
    t_norm = np.clip(t, 0.0, 1.0)

    Image.fromarray((p_norm * 255).astype(np.uint8)).save(
        os.path.join(out_dir, f"pred_step{step:05d}.png")
    )
    Image.fromarray((t_norm * 255).astype(np.uint8)).save(
        os.path.join(out_dir, f"tgt_step{step:05d}.png")
    )


# -------- 损失函数：前景高权重、背景低权重 + depth conf --------
def compute_fg_bg_loss(pred, tgt_img, tgt_depth, tgt_conf=None):
    """
    pred, tgt_img: (B,3,H,W)，[0,1]
    tgt_depth: (B,1,Hd,Wd)，>0 表示有几何，0 表示无效
    tgt_conf:  (B,1,Hd,Wd)，原始 VGGT depth_conf，可选

    做法：
      1. 先把 depth / conf 插值到和 pred 一样的分辨率；
      2. 有效像素：depth>0；
      3. 在 valid depth 里，按“越近越像前景”的直觉，取前 30% 的近距离像素当前景；
      4. 前景 L1 权重 = 1.0，背景 L1 权重 = 0.1；
      5. 如果提供 conf，则作为额外权重，用 min-max 归一化。
    """
    device = pred.device
    B, C, H, W = pred.shape

    # L1 差值
    diff = (pred - tgt_img).abs()  # (B,3,H,W)

    depth = tgt_depth
    conf = tgt_conf

    Hd, Wd = depth.shape[-2:]
    if (Hd, Wd) != (H, W):
        depth = F.interpolate(depth, size=(H, W), mode="nearest")
        if conf is not None:
            conf = F.interpolate(conf, size=(H, W),
                                 mode="bilinear", align_corners=False)

    total_loss = torch.tensor(0.0, device=device)
    eps = 1e-6

    for b in range(B):
        depth_b = depth[b, 0]  # (H,W)
        if conf is not None:
            conf_b = conf[b, 0]  # (H,W)
        else:
            conf_b = torch.ones_like(depth_b)

        valid = depth_b > 0
        if valid.sum() == 0:
            # 没有几何信息，就退化成普通 L1
            total_loss = total_loss + diff[b].mean()
            continue

        depth_valid = depth_b[valid]
        d_min = depth_valid.min()
        d_max = depth_valid.max()

        # 最近 30% 当前景
        thresh = d_min + 0.3 * (d_max - d_min)
        fg_mask = (depth_b <= thresh) & valid
        bg_mask = valid & (~fg_mask)

        # conf 做一次 min-max 归一化
        conf_norm = conf_b.clone()
        conf_valid = conf_norm[valid]
        if conf_valid.numel() > 0:
            c_min = conf_valid.min()
            c_max = conf_valid.max()
            if c_max > c_min:
                conf_norm = (conf_norm - c_min) / (c_max - c_min)
            else:
                conf_norm = torch.ones_like(conf_norm)
        else:
            conf_norm = torch.ones_like(conf_norm)

        fg = fg_mask.float().unsqueeze(0) * conf_norm.unsqueeze(0)  # (1,H,W)
        bg = bg_mask.float().unsqueeze(0) * conf_norm.unsqueeze(0)  # (1,H,W)

        diff_b = diff[b]  # (3,H,W)

        fg_loss = (diff_b * fg).sum() / (fg.sum() * C + eps)
        bg_loss = (diff_b * bg).sum() / (bg.sum() * C + eps)

        total_loss = total_loss + (1.0 * fg_loss + 0.1 * bg_loss)

    return total_loss / B


def main():
    # 1) Dataset & DataLoader
    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        seq_names=["CoreView_390"],
        num_src_views=4,
        frame_subsample=1,
    )
    print(f"[ZJUViewSynthDataset] total samples: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=4,    # 16G 显存先用 1，稳一点；后面你可以自己往上调
        shuffle=True,
        num_workers=4,   # Windows 上 0 最省心
        pin_memory=True,
    )

    # 2) 模型 & 优化器
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device = {device}")

    model = SimpleViewDecoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 150
    global_step = 0

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(loader):
            src_imgs = batch["src_imgs"].to(device)          # (B,S,3,H,W)
            src_depth = batch["src_depth"].to(device)        # (B,S,1,Hd,Wd)
            src_pointmap = batch["src_pointmap"].to(device)  # (B,S,3,Hd,Wd)

            tgt_img = batch["tgt_img"].to(device)            # (B,3,H,W)
            tgt_depth = batch["tgt_depth"].to(device)        # (B,1,Hd,Wd)
            tgt_depth_conf = batch["tgt_depth_conf"].to(device)  # (B,1,Hd,Wd)

            pred = model(src_imgs, src_depth, src_pointmap)  # (B,3,H,W)

            # --- 前景加权 L1 损失 ---
            loss = compute_fg_bg_loss(pred, tgt_img, tgt_depth, tgt_depth_conf)

            # debug：看一下输出范围
            if epoch == 0 and step < 3:
                print(
                    f"[debug] step {step} "
                    f"pred range=({pred.min().item():.4f}, {pred.max().item():.4f}), "
                    f"tgt range=({tgt_img.min().item():.4f}, {tgt_img.max().item():.4f})"
                )

            opt.zero_grad()
            loss.backward()
            opt.step()

            running_loss += loss.item()

            if (step + 1) % 10 == 0:
                print(
                    f"Epoch {epoch:02d} | Step {step+1:04d}/{len(loader):04d} "
                    f"L1={loss.item():.4f}"
                )

            if global_step % 200 == 0:
                save_debug(pred, tgt_img, global_step)

            global_step += 1

        mean_loss = running_loss / max(len(loader), 1)
        print(f"[Epoch {epoch:02d}] mean loss = {mean_loss:.4f}")

    os.makedirs("checkpoints_view_decoder", exist_ok=True)
    torch.save(model.state_dict(),
               "checkpoints_view_decoder/viewdec_final.pth")


if __name__ == "__main__":
    main()
