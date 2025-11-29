# train_view_decoder.py
import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import BiggerViewDecoder


# 数据根目录
ZJU_ROOT = r"F:\datasets\ZJU_MoCap\data\zju_mocap"


# -------- 可视化：把预测图做对比度拉伸后存下来 --------
def save_debug(pred, tgt, step, out_dir="debug_vis"):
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

    # —— 关键：对 pred 做对比度拉伸 —— #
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


# -------- 损失函数：前景高权重、背景低权重，并用 depth_conf 加权 --------
def compute_fg_bg_loss(pred, tgt_img, tgt_depth, tgt_depth_conf=None):
    """
    pred, tgt_img: (B,3,H,W)，[0,1]
    tgt_depth:     (B,1,H,W)，>0 表示有几何
    tgt_depth_conf:(B,1,H,W) 或 None，几何置信度（来自 depth_conf）

    做法：
      1. 每张图单独处理；
      2. 在 valid depth 中取“最近 30%”当前景；
      3. 前景权重 1.0，背景权重 0.1；
      4. 如果提供 depth_conf，则在前/背景 loss 里乘以 conf（min-max 归一化）。
    """
    device = pred.device
    B, C, H, W = pred.shape
    diff = torch.abs(pred - tgt_img)  # (B,3,H,W)
    eps = 1e-6

    total_loss = torch.tensor(0.0, device=device)
    tgt_conf = batch["tgt_conf"].to(device)    # (B,1,Hd,Wd)

    for b in range(B):
        depth_b = tgt_depth[b, 0]   # (H,W)
        conf_b = tgt_conf[b, 0]              # (H,W)
        valid = depth_b > 0

        # 如果有 conf，就把 conf 也加工一下
        if tgt_depth_conf is not None:
            conf_b = tgt_depth_conf[b, 0]   # (H,W)
            # 只在 valid 像素上归一化到 [0,1]
            valid_conf = valid & (conf_b > 0)
            if valid_conf.sum() > 0:
                conf_valid_vals = conf_b[valid_conf]
                c_min = conf_valid_vals.min()
                c_max = conf_valid_vals.max()
                if c_max > c_min:
                    conf_norm = (conf_b - c_min) / (c_max - c_min)
                else:
                    conf_norm = torch.ones_like(conf_b)
            else:
                conf_norm = torch.ones_like(conf_b)
        else:
            conf_norm = torch.ones_like(depth_b)

        # 如果这一张图没有有效 depth，就退化成普通 L1
        if valid.sum() == 0:
            total_loss = total_loss + diff[b].mean()
            continue

        depth_valid = depth_b[valid]
        d_min = depth_valid.min()
        d_max = depth_valid.max()

        # 取“最浅 30%”当前景
        thresh = d_min + 0.3 * (d_max - d_min)

        fg_mask = (depth_b <= thresh) & valid
        bg_mask = valid & (~fg_mask)

        fg = fg_mask.float().unsqueeze(0) * conf_b.unsqueeze(0)   # (1,H,W)
        bg = bg_mask.float().unsqueeze(0) * conf_b.unsqueeze(0)        # (1,H,W)
        w_conf = conf_norm.unsqueeze(0)            # (1,H,W)

        diff_b = diff[b]                           # (3,H,W)

        # 前景：乘以前景 mask 和 conf
        fg_loss = (diff_b * fg).sum() / (fg.sum() * C + eps)
        bg_loss = (diff_b * bg).sum() / (bg.sum() * C + eps)

        total_loss = total_loss + (1.0 * fg_loss + 0.1 * bg_loss)

    return total_loss / B


def main():
    # 1) Dataset & DataLoader
    dataset = ZJUViewSynthDataset(
        ZJU_ROOT,
        ["CoreView_390"],
        num_src_views=8,   # 先用 1 视角调通；以后可以改成 2、3
    )

    loader = DataLoader(
        dataset,
        batch_size=12,
        shuffle=True,
        num_workers=4,     # Windows 先用 0，稳定了再加
        pin_memory=True,
    )

    # 2) 模型 & 优化器
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BiggerViewDecoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 30
    global_step = 0  # 用来给 debug 图片编号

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

            # --- 确保 depth / depth_conf 的分辨率和 pred 对齐 ---
            Hd, Wd = tgt_depth.shape[-2:]
            H, W = pred.shape[-2:]
            if (Hd, Wd) != (H, W):
                tgt_depth = F.interpolate(
                    tgt_depth, size=(H, W), mode="nearest")
                tgt_depth_conf = F.interpolate(
                    tgt_depth_conf, size=(H, W),
                    mode="bilinear", align_corners=False
                    tgt_depth=F.interpolate(
                        tgt_depth, size=(H, W), mode="nearest")
                    tgt_conf=F.interpolate(
                        tgt_conf,  size=(H, W), mode="nearest")
                )

            # --- 前景加权 L1 损失 + depth_conf 权重 ---
            loss = compute_fg_bg_loss(pred, tgt_img, tgt_depth, tgt_conf)

            # debug：看一下输出范围（只在 epoch 0 的前几步看一下）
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
            global_step += 1

            # 每 10 个 step 打一次 log
            if (step + 1) % 10 == 0:
                avg = running_loss / 10
                print(
                    f"Epoch {epoch:02d} | Step {step+1:04d}/{len(loader):04d} "
                    f"L1={avg:.4f}"
                )
                running_loss = 0.0

            # 每 200 个 global_step 存一对 debug 图（pred/tgt）
            if global_step % 200 == 0:
                with torch.no_grad():
                    save_debug(pred, tgt_img, global_step)

                    # 顺便也存一份“未经拉伸”的原始对比图
                    out_dir = "view_decoder_vis_raw"
                    os.makedirs(out_dir, exist_ok=True)
                    pred_vis = pred[0].clamp(0, 1)
                    tgt_vis = tgt_img[0].clamp(0, 1)
                    save_image(
                        torch.stack([pred_vis, tgt_vis], dim=0),
                        os.path.join(
                            out_dir, f"ep{epoch:02d}_st{global_step:05d}.png"
                        ),
                        nrow=2,
                    )

        # 每个 epoch 结束后存 ckpt
        ckpt_dir = "checkpoints_view_decoder"
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            model.state_dict(),
            os.path.join(ckpt_dir, f"viewdec_epoch{epoch:02d}.pth")
        )

        print(f"[Epoch {epoch:02d}] last batch L1 = {loss.item():.4f}")


if __name__ == "__main__":
    main()
