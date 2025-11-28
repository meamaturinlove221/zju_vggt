# train_view_decoder.py
import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder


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


# -------- 损失函数：前景高权重、背景低权重 --------
def compute_fg_bg_loss(pred, tgt_img, tgt_depth):
    """
    pred, tgt_img: (B,3,H,W)，[0,1]
    tgt_depth: (B,1,H,W)，>0 表示有几何，0 表示无效

    做法：
      1. 每张图单独处理；
      2. 在 valid depth 里面按“越近越像前景”的直觉，取前 30% 的近距离像素当前景；
      3. 前景 L1 权重 = 1.0，背景 L1 权重 = 0.1。
    """
    device = pred.device
    B, C, H, W = pred.shape
    diff = torch.abs(pred - tgt_img)  # (B,3,H,W)
    eps = 1e-6

    total_loss = torch.tensor(0.0, device=device)

    for b in range(B):
        depth_b = tgt_depth[b, 0]  # (H,W)
        valid = depth_b > 0

        # 如果这一张图没有有效 depth，就退化成普通 L1
        if valid.sum() == 0:
            total_loss = total_loss + diff[b].mean()
            continue

        depth_valid = depth_b[valid]
        d_min = depth_valid.min()
        d_max = depth_valid.max()

        # 取“最浅 30%”当前景（越靠近相机）
        thresh = d_min + 0.3 * (d_max - d_min)

        fg_mask = (depth_b <= thresh) & valid   # 前景
        bg_mask = valid & (~fg_mask)           # 背景（有几何但比较远）

        fg = fg_mask.float().unsqueeze(0)      # (1,H,W)
        bg = bg_mask.float().unsqueeze(0)      # (1,H,W)

        diff_b = diff[b]                       # (3,H,W)

        fg_loss = (diff_b * fg).sum() / (fg.sum() * C + eps)
        bg_loss = (diff_b * bg).sum() / (bg.sum() * C + eps)

        # 前景权重大，背景权重小
        total_loss = total_loss + (1.0 * fg_loss + 0.1 * bg_loss)

    return total_loss / B


def main():
    # 1) Dataset & DataLoader
    dataset = ZJUViewSynthDataset(
        ZJU_ROOT,
        ["CoreView_390"],
        num_src_views=1,
    )

    # Windows 下先用 num_workers=0，确认没问题再加
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    # 2) 模型 & 优化器
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleViewDecoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 150
    global_step = 0  # 用来给 debug 图片编号

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(loader):
            if step == 0:
                print("src_imgs", batch["src_imgs"].shape)
                print("src_depth", batch["src_depth"].shape)
                print("src_pointmap", batch["src_pointmap"].shape)
                print("tgt_img", batch["tgt_img"].shape)
                print("tgt_depth", batch["tgt_depth"].shape)
            src_imgs = batch["src_imgs"].to(device)         # (B,S,3,H,W)
            src_depth = batch["src_depth"].to(device)       # (B,S,1,Hd,Wd)
            src_pointmap = batch["src_pointmap"].to(device)  # (B,S,3,Hd,Wd)

            tgt_img = batch["tgt_img"].to(device)           # (B,3,H,W)
            tgt_depth = batch["tgt_depth"].to(device)       # (B,1,Hd,Wd)

            pred = model(src_imgs, src_depth, src_pointmap)  # ← 新接口 (B,3,H,W)

            # --- 确保 depth 的分辨率和 pred 对齐 ---
            Hd, Wd = tgt_depth.shape[-2:]
            H, W = pred.shape[-2:]
            if (Hd, Wd) != (H, W):
                tgt_depth = F.interpolate(
                    tgt_depth, size=(H, W), mode="nearest"
                )

            # --- 前景加权 L1 损失 ---
            loss = compute_fg_bg_loss(pred, tgt_img, tgt_depth)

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

                    # 顺便也存一份“未经拉伸”的原始对比图，方便做对照
                    out_dir = "view_decoder_vis_raw"
                    os.makedirs(out_dir, exist_ok=True)
                    pred_vis = pred[0].clamp(0, 1)
                    tgt_vis = tgt_img[0].clamp(0, 1)
                    save_image(
                        torch.stack([pred_vis, tgt_vis], dim=0),
                        os.path.join(
                            out_dir, f"ep{epoch:02d}_st{global_step:05d}.png"),
                        nrow=2,
                    )
        # 每个 epoch 结束后，加在 print 下面
        ckpt_dir = "checkpoints_view_decoder"
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            model.state_dict(),
            os.path.join(ckpt_dir, f"viewdec_epoch{epoch:02d}.pth")
        )

        # 每个 epoch 结束打印一次
        print(f"[Epoch {epoch:02d}] last batch L1 = {loss.item():.4f}")


if __name__ == "__main__":
    # Windows 默认就是 spawn，一般不需要手动 set_start_method
    main()
