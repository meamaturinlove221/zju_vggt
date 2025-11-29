# train_view_decoder.py
#
# 简单版 ZJU 视图解码训练脚本：
# - 不依赖任何 "tgt_conf" / "depth_conf"，避免 KeyError；
# - 只用 depth 做前景 / 背景加权 L1；
# - 接口跟你现在的 ZJUViewSynthDataset / SimpleViewDecoder 一致：
#   src_imgs     : (B,S,3,H,W)
#   src_depth    : (B,S,1,Hd,Wd)
#   src_pointmap : (B,S,3,Hd,Wd)
#   tgt_img      : (B,3,H,W)
#   tgt_depth    : (B,1,Hd,Wd)

import os
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder


# ====== ZJU 数据根目录 ======
ZJU_ROOT = r"F:\datasets\ZJU_MoCap\data\zju_mocap"


# ====== 可视化：对 pred 做对比度拉伸，方便肉眼看 ======
def save_debug(pred, tgt, step, out_dir="debug_vis"):
    """
    pred, tgt: (B,3,H,W)，数值大致在 [0,1]
    对 pred 做 min-max 拉伸到 [0,1]，避免看起来一片灰。
    """
    os.makedirs(out_dir, exist_ok=True)

    # 只存第 0 张
    p = pred[0].detach().cpu()  # (3,H,W)
    t = tgt[0].detach().cpu()   # (3,H,W)

    p = p.permute(1, 2, 0).numpy()  # (H,W,3)
    t = t.permute(1, 2, 0).numpy()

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


# ====== 损失：只用 depth 做前景/背景加权 ======
def compute_fg_bg_loss(pred, tgt_img, tgt_depth):
    """
    pred, tgt_img: (B,3,H,W)
    tgt_depth    : (B,1,H,W)，>0 表示有几何

    对每张图：
      1. 只看 depth>0 的 valid 区域；
      2. 在 valid depth 里取“最靠近相机的 30%”当前景，其余当前景背景；
      3. 前景权重 1.0，背景 0.1。
    """
    device = pred.device
    B, C, H, W = pred.shape
    diff = torch.abs(pred - tgt_img)  # (B,3,H,W)
    eps = 1e-6

    total_loss = torch.tensor(0.0, device=device)

    for b in range(B):
        depth_b = tgt_depth[b, 0]          # (H,W)
        valid = depth_b > 0                # 有深度的区域

        # 没有有效 depth，退化成普通 L1
        if valid.sum() == 0:
            total_loss = total_loss + diff[b].mean()
            continue

        depth_valid = depth_b[valid]
        d_min = depth_valid.min()
        d_max = depth_valid.max()

        # depth 越小越靠近相机 → “最近 30%”当前景
        thresh = d_min + 0.3 * (d_max - d_min)

        fg_mask = (depth_b <= thresh) & valid   # 前景
        bg_mask = valid & (~fg_mask)           # 其余 valid 区域当前景

        fg = fg_mask.float().unsqueeze(0)      # (1,H,W)
        bg = bg_mask.float().unsqueeze(0)      # (1,H,W)

        diff_b = diff[b]                       # (3,H,W)

        fg_loss = (diff_b * fg).sum() / (fg.sum() * C + eps)
        bg_loss = (diff_b * bg).sum() / (bg.sum() * C + eps)

        total_loss = total_loss + (1.0 * fg_loss + 0.1 * bg_loss)

    return total_loss / B


def main():
    # ====== 1) DataSet & DataLoader ======
    dataset = ZJUViewSynthDataset(
        ZJU_ROOT,
        ["CoreView_390"],
        num_src_views=4,   # 先用单源视角，跑通为第一优先级
    )

    loader = DataLoader(
        dataset,
        batch_size=4,      # 16G 显存 + 我们这个小 UNet，batch=1 足够；
                           # 后面想提速再调大
        shuffle=True,
        num_workers=2,     # Windows 建议先 0，稳定了再改
        pin_memory=True,
    )

    # ====== 2) 模型 & 优化器 ======
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device = {device}")
    model = SimpleViewDecoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 20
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

            B, S, C, H, W = src_imgs.shape

            # ---- 把 depth / pointmap resize 成和 RGB 一样大 ----
            Hd, Wd = src_depth.shape[-2:]
            if (Hd, Wd) != (H, W):
                src_depth = F.interpolate(
                    src_depth.view(B * S, 1, Hd, Wd),
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False,
                ).view(B, S, 1, H, W)
                src_pointmap = F.interpolate(
                    src_pointmap.view(B * S, 3, Hd, Wd),
                    size=(H, W),
                    mode="bilinear",
                    align_corners=False,
                ).view(B, S, 3, H, W)

            # tgt_depth 也对齐到 (H,W)
            Hd_t, Wd_t = tgt_depth.shape[-2:]
            if (Hd_t, Wd_t) != (H, W):
                tgt_depth = F.interpolate(
                    tgt_depth,
                    size=(H, W),
                    mode="nearest",  # 深度不插值成小数，nearest 稳一点
                )

            # ====== 前向 ======
            pred = model(src_imgs, src_depth, src_pointmap)  # (B,3,H,W)

            # ====== 损失 ======
            loss = compute_fg_bg_loss(pred, tgt_img, tgt_depth)

            # debug：看看输出范围
            if epoch == 0 and step < 3:
                print(
                    f"[debug] step {step} "
                    f"pred range=({pred.min().item():.4f}, {pred.max().item():.4f}), "
                    f"tgt range=({tgt_img.min().item():.4f}, {tgt_img.max().item():.4f})"
                )

            # ====== 反向 & 更新 ======
            opt.zero_grad()
            loss.backward()
            opt.step()

            running_loss += loss.item()
            global_step += 1

            # 每 10 step 打一次 log
            if (step + 1) % 10 == 0:
                avg = running_loss / 10
                print(
                    f"Epoch {epoch:02d} | Step {step+1:04d}/{len(loader):04d} "
                    f"L1={avg:.4f}"
                )
                running_loss = 0.0

            # 每隔若干 step 存一对 pred/tgt 图
            if global_step % 200 == 0:
                with torch.no_grad():
                    save_debug(pred, tgt_img, global_step)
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

        # ====== 每个 epoch 存一次模型 ======
        ckpt_dir = "checkpoints_view_decoder"
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(
            model.state_dict(),
            os.path.join(ckpt_dir, f"viewdec_epoch{epoch:02d}.pth"),
        )
        print(f"[Epoch {epoch:02d}] last batch L1 = {loss.item():.4f}")


if __name__ == "__main__":
    main()
