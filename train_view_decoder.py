# train_view_decoder.py
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import DepthAwareViewDecoder

# ----------------- 一些简单的超参数（按需改） -----------------
# ZJU Mocap 数据路径（保持和你之前的一致，必要时自己改）
ZJU_ROOT = r"F:\datasets\ZJU_MoCap\data\zju_mocap"
SUBJECT = "CoreView_387"

BATCH_SIZE = 4
NUM_WORKERS = 4
EPOCHS = 10

NUM_SRC_VIEWS = 3
FRAME_SUBSAMPLE = 2

OUT_DIR = "runs/view_decoder_depthaware"
CKPT_DIR = os.path.join(OUT_DIR, "ckpts")
DEBUG_DIR = os.path.join(OUT_DIR, "debug")
DEBUG_EVERY = 200  # 每多少 step 存一次 debug 图，-1 表示不存


def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


@torch.no_grad()
def save_debug(pred: torch.Tensor,
               tgt: torch.Tensor,
               epoch: int,
               step: int,
               out_dir: str):
    """
    保存 pred|tgt 拼接图方便肉眼观察。
    pred / tgt: (B,3,H,W)
    """
    ensure_dir(out_dir)

    pred0 = pred[0].clamp(0, 1)
    tgt0 = tgt[0].clamp(0, 1)

    cat = torch.cat([pred0, tgt0], dim=-1)  # (3,H,2W)
    save_path = os.path.join(out_dir, f"ep{epoch:02d}_st{step:05d}.png")
    save_image(cat, save_path)
    print(f"[debug] saved {save_path}")


def compute_fg_bg_loss(pred: torch.Tensor,
                       tgt_rgb: torch.Tensor,
                       tgt_depth: torch.Tensor,
                       tgt_conf: torch.Tensor,
                       fg_percent: float = 0.3,
                       bg_weight: float = 0.1):
    """
    带「前景偏置」的 L1：

    pred:      (B,3,H,W)
    tgt_rgb:   (B,3,H,W)
    tgt_depth: (B,1,Hd,Wd)
    tgt_conf:  (B,1,Hd,Wd)
    """
    B, C, H, W = pred.shape
    _, _, Hd, Wd = tgt_depth.shape

    if (Hd, Wd) != (H, W):
        tgt_depth = F.interpolate(tgt_depth, size=(H, W), mode="nearest")
        tgt_conf = F.interpolate(tgt_conf, size=(H, W), mode="nearest")

    diff = torch.abs(pred - tgt_rgb)  # (B,3,H,W)

    eps = 1e-6
    total_fg = pred.new_tensor(0.0)
    total_bg = pred.new_tensor(0.0)

    for b in range(B):
        depth_b = tgt_depth[b, 0]  # (H,W)
        conf_b = tgt_conf[b, 0]    # (H,W)

        valid = (depth_b > 0) & (conf_b > 0.0)
        if valid.sum() == 0:
            # 所有 depth 都无效 => 普通 L1
            total_fg = total_fg + diff[b].mean()
            continue

        depth_valid = depth_b[valid]
        d_min = depth_valid.min()
        d_max = depth_valid.max()
        thresh = d_min + fg_percent * (d_max - d_min + eps)

        fg_mask = (depth_b <= thresh) & valid
        bg_mask = valid & (~fg_mask)

        fg_mask_f = fg_mask.float().unsqueeze(0)  # (1,H,W)
        bg_mask_f = bg_mask.float().unsqueeze(0)

        diff_b = diff[b]  # (3,H,W)

        fg_sum = (diff_b * fg_mask_f).sum()
        fg_norm = fg_mask_f.sum() * C + eps
        fg_loss = fg_sum / fg_norm

        bg_sum = (diff_b * bg_mask_f).sum()
        bg_norm = bg_mask_f.sum() * C + eps
        bg_loss = bg_sum / bg_norm

        total_fg = total_fg + fg_loss
        total_bg = total_bg + bg_loss

    total_fg = total_fg / B
    total_bg = total_bg / B
    total = total_fg + bg_weight * total_bg
    return total, total_fg, total_bg


def main():
    ensure_dir(OUT_DIR)
    ensure_dir(CKPT_DIR)
    ensure_dir(DEBUG_DIR)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[info] device = {device}")

    # ----------------- Dataset & DataLoader -----------------
    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        subject=SUBJECT,
        num_src_views=NUM_SRC_VIEWS,
        frame_subsample=FRAME_SUBSAMPLE,
    )
    print(f"[ZJUViewSynthDataset] total samples: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    # ----------------- Model & Optimizer -----------------
    model = DepthAwareViewDecoder(in_ch=7, base_ch=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    use_amp = device == "cuda"
    if use_amp:
        scaler = torch.amp.GradScaler("cuda")
    else:
        scaler = None

    global_step = 0
    for epoch in range(EPOCHS):
        model.train()
        running_l1 = 0.0

        for step, batch in enumerate(loader):
            global_step += 1

            src_imgs = batch["src_imgs"].to(device)           # (B,S,3,H,W)
            src_depth = batch["src_depth"].to(device)         # (B,S,1,Hd,Wd)
            src_conf = batch["src_depth_conf"].to(device)     # (B,S,1,Hd,Wd)
            src_pointmap = batch["src_pointmap"].to(device)   # (B,S,3,Hd,Wd)

            tgt_img = batch["tgt_img"].to(device)             # (B,3,H,W)
            tgt_depth = batch["tgt_depth"].to(device)         # (B,1,Hd,Wd)
            tgt_conf = batch["tgt_conf"].to(device)           # (B,1,Hd,Wd)

            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    pred = model(src_imgs, src_depth, src_pointmap, src_conf)
                    loss, loss_fg, loss_bg = compute_fg_bg_loss(
                        pred, tgt_img, tgt_depth, tgt_conf
                    )
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                pred = model(src_imgs, src_depth, src_pointmap, src_conf)
                loss, loss_fg, loss_bg = compute_fg_bg_loss(
                    pred, tgt_img, tgt_depth, tgt_conf
                )
                loss.backward()
                optimizer.step()

            # 监控一个简单的整体 L1
            with torch.no_grad():
                l1_val = torch.mean(torch.abs(pred - tgt_img)).item()
            running_l1 += l1_val

            if (step + 1) % 10 == 0:
                avg_l1 = running_l1 / 10.0
                print(
                    f"Epoch {epoch:02d} | "
                    f"Step {step+1:04d}/{len(loader):04d} "
                    f"L1={avg_l1:.4f} "
                    f"(fg={loss_fg.item():.4f}, bg={loss_bg.item():.4f})"
                )
                running_l1 = 0.0

            if DEBUG_EVERY > 0 and (global_step % DEBUG_EVERY == 0):
                save_debug(pred.detach(), tgt_img,
                           epoch, global_step, DEBUG_DIR)

        # 每个 epoch 末尾存一次 ckpt
        ckpt_path = os.path.join(CKPT_DIR, f"model_ep{epoch+1:02d}.pth")
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            ckpt_path,
        )
        print(f"[info] saved ckpt to {ckpt_path}")


if __name__ == "__main__":
    main()
