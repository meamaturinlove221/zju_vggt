# train_view_decoder.py
import os
from torchvision.utils import save_image
from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder

from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F


ZJU_ROOT = r"F:\datasets\ZJU_MoCap\data\zju_mocap"


def main():
    # 1) Dataset & DataLoader
    dataset = ZJUViewSynthDataset(
        ZJU_ROOT,
        ["CoreView_390"],
        num_src_views=3,
    )

    # Windows 下建议先用 num_workers=0，跑通再慢慢加
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        num_workers=0,   # 先设 0，确认没问题再改成 4
        pin_memory=True,
    )

    # 2) 模型 & 优化器
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleViewDecoder().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)

    num_epochs = 10  # test,change 5 to 10

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(loader):          # 改用深度生成前景mask
            src_imgs = batch["src_imgs"].to(device)    # (B,S,3,H,W)
            src_depth = batch["src_depth"].to(device)  # (B,S,1,Hd,Wd)
            tgt_img = batch["tgt_img"].to(device)      # (B,3,H,W)
            tgt_depth = batch["tgt_depth"].to(device)  # (B,1,Hd,Wd)

            pred = model(src_imgs, src_depth)          # (B,3,H,W)

            # --- 确保 depth 的空间分辨率和 pred 对齐 ---
            Hd, Wd = tgt_depth.shape[-2:]
            H, W = pred.shape[-2:]
            if (Hd, Wd) != (H, W):
                import torch.nn.functional as Fnn
                tgt_depth = Fnn.interpolate(
                    tgt_depth, size=(H, W), mode="nearest"
                )

            # --- 用 depth>0 简单当作“看到前景”的 mask ---
            mask = (tgt_depth > 0).float()            # (B,1,H,W)
            eps = 1e-6

            # --- 前景加权 L1 ---
            l1_map = torch.abs(pred - tgt_img)        # (B,3,H,W)
            l1_fg = (l1_map * mask).sum() / (mask.sum() * 3 + eps)

            # 也可以给背景一个很小的权重，防止完全乱来：
            bg_mask = 1.0 - mask
            l1_bg = (l1_map * bg_mask).sum() / (bg_mask.sum() * 3 + eps)

            loss = l1_fg + 0.1 * l1_bg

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
                avg = running_loss / 10
                OUT_DIR = "view_decoder_vis"
                os.makedirs(OUT_DIR, exist_ok=True)
                print(
                    f"Epoch {epoch:02d} | Step {step+1:04d}/{len(loader):04d} "
                    f"L1={avg:.4f}"
                )
                running_loss = 0.0

                if (step + 1) % 50 == 0:
                    avg = running_loss / 50
                    print(
                        f"Epoch {epoch:02d} | Step {step+1:04d}/{len(loader):04d} "
                        f"L1={avg:.4f}"
                    )
                    running_loss = 0.0

                    # 可视化当前 batch 的第 0 个样本
                    with torch.no_grad():
                        # clamp 一下避免奇怪数值
                        pred_vis = pred[0].clamp(0, 1)
                        tgt_vis = tgt_img[0].clamp(0, 1)

                        save_image(
                            torch.stack([pred_vis, tgt_vis], dim=0),
                            os.path.join(
                                OUT_DIR, f"ep{epoch:02d}_it{step+1:04d}.png"),
                            nrow=2,
                        )

        # 每个 epoch 结束打印一次
        print(f"[Epoch {epoch:02d}] last batch L1 = {loss.item():.4f}")


if __name__ == "__main__":
    # 对于某些 PyTorch 版本，可以显式指定 spawn（Windows 默认就是 spawn）
    # torch.multiprocessing.set_start_method("spawn", force=True)
    main()
