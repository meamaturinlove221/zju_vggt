# train_view_decoder.py

import os
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision.models import vgg16
import torch.nn.functional as F
from torch.utils.data import DataLoader

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import GeomViewDecoder


# ====== 你本地 ZJU 数据路径 ======
ZJU_ROOT = r"F:\datasets\ZJU_MoCap\data\zju_mocap"


class VGGPerceptualLoss(nn.Module):
    """
    一个简单的感知损失：用 VGG16 前几层特征做 L1。
    只用来度量纹理/结构，不参与训练。
    """

    def __init__(self):
        super().__init__()
        # 新版 torchvision 用 weights="DEFAULT"，老版用 pretrained=True 也行
        vgg = vgg16(weights="DEFAULT").features
        # 取到 relu3_3 左右，足够 low-level 纹理
        self.slice = nn.Sequential(*list(vgg.children())[:16])
        for p in self.slice.parameters():
            p.requires_grad = False

    def forward(self, pred, target):
        # pred, target: (B,3,H,W), 范围 [0,1]
        feat_p = self.slice(pred)
        feat_t = self.slice(target)
        return F.l1_loss(feat_p, feat_t)


# ====== 可视化函数：存训练过程中的 debug 图 ======
def save_debug(pred_rgb, tgt, step, out_dir="debug_viewdec"):
    """
    把当前 batch 中第 1 张样本的预测 / GT 存成 png，方便肉眼看效果。

    pred_rgb: (B, 3, H, W)
    tgt:      (B, 3, H, W)
    """
    os.makedirs(out_dir, exist_ok=True)

    pred = pred_rgb.detach().cpu().clamp(0, 1)[0]  # (3,H,W)
    tgt = tgt.detach().cpu().clamp(0, 1)[0]

    pred_img = (pred * 255).permute(1, 2, 0).byte().numpy()  # (H,W,3) uint8
    tgt_img = (tgt * 255).permute(1, 2, 0).byte().numpy()

    Image.fromarray(pred_img).save(
        os.path.join(out_dir, f"pred_step{step:06d}.png"))
    Image.fromarray(tgt_img).save(
        os.path.join(out_dir, f"tgt_step{step:06d}.png"))

    cat = np.concatenate([pred_img, tgt_img], axis=1)
    Image.fromarray(cat).save(os.path.join(out_dir, f"cat_step{step:06d}.png"))


# ====== 训练主函数 ======
def main():
    # ---------- 1) 构建数据集 & DataLoader ----------
    #
    # 注意：这里严格按你贴出来的 __init__ 签名来写：
    # ZJUViewSynthDataset(root, seq_names, num_src_views=3, frame_subsample=1)
    seq_names = [
        "CoreView_390",
        # 想多训几个就在这里加，例如：
        # "CoreView_377",
        # "CoreView_386",
    ]

    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        seq_names=seq_names,
        num_src_views=3,
        frame_subsample=1,
    )

    loader = DataLoader(
        dataset,
        batch_size=3,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    print(f"[info] num_batches per epoch = {len(loader)}")

    # ---------- 2) 模型 & 优化器 ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GeomViewDecoder().to(device)

    percep_loss_fn = VGGPerceptualLoss().to(device)
    lambda_percep = 0.05  # 先用一个保守权重，后面可调大到 0.1

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )

    num_epochs = 1500
    os.makedirs("ckpts", exist_ok=True)
    best_mean_loss = float("inf")
    global_step = 0

    # 判断 “有没有明显变好” 的最小改善量
    min_improve = 1e-4
    epochs_no_improve = 0
    max_patience = 3

    # confidence 正则的权重
    lambda_conf = 0.01

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for step, batch in enumerate(loader):
            # 来自你 Dataset 的 key
            src_imgs = batch["src_imgs"].to(device)          # (B,S,3,H,W)
            src_depth = batch["src_depth"].to(device)        # (B,S,1,Hd,Wd)
            src_depth_conf = batch["src_depth_conf"].to(
                device)  # (B,S,1,Hd,Wd)
            src_pointmap = batch["src_pointmap"].to(device)  # (B,S,3,Hd,Wd)
            tgt_img = batch["tgt_img"].to(device)            # (B,3,H,W)

            optimizer.zero_grad()
            pred_rgb, pred_conf = model(
                src_imgs, src_depth, src_depth_conf, src_pointmap
            )  # (B,3,H,W), (B,1,H,W)

            # 1) 重建误差：对 RGB 做 L1
            recon_loss = F.l1_loss(pred_rgb, tgt_img)

            # 2) 感知损失：鼓励结构/纹理对齐
            loss_percep = percep_loss_fn(pred_rgb, tgt_img)

            # 3) confidence 正则：惩罚 0.5
            conf_reg = (pred_conf * (1.0 - pred_conf)).mean()

            loss = recon_loss + lambda_conf * conf_reg + lambda_percep * loss_percep

            loss.backward()
            optimizer.step()

            global_step += 1
            epoch_loss += loss.item()

            # 增加log打点
            if global_step % 10 == 0:
                print(
                    f"[epoch {epoch:02d} step {global_step:06d} (inner {step:04d})] "
                    f"loss={loss.item():.4f}"
                )

            if global_step % 200 == 0:
                print(
                    f"[epoch {epoch:02d} step {global_step:06d}] "
                    f"loss = {loss.item():.4f} "
                    f"(recon={recon_loss.item():.4f}, "
                    f"percep={loss_percep.item():.4f}, "
                    f"conf_reg={conf_reg.item():.4f})"
                )
                pr_min = float(pred_rgb.min().item())
                pr_max = float(pred_rgb.max().item())
                tg_min = float(tgt_img.min().item())
                tg_max = float(tgt_img.max().item())
                print(
                    f"[debug] step {global_step} "
                    f"pred range=({pr_min:.4f}, {pr_max:.4f}), "
                    f"tgt range=({tg_min:.4f}, {tg_max:.4f})"
                )

                save_debug(pred_rgb, tgt_img, global_step,
                           out_dir="debug_viewdec")

        # ---------- 每个 epoch 结束后统计 mean loss ----------
        mean_loss = epoch_loss / len(loader)
        print(f"[Epoch {epoch:02d}] mean L1+reg = {mean_loss:.4f}")

        # ---------- checkpoint 逻辑 ----------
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

            # 想要 early stop 的话可以解开：
            # if epochs_no_improve >= max_patience:
            #     print("  -> 连续几轮没变好，认为基本收敛，可以停了")
            #     break


if __name__ == "__main__":
    main()
