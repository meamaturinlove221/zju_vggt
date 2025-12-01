# train_view_decoder.py

import os
from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder

from torch.utils.data import DataLoader
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

# 你本地的 ZJU 数据路径
ZJU_ROOT = r"F:\datasets\ZJU_MoCap\data\zju_mocap"


# ----------------- 可视化函数 -----------------
def save_debug(pred, tgt, step, out_dir="debug_viewdec"):
    """
    把当前 batch 中第 1 张样本的预测 / GT 存成 png，方便肉眼看效果。

    pred: (B, 3, H, W)
    tgt:  (B, 3, H, W)
    """
    os.makedirs(out_dir, exist_ok=True)

    pred = pred.detach().cpu().clamp(0, 1)[0]  # (3,H,W)
    tgt = tgt.detach().cpu().clamp(0, 1)[0]

    pred_img = (pred * 255).permute(1, 2, 0).byte().numpy()  # (H,W,3) uint8
    tgt_img = (tgt * 255).permute(1, 2, 0).byte().numpy()

    Image.fromarray(pred_img).save(
        os.path.join(out_dir, f"pred_step{step:06d}.png"))
    Image.fromarray(tgt_img).save(
        os.path.join(out_dir, f"tgt_step{step:06d}.png"))

    # 额外拼一张对比图
    cat = np.concatenate([pred_img, tgt_img], axis=1)
    Image.fromarray(cat).save(os.path.join(out_dir, f"cat_step{step:06d}.png"))


# ----------------- 训练主函数 -----------------
def main():
    # 1) 构建数据集 & DataLoader
    #
    # 现在的 ZJUViewSynthDataset 用的是 seq_names，而不是 split
    # 你可以先只训一个序列，比如 CoreView_390
    seq_names = [
        "CoreView_390",
        # 想多训几个就往这里加，比如：
        # "CoreView_377",
        # "CoreView_386",
    ]

    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        seq_names=seq_names,
        num_src_views=3,     # 每个样本用多少 source view
        target_view=0,       # 把哪个 camera 当 target view
        frame_subsample=1,   # 每多少帧取一帧，1 表示全取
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

    # “有没有明显变好”的判定阈值
    min_improve = 1e-4
    epochs_no_improve = 0
    max_patience = 3

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for step, batch in enumerate(loader):
            src_imgs = batch["src_imgs"].to(device)    # (B,S,3,H,W)
            src_depth = batch["src_depth"].to(device)  # (B,S,1,H,W)
            tgt_img = batch["tgt_img"].to(device)      # (B,3,H,W)

            optimizer.zero_grad()

            # 当前版本 SimpleViewDecoder 只返回 RGB
            pred = model(src_imgs, src_depth)          # (B,3,H,W)

            loss = F.l1_loss(pred, tgt_img)

            loss.backward()
            optimizer.step()

            global_step += 1
            epoch_loss += loss.item()

            if global_step % 200 == 0:
                print(
                    f"[epoch {epoch:02d} step {global_step:06d}] "
                    f"loss = {loss.item():.4f}"
                )
                save_debug(pred, tgt_img, global_step, out_dir="debug_viewdec")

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

            # 想要 early stop 的话可以把下面解开
            # if epochs_no_improve >= max_patience:
            #     print("  -> 连续几轮没变好，认为基本收敛，可以停了")
            #     break


if __name__ == "__main__":
    # Windows 下 DataLoader 默认就是 spawn，一般不用手动设
    main()
