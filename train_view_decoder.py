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

    num_epochs = 5

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(loader):
            src_imgs = batch["src_imgs"].to(device)    # (B,S,3,H,W)
            src_depth = batch["src_depth"].to(device)  # (B,S,1,H,W)
            tgt_img = batch["tgt_img"].to(device)      # (B,3,H,W)

            pred = model(src_imgs, src_depth)

            loss = F.l1_loss(pred, tgt_img)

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

        # 每个 epoch 结束打印一次
        print(f"[Epoch {epoch:02d}] last batch L1 = {loss.item():.4f}")


if __name__ == "__main__":
    # 对于某些 PyTorch 版本，可以显式指定 spawn（Windows 默认就是 spawn）
    # torch.multiprocessing.set_start_method("spawn", force=True)
    main()
