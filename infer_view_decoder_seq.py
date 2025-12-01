# infer_view_decoder_seq.py
#
# 功能：
#   用训练好的 SimpleViewDecoder（RGB + confidence），
#   对某几个 ZJU 序列逐帧解码并保存：
#     - view_decoder_vis_raw/  : conf 加权后的预测图（“时间残影”）
#     - view_decoder_vis/      : (conf 加权预测 | GT) 横向拼接对照

import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder
from train_view_decoder import ZJU_ROOT  # 直接复用路径常量


# 想看哪些序列
SEQ_NAMES = [
    "CoreView_390",
    # 需要可以在这里继续加
]

# 训练时保存的 checkpoint 路径
CKPT_PATH = r"ckpts/viewdec_best_epoch00.pth"

OUT_RAW = "view_decoder_vis_raw"
OUT_CAT = "view_decoder_vis"

os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_CAT, exist_ok=True)


def tensor_to_img(t: torch.Tensor) -> np.ndarray:
    """
    t: (3,H,W) float, 约在 [0,1]
    返回 (H,W,3) uint8，可直接存 PNG
    """
    t = t.detach().cpu().clamp(0.0, 1.0)
    t = (t * 255.0).to(torch.uint8)
    return t.permute(1, 2, 0).numpy()


def main():
    # 1) Dataset / Loader：注意不 shuffle，batch_size=1
    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        seq_names=SEQ_NAMES,
        num_src_views=3,
        target_view=0,
        frame_subsample=1,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,   # 按顺序逐帧可视化
        num_workers=0,
    )

    # 2) 模型 & checkpoint
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleViewDecoder().to(device)

    state = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # conf 压制的指数，越大 ghost 越淡
    gamma = 2.0

    # 3) 逐帧推理 & 存图
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            src_imgs = batch["src_imgs"].to(device)    # (1,S,3,H,W)
            src_depth = batch["src_depth"].to(device)  # (1,S,1,H,W)
            tgt_img = batch["tgt_img"].to(device)      # (1,3,H,W)

            # Decoder 返回 RGB + confidence
            pred_rgb, pred_conf = model(
                src_imgs, src_depth)   # (1,3,H,W), (1,1,H,W)

            # 非线形压缩 confidence：让高置信更高、低置信更低
            # 例如：0.9^2 = 0.81（仍然很亮），0.3^2 = 0.09（被压得更暗）
            conf_w = pred_conf ** gamma                        # (1,1,H,W)

            # 用 conf 当 alpha，把不确定区域的颜色压暗，ghost 会淡很多
            pred_rgb_weighted = pred_rgb * conf_w              # (1,3,H,W)

            # 转成图片
            pred_img = tensor_to_img(pred_rgb_weighted[0])     # (H,W,3)
            tgt_img_np = tensor_to_img(tgt_img[0])             # (H,W,3)

            # 1) conf 加权后的预测帧（时间残影风格）
            Image.fromarray(pred_img).save(
                os.path.join(OUT_RAW, f"{idx:05d}.png")
            )

            # 2) 预测 | GT 横向拼接
            cat = np.concatenate([pred_img, tgt_img_np], axis=1)
            Image.fromarray(cat).save(
                os.path.join(OUT_CAT, f"{idx:05d}.png")
            )

            # 只想看前 N 帧可以解开下面：
            # if idx >= 300:
            #     break


if __name__ == "__main__":
    main()
