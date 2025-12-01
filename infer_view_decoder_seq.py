# infer_view_decoder_seq.py
#
# 功能：
#   给定一个已训练好的 SimpleViewDecoder checkpoint，
#   按“时间顺序”把一整串样本依次解码，
#   存到：
#       view_decoder_vis_raw/  （纯预测帧）
#       view_decoder_vis/      （预测 | GT 拼接）

import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder
from train_view_decoder import ZJU_ROOT  # 直接复用你训练脚本里的路径常量


# 1) 用哪些序列
SEQ_NAMES = [
    "CoreView_390",
    # 以后你想加别的序列，往这里 append 就行
]

# 2) checkpoint 路径（你根据自己保存的位置改）
CKPT_PATH = r"F:\vggt\ckpts\viewdec_best_epoch00.pth"

# 3) 输出目录
OUT_RAW = "view_decoder_vis_raw"
OUT_CAT = "view_decoder_vis"

os.makedirs(OUT_RAW, exist_ok=True)
os.makedirs(OUT_CAT, exist_ok=True)


def tensor_to_img(t: torch.Tensor) -> np.ndarray:
    """
    t: (3,H,W) float32, 范围约在 [0,1]
    return: (H,W,3) uint8, 可直接存 PNG
    """
    t = t.detach().cpu().clamp(0.0, 1.0)
    t = (t * 255.0).to(torch.uint8)
    return t.permute(1, 2, 0).numpy()


def main():
    # ---------- 构建 dataset & dataloader ----------
    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        seq_names=SEQ_NAMES,
        num_src_views=3,      # ZJU 通常是 4 个机位，其中 1 个做 target，其余 3 个做 source
        target_view=0,        # 以第 0 个 camera 为目标视角
        frame_subsample=1,    # 每一帧都用；如果太多可以改成 5 表示每 5 帧取 1 帧
    )

    loader = DataLoader(
        dataset,
        batch_size=1,   # 一次解码一帧，方便按顺序存图
        shuffle=False,  # 不打乱，保持 frame 顺序
        num_workers=0,
    )

    # ---------- 准备模型 ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SimpleViewDecoder().to(device)

    # 加载训练好的权重
    state = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # ---------- 推理并存图 ----------
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            # batch["src_imgs"]:  (1, S, 3, H, W)
            # batch["src_depth"]:(1, S, 1, H, W)
            # batch["tgt_img"]:  (1, 3, H, W)
            src_imgs = batch["src_imgs"].to(device)
            src_depth = batch["src_depth"].to(device)
            tgt_img = batch["tgt_img"].to(device)

            # 模型现在返回 RGB + conf
            pred_rgb, pred_conf = model(
                src_imgs, src_depth)  # (1,3,H,W), (1,1,H,W)

            # 非线形压缩：让高置信更高，低置信更低
            gamma = 2.0
            conf_w = pred_conf ** gamma    # (1,1,H,W)

            # 用 conf 当一个“alpha”，对 RGB 再加权一遍
            pred_rgb_weighted = pred_rgb * conf_w   # (1,3,H,W)

            pred_img = tensor_to_img(pred_rgb_weighted[0])

            tgt_img_np = tensor_to_img(tgt_img[0])  # (H,W,3)

            # 1) 纯预测帧
            Image.fromarray(pred_img).save(
                os.path.join(OUT_RAW, f"{idx:05d}.png")
            )

            # 2) 预测 | GT 拼接
            cat = np.concatenate([pred_img, tgt_img_np], axis=1)
            Image.fromarray(cat).save(
                os.path.join(OUT_CAT, f"{idx:05d}.png")
            )

            # 如果你只想看前 N 帧，可以加个 break：
            # if idx > 200:
            #     break


if __name__ == "__main__":
    main()
