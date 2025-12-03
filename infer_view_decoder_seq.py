# infer_view_decoder_seq.py
#
# 功能：
#   - 用训练好的 SimpleViewDecoder（rgb + conf）对一条或多条 ZJU 序列逐帧解码；
#   - 对每帧：
#       * 输出未加权预测图 pred_naive
#       * 输出 conf^gamma 加权后的预测图 pred_conf_weighted
#       * 输出 (pred_conf_weighted | GT) 的横向拼接对照图
#
#   输出目录：
#       view_decoder_vis_naive/    : 纯预测帧（没用 conf）
#       view_decoder_vis_raw/      : conf 加权后的预测帧（推荐你看这个）
#       view_decoder_vis/          : (conf 加权预测 | GT) 拼接图

import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader

from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import GeomViewDecoder
from train_view_decoder import ZJU_ROOT  # 直接复用路径常量


# 你想看的序列
SEQ_NAMES = [
    "CoreView_390",
    # 可以加更多
]

# 换成你实际训练出的 best checkpoint
CKPT_PATH = r"ckpts\viewdec_best_epoch02.pth"

OUT_NAIVE = "view_decoder_vis_naive"
OUT_RAW = "view_decoder_vis_raw"
OUT_CAT = "view_decoder_vis"

os.makedirs(OUT_NAIVE, exist_ok=True)
os.makedirs(OUT_RAW,   exist_ok=True)
os.makedirs(OUT_CAT,   exist_ok=True)


def tensor_to_img(t: torch.Tensor) -> np.ndarray:
    """
    t: (3,H,W) float, 约在 [0,1]
    返回 (H,W,3) uint8，可直接存 PNG
    """
    t = t.detach().cpu().clamp(0.0, 1.0)
    t = (t * 255.0).to(torch.uint8)
    return t.permute(1, 2, 0).numpy()


def main():
    # ---------- 1) Dataset / Loader ----------
    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        seq_names=SEQ_NAMES,
        num_src_views=3,
        frame_subsample=1,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,   # 不打乱，保证帧顺序
        num_workers=0,
    )

    # ---------- 2) 模型 & checkpoint ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = GeomViewDecoder().to(device)
    print(">>> Using checkpoint:", CKPT_PATH)
    state = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # conf 压制的指数，越大鬼影越淡（可以自己试 1.0 / 2.0 / 3.0）
    gamma = 3.0

    # ---------- 3) 逐帧推理 & 存图 ----------
    with torch.no_grad():
        for idx, batch in enumerate(loader):
            src_imgs = batch["src_imgs"].to(device)
            src_depth = batch["src_depth"].to(device)
            src_depth_conf = batch["src_depth_conf"].to(device)
            src_pointmap = batch["src_pointmap"].to(device)
            tgt_img = batch["tgt_img"].to(device)

            pred_rgb, pred_conf = model(
                src_imgs, src_depth, src_depth_conf, src_pointmap
            )

            # 1) 纯预测（不考虑 conf）
            pred_naive = tensor_to_img(pred_rgb[0])            # (H,W,3)

            # 2) 用 conf^gamma 当权重，把不确定区域压暗
            conf_w = pred_conf ** gamma                        # (1,1,H,W)
            pred_rgb_weighted = pred_rgb * conf_w              # (1,3,H,W)
            pred_weighted = tensor_to_img(pred_rgb_weighted[0])

            # 3) GT
            tgt_img_np = tensor_to_img(tgt_img[0])

            # --- 保存 ---
            # 3.1 纯预测帧（没用 conf）
            Image.fromarray(pred_naive).save(
                os.path.join(OUT_NAIVE, f"{idx:05d}.png")
            )

            # 3.2 conf 加权后的预测帧
            Image.fromarray(pred_weighted).save(
                os.path.join(OUT_RAW, f"{idx:05d}.png")
            )

            # 3.3 (conf 加权预测 | GT) 拼接
            cat = np.concatenate([pred_weighted, tgt_img_np], axis=1)
            Image.fromarray(cat).save(
                os.path.join(OUT_CAT, f"{idx:05d}.png")
            )

            # 只想看前 N 帧可以解开：
            # if idx >= 300:
            #     break


if __name__ == "__main__":
    main()
