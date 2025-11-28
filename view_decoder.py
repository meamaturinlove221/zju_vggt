# view_decoder.py
#
# 简单几何引导的“视图解码器”：
# - 输入：多视角 RGB + depth + pointmap
#   src_imgs:      (B, S, 3, H, W)
#   src_depth:     (B, S, 1, H_d, W_d)
#   src_pointmap:  (B, S, 3, H_d, W_d)
# - 输出：预测的目标视图 RGB
#   pred:          (B, 3, H, W)
#
# 升级点：
#   1. 不再简单对 S 维做 mean，而是从 feature 里预测 per-view 权重，
#      在 S 维做 softmax → 加权平均（哪一视角更靠谱，模型自己学）。

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleViewDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        # 通道数：RGB(3) + depth(1) + pointmap(3) = 7
        in_ch = 3 + 1 + 3

        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),  # 输出压到 [0,1]
        )

        # 新增：从 feature 里预测“该视角的重要性”
        self.weight_head = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, src_imgs, src_depth, src_pointmap):
        """
        Args:
            src_imgs:      (B, S, 3, H, W)
            src_depth:     (B, S, 1, H_d, W_d)
            src_pointmap:  (B, S, 3, H_d, W_d)

        Returns:
            pred:          (B, 3, H, W)
        """
        # ---------- 形状拆解 ----------
        B, S, C, H, W = src_imgs.shape

        if src_depth.dim() != 5:
            raise ValueError(
                f"src_depth 应该是 5 维 (B,S,1,Hd,Wd)，但现在是 {src_depth.shape}"
            )

        if src_pointmap.dim() != 5:
            raise ValueError(
                f"src_pointmap 应该是 5 维 (B,S,3,Hd,Wd)，但现在是 {src_pointmap.shape}"
            )

        _, _, _, H_d, W_d = src_depth.shape

        # ---------- 展平视角维度 ----------
        # (B,S,...) → (B*S,...)
        imgs = src_imgs.reshape(B * S, C, H, W)           # (B*S,3,H,W)
        depth = src_depth.reshape(B * S, 1, H_d, W_d)     # (B*S,1,Hd,Wd)
        pm = src_pointmap.reshape(B * S, 3, H_d, W_d)     # (B*S,3,Hd,Wd)

        # ---------- 把 depth / pointmap resize 到 RGB 的分辨率 ----------
        if (H_d, W_d) != (H, W):
            # depth 用 nearest，防止边界被平滑掉
            depth = F.interpolate(depth, size=(H, W), mode="nearest")
            # pointmap 用 bilinear
            pm = F.interpolate(pm, size=(H, W),
                               mode="bilinear", align_corners=False)

        # ---------- 通道拼接 ----------
        x = torch.cat([imgs, depth, pm], dim=1)           # (B*S,7,H,W)

        # ---------- 编码 ----------
        feat = self.encoder(x)                            # (B*S,64,H,W)

        # ---------- 解码出 RGB ----------
        rgb = self.decoder(feat)                          # (B*S,3,H,W)

        # ---------- 从 feat 预测每个视角的权重 ----------
        w_raw = self.weight_head(feat)                    # (B*S,1,H,W)

        # 还原 B、S
        rgb = rgb.view(B, S, 3, H, W)                     # (B,S,3,H,W)
        w_raw = w_raw.view(B, S, 1, H, W)                 # (B,S,1,H,W)

        # 在 S 维上做 softmax → 每个像素位置，多视角权重和为 1
        w = F.softmax(w_raw, dim=1)                       # (B,S,1,H,W)

        # 加权求和得到预测图
        pred = (rgb * w).sum(dim=1)                       # (B,3,H,W)

        return pred
