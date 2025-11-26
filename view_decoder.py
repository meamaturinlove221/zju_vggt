# view_decoder.py
#
# 一个非常简单的“视图解码器”：
# - 输入：多视角 RGB + depth + pointmap
#   src_imgs:      (B, S, 3, H, W)
#   src_depth:     (B, S, 1, H_d, W_d)
#   src_pointmap:  (B, S, 3, H_d, W_d)
# - 输出：预测的目标视图 RGB
#   pred:          (B, 3, H, W)
#
# 做法：把每个源视角的 (RGB, depth, pointmap) 拼在一起 → 2D Conv 提取特征 →
# 再沿着视角维 S 做平均，得到目标视图的预测。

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
            nn.Sigmoid(),  # 输出强行压到 [0,1]，方便和 ToTensor 的图像对齐
        )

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
        # 注意：这里**只允许 5 维**，就是 (B, S, C, H, W)
        B, S, C, H, W = src_imgs.shape

        # src_depth 也应该是 5 维：
        # (B, S, 1, H_d, W_d)
        if src_depth.dim() != 5:
            raise ValueError(
                f"src_depth 应该是 5 维 (B,S,1,Hd,Wd)，但现在是 {src_depth.shape}")

        if src_pointmap.dim() != 5:
            raise ValueError(
                f"src_pointmap 应该是 5 维 (B,S,3,Hd,Wd)，但现在是 {src_pointmap.shape}")

        _, _, _, H_d, W_d = src_depth.shape

        # ---------- 展平视角维度 ----------
        # 把 (B,S,...) 变成 (B*S,...)
        imgs = src_imgs.reshape(B * S, C, H, W)          # (B*S, 3, H, W)
        depth = src_depth.reshape(B * S, 1, H_d, W_d)    # (B*S, 1, H_d, W_d)
        pm = src_pointmap.reshape(B * S, 3, H_d, W_d)    # (B*S, 3, H_d, W_d)

        # ---------- 把 depth / pointmap resize 到 RGB 的分辨率 ----------
        if (H_d, W_d) != (H, W):
            depth = F.interpolate(depth, size=(H, W),
                                  mode="bilinear", align_corners=False)
            pm = F.interpolate(pm, size=(H, W),
                               mode="bilinear", align_corners=False)

        # ---------- 通道拼接 ----------
        x = torch.cat([imgs, depth, pm], dim=1)          # (B*S, 7, H, W)

        # ---------- 编码 & 解码 ----------
        feat = self.encoder(x)                           # (B*S, 64, H, W)
        # (B*S, 3, H, W), 已在 [0,1]
        out = self.decoder(feat)

        # ---------- 还原 B、视角维度，并聚合视角 ----------
        out = out.view(B, S, 3, H, W)                    # (B, S, 3, H, W)
        pred = out.mean(dim=1)                           # 简单做平均 → (B, 3, H, W)

        return pred
