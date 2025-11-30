# view_decoder.py
#
# 一个尽量简单、显存友好的“视图解码器”：
# 输入：
#   src_imgs:      (B, S, 3, H, W)
#   src_depth:     (B, S, 1, Hd, Wd)
#   src_pointmap:  (B, S, 3, Hd, Wd)
# 输出：
#   pred:          (B, 3, H, W)  预测目标视图 RGB
#
# 做法：
#   1. 把 (B,S,...) 展平为 (B*S,...)
#   2. 对每个视角，把 (RGB, depth, pointmap) 在通道维拼接 → 7 通道
#   3. 2 层 Conv 提特征 + 2 层 Conv 解码回 3 通道
#   4. 最后在视角维 S 上做平均，得到目标视图预测

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleViewDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        # 通道数：RGB(3) + depth(1) + pointmap(3) = 7
        in_ch = 3 + 1 + 3

        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),  # 输出压到 [0,1]，方便和 ToTensor 的图像对齐
        )

    def forward_single_view(self, imgs, depth, pointmap):
        """
        imgs:      (B*S, 3, H, W)
        depth:     (B*S, 1, Hd, Wd)
        pointmap:  (B*S, 3, Hd, Wd)
        """
        bs, _, H, W = imgs.shape
        _, _, Hd, Wd = depth.shape

        # 如果 depth/pointmap 分辨率和 RGB 不一致，插值到 RGB 分辨率
        if (Hd, Wd) != (H, W):
            depth = F.interpolate(
                depth, size=(H, W), mode="bilinear", align_corners=False
            )
            pointmap = F.interpolate(
                pointmap, size=(H, W), mode="bilinear", align_corners=False
            )

        # 通道拼接：7 通道
        x = torch.cat([imgs, depth, pointmap], dim=1)  # (B*S, 7, H, W)

        feat = self.encoder(x)   # (B*S, 32, H, W)
        out = self.decoder(feat)  # (B*S, 3, H, W), 已在 [0,1]

        return out

    def forward(self, src_imgs, src_depth, src_pointmap):
        """
        src_imgs:      (B, S, 3, H, W)
        src_depth:     (B, S, 1, Hd, Wd)
        src_pointmap:  (B, S, 3, Hd, Wd)

        返回:
            pred:      (B, 3, H, W)
        """
        if src_imgs.dim() != 5:
            raise ValueError(f"src_imgs 维度应为 5，但拿到的是 {src_imgs.shape}")
        if src_depth.dim() != 5:
            raise ValueError(f"src_depth 维度应为 5，但拿到的是 {src_depth.shape}")
        if src_pointmap.dim() != 5:
            raise ValueError(f"src_pointmap 维度应为 5，但拿到的是 {src_pointmap.shape}")

        B, S, C, H, W = src_imgs.shape
        _, _, _, Hd, Wd = src_depth.shape

        # 展平视角维： (B,S,...) -> (B*S,...)
        imgs = src_imgs.reshape(B * S, C, H, W)
        depth = src_depth.reshape(B * S, 1, Hd, Wd)
        pointmap = src_pointmap.reshape(B * S, 3, Hd, Wd)

        # 对每个视角单独跑一遍编码器/解码器
        out = self.forward_single_view(imgs, depth, pointmap)  # (B*S,3,H,W)

        # 还原视角维，再在 S 上做平均
        out = out.view(B, S, 3, H, W)          # (B,S,3,H,W)
        pred = out.mean(dim=1)                 # (B,3,H,W)

        return pred
