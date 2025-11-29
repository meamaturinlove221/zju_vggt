# view_decoder.py
#
# 一个简单的几何引导“视图解码器”：
# - 输入：多视角 RGB + depth + pointmap
#   src_imgs:      (B, S, 3, H, W)
#   src_depth:     (B, S, 1, H_d, W_d)
#   src_pointmap:  (B, S, 3, H_d, W_d)
# - 输出：预测的目标视图 RGB
#   pred:          (B, 3, H, W)
#
# 做法：
#   1. 把每个源视角的 (RGB, depth, pointmap) 拼成一个 7 通道输入；
#   2. 用一个很小的 2D CNN 提特征；
#   3. 再从特征里预测每个视角的“可信度权重”，在视角维 S 上做加权平均。

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleViewDecoder(nn.Module):
    def __init__(self):
        super().__init__()

        # RGB(3) + depth(1) + pointmap(3) = 7 个通道
        in_ch = 3 + 1 + 3

        # 一个非常小的 encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # 对特征做两层卷积，输出 3 通道 RGB
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),  # 压到 [0,1]，方便和 ToTensor 的图像对齐
        )

        # 用 1×1 conv 从 feature 预测每个视角的“权重图”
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
        if src_imgs.dim() != 5:
            raise ValueError(
                f"src_imgs 维度应该是 5 (B,S,3,H,W)，现在是 {src_imgs.shape}"
            )
        if src_depth.dim() != 5:
            raise ValueError(
                f"src_depth 维度应该是 5 (B,S,1,Hd,Wd)，现在是 {src_depth.shape}"
            )
        if src_pointmap.dim() != 5:
            raise ValueError(
                f"src_pointmap 维度应该是 5 (B,S,3,Hd,Wd)，现在是 {src_pointmap.shape}"
            )

        B, S, C, H, W = src_imgs.shape
        _, _, _, H_d, W_d = src_depth.shape

        # (B,S,...) → (B*S,...)
        imgs = src_imgs.reshape(B * S, C, H, W)            # (B*S,3,H,W)
        depth = src_depth.reshape(B * S, 1, H_d, W_d)      # (B*S,1,H_d,W_d)
        pm = src_pointmap.reshape(B * S, 3, H_d, W_d)      # (B*S,3,H_d,W_d)

        # 如果 depth/pointmap 分辨率和 RGB 不一样，做一次双线性插值
        if (H_d, W_d) != (H, W):
            depth = F.interpolate(
                depth, size=(H, W), mode="bilinear", align_corners=False
            )
            pm = F.interpolate(
                pm, size=(H, W), mode="bilinear", align_corners=False
            )

        # 通道拼接：7 通道输入
        x = torch.cat([imgs, depth, pm], dim=1)            # (B*S,7,H,W)

        # 提特征
        feat = self.encoder(x)                             # (B*S,64,H,W)

        # 预测每个视角自己的 RGB
        rgb = self.decoder(feat)                           # (B*S,3,H,W)

        # 预测权重：先得到 (B*S,1,H,W)，再 reshape 回 (B,S,1,H,W)
        w = self.weight_head(feat)                         # (B*S,1,H,W)
        w = w.view(B, S, 1, H, W)                          # (B,S,1,H,W)

        # 把 RGB 也 reshape 回 (B,S,3,H,W)
        rgb = rgb.view(B, S, 3, H, W)                      # (B,S,3,H,W)

        # 在视角维 S 上做 softmax → 权重和为 1
        w = torch.softmax(w, dim=1)                        # (B,S,1,H,W)

        # 加权求和，得到最终预测图
        pred = (rgb * w).sum(dim=1)                        # (B,3,H,W)

        return pred
