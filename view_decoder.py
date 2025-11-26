# view_decoder.py
#
# 一个非常简单的视图合成 Decoder：
# - 输入：
#   src_imgs:  (B, S, 3, H, W)
#   src_depth: (B, S, 1, Hd, Wd)  （Hd,Wd 可以 != H,W）
# - 做法：
#   1) 如果深度分辨率和图像不同，先双线性插值到 (H,W)
#   2) 每个 source view 把 RGB+Depth 拼成 (B*S, 4, H, W)
#   3) 用一个小 U-Net 风格的编码器-解码器处理
#   4) 在中间 feature 上对 S 个视角做平均，得到 (B, C, h, w)
#   5) 解码出目标视角图像 (B, 3, H, W)

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleViewDecoder(nn.Module):
    def __init__(self, in_channels: int = 4, base_channels: int = 64):
        """
        Args:
            in_channels: 输入通道数，RGB(3) + depth(1) = 4
            base_channels: backbone 的基础通道数
        """
        super().__init__()

        # ---- Encoder ----
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.down1 = nn.Conv2d(
            base_channels, base_channels * 2, kernel_size=4, stride=2, padding=1
        )  # H/2

        self.enc2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels *
                      2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.down2 = nn.Conv2d(
            base_channels * 2, base_channels * 4, kernel_size=4, stride=2, padding=1
        )  # H/4

        self.enc3 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 4, base_channels *
                      4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # ---- Decoder ----
        self.up1 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, kernel_size=4, stride=2, padding=1
        )  # H/2
        self.dec1 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 2, base_channels *
                      2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, kernel_size=4, stride=2, padding=1
        )  # H
        self.dec2 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, 3, kernel_size=1),
            nn.Sigmoid(),  # 和 torchvision.transforms.ToTensor() 的 [0,1] 对齐
        )

    def forward(self, src_imgs: torch.Tensor, src_depth: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src_imgs:  (B, S, 3, H, W)
            src_depth: (B, S, 1, Hd, Wd)
        Returns:
            pred: (B, 3, H, W) 预测的目标视角图
        """
        # ---- 基本形状检查 ----
        B, S, C, H, W = src_imgs.shape
        Bd, Sd, Cd, Hd, Wd = src_depth.shape

        assert B == Bd and S == Sd, f"Batch / view 维度不一致: imgs {src_imgs.shape}, depth {src_depth.shape}"
        assert C == 3, f"期望 RGB 通道数为 3, 实际为 {C}"
        assert Cd == 1, f"期望 depth 通道数为 1, 实际为 {Cd}"

        # ---- 如果深度分辨率和图像不同，先插值到图像大小 ----
        if (Hd, Wd) != (H, W):
            src_depth = F.interpolate(
                src_depth.view(B * S, 1, Hd, Wd),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            ).view(B, S, 1, H, W)

        # ---- 展平视角维度，拼接 RGB + depth ----
        src_imgs = src_imgs.view(B * S, 3, H, W)
        src_depth = src_depth.view(B * S, 1, H, W)

        x = torch.cat([src_imgs, src_depth], dim=1)  # (B*S, 4, H, W)

        # ---- Encoder ----
        x = self.enc1(x)   # (B*S, C, H, W)
        x = self.down1(x)  # (B*S, 2C, H/2, W/2)
        x = self.enc2(x)   # (B*S, 2C, H/2, W/2)
        x = self.down2(x)  # (B*S, 4C, H/4, W/4)
        x = self.enc3(x)   # (B*S, 4C, H/4, W/4)

        # ---- 在 feature 上聚合多个视角 ----
        Bs, Cfeat, h, w = x.shape
        assert Bs == B * S
        x = x.view(B, S, Cfeat, h, w).mean(dim=1)  # (B, Cfeat, h, w)

        # ---- Decoder ----
        x = self.up1(x)    # (B, 2C, H/2, W/2)
        x = self.dec1(x)   # ...
        x = self.up2(x)    # (B, C, H, W)
        x = self.dec2(x)   # (B, 3, H, W), [0,1]

        return x
