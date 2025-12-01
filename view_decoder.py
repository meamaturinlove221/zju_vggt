# view_decoder.py （只放核心的 SimpleViewDecoder）

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleViewDecoder(nn.Module):
    """
    一个非常简单的多视角 → 目标视角 Decoder：

    输入:
        src_imgs:  (B, S, 3, H, W)
        src_depth:(B, S, 1, Hd, Wd)  # Hd, Wd 可以和 H, W 不同

    流程:
        1) depth 双线性插值到和 RGB 一样大小
        2) 拼成 (B*S, 4, H, W)，做一个小 U-Net 编码
        3) 在中间 feature 上对 S 个视角取平均，得到 (B, C, h, w)
        4) 解码回 (B, C, H, W)
        5) out_conv 输出 4 通道：3 个 RGB + 1 个 confidence，分别过 sigmoid

    输出:
        rgb:  (B, 3, H, W),   范围 [0,1]
        conf: (B, 1, H, W),   范围 [0,1]
    """

    def __init__(self, in_channels: int = 4, base_channels: int = 64):
        super().__init__()
        C = base_channels

        # ---- Encoder ----
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, C, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.down1 = nn.MaxPool2d(2)  # H,W -> H/2,W/2

        self.enc2 = nn.Sequential(
            nn.Conv2d(C, C * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.MaxPool2d(2)  # H/2,W/2 -> H/4,W/4

        self.enc3 = nn.Sequential(
            nn.Conv2d(C * 2, C * 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # ---- Decoder ----
        self.up1 = nn.ConvTranspose2d(C * 4, C * 2, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(C * 2, C * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.up2 = nn.ConvTranspose2d(C * 2, C, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(C, C, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # 最终输出 4 通道：RGB(3) + conf(1)
        self.out_conv = nn.Conv2d(C, 4, kernel_size=3, padding=1)

    def forward(self, src_imgs, src_depth):
        """
        src_imgs:  (B, S, 3, H, W)
        src_depth:(B, S, 1, Hd, Wd)
        """
        B, S, _, H, W = src_imgs.shape

        # 1) depth 插值到 (H,W)
        d = src_depth
        if d.shape[-2:] != (H, W):
            d = d.view(B * S, 1, *d.shape[-2:])  # (B*S,1,Hd,Wd)
            d = F.interpolate(
                d, size=(H, W),
                mode="bilinear",
                align_corners=False,
            )
            d = d.view(B, S, 1, H, W)  # (B,S,1,H,W)

        # 2) 拼 RGB+depth，展平视角
        x = torch.cat([src_imgs, d], dim=2)    # (B,S,4,H,W)
        x = x.view(B * S, 4, H, W)            # (B*S,4,H,W)

        # 3) Encoder
        x = self.enc1(x)
        x = self.down1(x)
        x = self.enc2(x)
        x = self.down2(x)
        x = self.enc3(x)                      # (B*S, C*4, h, w)

        # 4) 在 feature 上对视角求平均
        Bs, C4, h, w = x.shape
        assert Bs == B * S
        x = x.view(B, S, C4, h, w).mean(dim=1)  # (B, C*4, h, w)

        # 5) Decoder
        x = self.up1(x)          # (B, C*2, H/2, W/2)
        x = self.dec1(x)
        x = self.up2(x)          # (B, C, H, W)
        x = self.dec2(x)

        # 6) 输出 4 通道
        x = self.out_conv(x)     # (B, 4, H, W)

        rgb = torch.sigmoid(x[:, :3, :, :])   # (B,3,H,W)
        conf = torch.sigmoid(x[:, 3:4, :, :])  # (B,1,H,W)

        return rgb, conf
