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

class GeomViewDecoder(nn.Module):
    """
    几何增强版 View Decoder：
      - 输入: src_imgs, src_depth, src_depth_conf, src_pointmap
      - 用 depth_conf 做 per-pixel 视角加权
      - U-Net 结构 + skip connection
      - 输出: rgb(3) + conf(1)
    """

    def __init__(self, base_channels: int = 64):
        super().__init__()
        C = base_channels
        in_channels = 3 + 1 + 1 + 3   # rgb + depth + depth_conf + pointmap

        # --------- Encoder with skip --------- #
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, C, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, C, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.down1 = nn.MaxPool2d(2)  # H,W -> H/2,W/2

        self.enc2 = nn.Sequential(
            nn.Conv2d(C, C * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(C * 2, C * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.MaxPool2d(2)  # H/2,W/2 -> H/4,W/4

        self.enc3 = nn.Sequential(
            nn.Conv2d(C * 2, C * 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(C * 4, C * 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # --------- Decoder with skip --------- #
        self.up2 = nn.ConvTranspose2d(C * 4, C * 2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(C * 4, C * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(C * 2, C * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        self.up1 = nn.ConvTranspose2d(C * 2, C, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(C * 2, C, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(C, C, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # 最终输出 RGB(3) + conf(1)
        self.out_conv = nn.Conv2d(C, 4, kernel_size=3, padding=1)

    def forward(self, src_imgs, src_depth, src_depth_conf, src_pointmap):
        """
        src_imgs:       (B,S,3,H,W)
        src_depth:      (B,S,1,Hd,Wd)
        src_depth_conf: (B,S,1,Hd,Wd)
        src_pointmap:   (B,S,3,Hd,Wd)
        """
        B, S, _, H, W = src_imgs.shape

        # ---- 1) 把 depth / conf / pointmap 插到 RGB 尺寸 ---- #
        d = src_depth
        if d.shape[-2:] != (H, W):
            d = d.view(B * S, 1, *d.shape[-2:])
            d = F.interpolate(d, size=(H, W), mode="bilinear", align_corners=False)
            d = d.view(B, S, 1, H, W)

        conf = src_depth_conf
        if conf.shape[-2:] != (H, W):
            conf = conf.view(B * S, 1, *conf.shape[-2:])
            conf = F.interpolate(conf, size=(H, W), mode="bilinear", align_corners=False)
            conf = conf.view(B, S, 1, H, W)

        pm = src_pointmap
        if pm.shape[-2:] != (H, W):
            pm = pm.view(B * S, 3, *pm.shape[-2:])
            pm = F.interpolate(pm, size=(H, W), mode="bilinear", align_corners=False)
            pm = pm.view(B, S, 3, H, W)

        # ---- 2) 拼通道 & 展平视角 ---- #
        x = torch.cat([src_imgs, d, conf, pm], dim=2)   # (B,S,8,H,W)
        x = x.view(B * S, x.shape[2], H, W)             # (B*S,8,H,W)

        # ---- 3) Encoder with skip ---- #
        x1 = self.enc1(x)          # (B*S, C,   H,   W)
        x2 = self.down1(x1)        # (B*S, C,   H/2, W/2)
        x2 = self.enc2(x2)         # (B*S, 2C,  H/2, W/2)
        x3 = self.down2(x2)        # (B*S, 2C,  H/4, W/4)
        x3 = self.enc3(x3)         # (B*S, 4C,  H/4, W/4)

        # ---- 4) 用 depth_conf 做多视角加权聚合 ---- #
        Bs, C4, h, w = x3.shape
        assert Bs == B * S
        x3 = x3.view(B, S, C4, h, w)  # (B,S,4C,h,w)

        # 把 conf 下采样到 h,w 做权重
        conf_b = conf
        if conf_b.shape[-2:] != (h, w):
            conf_b = conf_b.view(B * S, 1, H, W)
            conf_b = F.interpolate(conf_b, size=(h, w), mode="bilinear", align_corners=False)
            conf_b = conf_b.view(B, S, 1, h, w)         # (B,S,1,h,w)

        weights = conf_b + 1e-6
        weights = weights / weights.sum(dim=1, keepdim=True)  # 视角维度归一化

        x_agg = (x3 * weights).sum(dim=1)               # (B,4C,h,w)

        # skip 也做一遍加权聚合
        x1 = x1.view(B, S, -1, H, W)                    # (B,S,C,H,W)
        x2 = x2.view(B, S, -1, H // 2, W // 2)          # (B,S,2C,H/2,W/2)

        # x1 对应的 conf 在 H,W 上已经有了
        w1 = conf + 1e-6                                # (B,S,1,H,W)
        w1 = w1 / w1.sum(dim=1, keepdim=True)
        x1_agg = (x1 * w1).sum(dim=1)                   # (B,C,H,W)

        # x2 对应再下采样 conf
        conf2 = conf
        if conf2.shape[-2:] != (H // 2, W // 2):
            conf2 = conf2.view(B * S, 1, H, W)
            conf2 = F.interpolate(conf2, size=(H // 2, W // 2), mode="bilinear", align_corners=False)
            conf2 = conf2.view(B, S, 1, H // 2, W // 2)

        w2 = conf2 + 1e-6
        w2 = w2 / w2.sum(dim=1, keepdim=True)
        x2_agg = (x2 * w2).sum(dim=1)                   # (B,2C,H/2,W/2)

        # ---- 5) Decoder with skip ---- #
        u2 = self.up2(x_agg)                            # (B,2C,H/2,W/2)
        u2 = torch.cat([u2, x2_agg], dim=1)             # (B,4C,H/2,W/2)
        u2 = self.dec2(u2)

        u1 = self.up1(u2)                               # (B,C,H,W)
        u1 = torch.cat([u1, x1_agg], dim=1)             # (B,2C,H,W)
        u1 = self.dec1(u1)

        out = self.out_conv(u1)                         # (B,4,H,W)
        rgb = torch.sigmoid(out[:, :3, :, :])           # (B,3,H,W)
        conf_out = torch.sigmoid(out[:, 3:4, :, :])     # (B,1,H,W)

        return rgb, conf_out
