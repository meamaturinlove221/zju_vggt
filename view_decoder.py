import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthAwareViewDecoder(nn.Module):
    """
    一个简单的多视角 -> 单视角解码器。

    输入：
        src_imgs:       (B, S, 3, H, W)         源视角 RGB
        src_depth:      (B, S, 1, Hd, Wd)       源视角 depth
        src_pointmap:   (B, S, 3, Hd, Wd)       源视角 pointmap（相机系 3D 点投影到像素）
        src_depth_conf: (B, S, 1, Hd, Wd) or None  depth 置信度（0~1）

    输出：
        pred:           (B, 3, H, W)            目标视角 RGB 预测

    做法：
        1. 把每个视角的 (RGB, depth, pointmap) 拼接在通道维上，用 2D Conv 提特征；
        2. 得到每个视角各自的 RGB 预测；
        3. 用 depth + conf 做一个 per-pixel 的加权平均（近的、置信度高的权重大）。
    """

    def __init__(self, in_ch: int = 7, base_ch: int = 32):
        """
        Args:
            in_ch:   输入通道数，默认 3(RGB)+1(depth)+3(pointmap)=7
            base_ch: 中间卷积通道数，数值越大模型越大
        """
        super().__init__()

        # 一个很浅的「encoder」
        self.encoder = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )

        # 把 feature 映射回 RGB
        self.decoder = nn.Sequential(
            nn.Conv2d(base_ch, base_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),  # 输出压到 [0,1]，方便和 ToTensor 图像对齐
        )

    def forward_single_view(self, imgs, depth, pointmap):
        """
        单视角前向，用在展平后的 (B*S, ...) 上。

        Args:
            imgs:     (B*S, 3, H, W)
            depth:    (B*S, 1, H, W)
            pointmap: (B*S, 3, H, W)

        Returns:
            rgb:      (B*S, 3, H, W)
        """
        x = torch.cat([imgs, depth, pointmap], dim=1)  # (B*S, 7, H, W)
        feat = self.encoder(x)
        rgb = self.decoder(feat)
        return rgb

    def forward(self, src_imgs, src_depth, src_pointmap, src_depth_conf=None):
        """
        Args:
            src_imgs:       (B, S, 3, H, W)
            src_depth:      (B, S, 1, Hd, Wd)
            src_pointmap:   (B, S, 3, Hd, Wd)
            src_depth_conf: (B, S, 1, Hd, Wd) or None

        Returns:
            pred:           (B, 3, H, W)
        """
        if src_imgs.dim() != 5:
            raise ValueError(
                f"src_imgs 维度应该是 5 (B,S,3,H,W)，现在是 {src_imgs.shape}")
        if src_depth.dim() != 5:
            raise ValueError(
                f"src_depth 维度应该是 5 (B,S,1,Hd,Wd)，现在是 {src_depth.shape}")
        if src_pointmap.dim() != 5:
            raise ValueError(
                f"src_pointmap 维度应该是 5 (B,S,3,Hd,Wd)，现在是 {src_pointmap.shape}")

        B, S, C, H, W = src_imgs.shape
        _, S2, _, Hd, Wd = src_depth.shape
        if S2 != S:
            raise ValueError(f"视角数不一致：src_imgs 有 {S} 个视角，而 src_depth 有 {S2} 个")

        device = src_imgs.device
        if src_depth_conf is None:
            src_depth_conf = torch.ones_like(src_depth, device=device)

        # ---------- 把 depth / conf / pointmap resize 到 RGB 分辨率 ----------
        depth_flat = src_depth.reshape(B * S, 1, Hd, Wd)
        conf_flat = src_depth_conf.reshape(B * S, 1, Hd, Wd)
        pm_flat = src_pointmap.reshape(B * S, 3, Hd, Wd)

        if (Hd, Wd) != (H, W):
            # depth / conf 用最近邻，pointmap 用双线性
            depth_flat = F.interpolate(depth_flat, size=(H, W), mode="nearest")
            conf_flat = F.interpolate(conf_flat, size=(H, W), mode="nearest")
            pm_flat = F.interpolate(pm_flat, size=(
                H, W), mode="bilinear", align_corners=False)

        depth = depth_flat.view(B, S, 1, H, W)       # (B,S,1,H,W)
        conf = conf_flat.view(B, S, 1, H, W)         # (B,S,1,H,W)
        pointmap = pm_flat.view(B, S, 3, H, W)       # (B,S,3,H,W)

        imgs = src_imgs                              # (B,S,3,H,W)

        # ---------- 展平视角维度，逐视角跑 encoder/decoder ----------
        imgs_flat = imgs.reshape(B * S, 3, H, W)          # (B*S,3,H,W)
        depth_flat = depth.reshape(B * S, 1, H, W)        # (B*S,1,H,W)
        pm_flat = pointmap.reshape(B * S, 3, H, W)        # (B*S,3,H,W)

        per_view_rgb = self.forward_single_view(
            imgs_flat, depth_flat, pm_flat
        )                                                # (B*S,3,H,W)
        per_view_rgb = per_view_rgb.view(B, S, 3, H, W)   # (B,S,3,H,W)

        # ---------- 用 depth + conf 做加权融合 ----------
        eps = 1e-6
        # 避免除 0：把深度裁到一个最小值
        depth_safe = depth.clamp(min=1e-3)               # (B,S,1,H,W)
        inv_depth = 1.0 / depth_safe                     # 越近值越大

        # 置信度当作 mask 使用
        w = inv_depth * conf                             # (B,S,1,H,W)

        # 计算每个像素是否有「任何视角」是有效的
        valid_any = (conf > 0.01).max(dim=1).values      # (B,1,H,W)

        # 用 depth 加权的归一化权重
        w_sum = w.sum(dim=1, keepdim=True) + eps         # (B,1,1,H,W)
        weights = w / w_sum                              # (B,S,1,H,W)

        # 加权融合所有视角
        weighted_rgb = (per_view_rgb * weights).sum(dim=1)   # (B,3,H,W)
        mean_rgb = per_view_rgb.mean(dim=1)                  # (B,3,H,W)

        # 如果这个像素所有视角都无效，就退化成简单平均
        valid_any = valid_any.expand(-1, 3, -1, -1)          # (B,3,H,W)
        pred = weighted_rgb * valid_any + mean_rgb * (1.0 - valid_any)

        return pred
