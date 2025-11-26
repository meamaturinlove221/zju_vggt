# zju_dataset_view.py
#
# 简单版 ZJU 多视图 → 视图合成数据集：
# - 读 precompute_zju_vggt_geom.py 生成的 vggt_geom/frame_xxxxxx.npz
# - 每个样本：1 个 target view + num_src_views 个 source view
# - 输出给 train_view_decoder.py 使用：
#   - src_imgs:  (S, 3, H, W)
#   - src_depth: (S, 1, H, W)
#   - tgt_img:   (3, H, W)

import os
import os.path as osp

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class ZJUViewSynthDataset(Dataset):
    def __init__(
        self,
        root,
        seq_names,
        num_src_views=3,
        target_view=0,
        frame_subsample=1,
    ):
        """
        Args:
            root: ZJU_MoCap 根目录，比如 F:/datasets/ZJU_MoCap/data/zju_mocap
            seq_names: 序列列表，例如 ["CoreView_390"]
            num_src_views: 每个样本使用多少个 source 视角
            target_view: 目标视角的 camera index（0~V-1）
            frame_subsample: 如果想降采样帧数，可以 >1（比如只用每 5 帧）
        """
        self.root = root
        self.seq_names = seq_names
        self.num_src_views = num_src_views
        self.target_view = target_view
        self.frame_subsample = frame_subsample

        self.samples = []

        for seq in seq_names:
            geom_dir = osp.join(root, seq, "vggt_geom")
            if not osp.isdir(geom_dir):
                raise FileNotFoundError(
                    f"[ZJUViewSynthDataset] geom dir not found: {geom_dir}"
                )

            # 找所有 frame_*.npz
            frame_files = sorted(
                f for f in os.listdir(geom_dir) if f.endswith(".npz")
            )

            for fname in frame_files[::frame_subsample]:
                geom_path = osp.join(geom_dir, fname)

                # 先读一次 npz 拿视角数 V
                data = np.load(geom_path)
                img_paths = data["img_paths"]  # (V,)
                V = img_paths.shape[0]

                if not (0 <= target_view < V):
                    raise ValueError(
                        f"target_view={target_view} out of range for seq {seq}, V={V}"
                    )

                # source 视角就是除了 target_view 以外的
                src_views = [v for v in range(V) if v != target_view]
                if len(src_views) < num_src_views:
                    # ZJU 常见是 4 个视角，所以一般够用
                    raise ValueError(
                        f"seq {seq} has only {len(src_views)} source views, "
                        f"but num_src_views={num_src_views}"
                    )
                src_views = src_views[:num_src_views]

                # 记录一个样本
                self.samples.append(
                    dict(
                        seq=seq,
                        geom_path=geom_path,
                        tgt_view=target_view,
                        src_views=src_views,
                    )
                )

        print(f"[ZJUViewSynthDataset] total samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        geom_path = sample["geom_path"]
        tgt_view = sample["tgt_view"]
        src_views = sample["src_views"]

        data = np.load(geom_path)

        # 这些 key 对应 precompute_zju_vggt_geom.py 里保存的内容
        img_paths = data["img_paths"]        # (V,)
        depth_maps = data["depth"]           # (V, H, W)
        # depth_conf = data["depth_conf"]    # (V, H, W) -- 目前没用
        # pointmap   = data["pointmap"]      # (V, H, W, 3) -- 目前没用
        # extrinsic  = data["extrinsic"]     # (V, 4, 4)   -- 目前没用
        # intrinsic  = data["intrinsic"]     # (V, 3, 3)   -- 目前没用

        # -------- 目标视角 (target view) RGB 图像 --------
        tgt_img_path = img_paths[tgt_view]
        tgt_img = Image.open(tgt_img_path).convert("RGB")
        tgt_img_tensor = TF.to_tensor(tgt_img)  # (3, H, W), float32 in [0,1]

        # -------- 目标视角的 depth --------
        tgt_depth = depth_maps[tgt_view].astype(
            np.float32)  # 可能是 (H,W) 或 (H,W,1)

        # 如果是 (H,W,1) 这种，把最后一维揉掉
        if tgt_depth.ndim == 3:
            H, W, C = tgt_depth.shape
            tgt_depth = tgt_depth.reshape(H, W, -1)[..., 0]  # -> (H,W)

        tgt_depth_t = torch.from_numpy(tgt_depth).unsqueeze(0)  # (1, H, W)

        # -------- 源视角 (source views) --------
        src_imgs = []
        src_depths = []

        for v in src_views:
            # ----- RGB -----
            img_path_v = img_paths[v]
            img_v = Image.open(img_path_v).convert("RGB")
            img_v_tensor = TF.to_tensor(img_v)  # (3, H, W)
            src_imgs.append(img_v_tensor)

            # ----- Depth：不再走 PIL，从 numpy 直接变 torch -----
            d = depth_maps[v]  # 预期 shape: (H, W)
            d = d.astype(np.float32)

            d_t = torch.from_numpy(d)  # (H, W) or 其他
            if d_t.ndim == 2:
                # 变成 (1, H, W) 单通道
                d_t = d_t.unsqueeze(0)
            elif d_t.ndim > 2:
                # 万一是 (H, W, 1, 1, 1) 之类，先揉成 (H, W, C)，再取第 0 通道
                # 这里假设前两个维度是 H,W
                H, W = d_t.shape[0], d_t.shape[1]
                d_t = d_t.reshape(H, W, -1)  # (H, W, C)
                d_t = d_t[..., 0]            # (H, W)
                d_t = d_t.unsqueeze(0)       # (1, H, W)

            src_depths.append(d_t)

        # 堆成 batch：S = num_src_views
        src_imgs = torch.stack(src_imgs, dim=0)      # (S, 3, H, W)
        src_depths = torch.stack(src_depths, dim=0)  # (S, 1, H, W)

        return {
            "src_imgs": src_imgs,          # (S, 3, H, W)
            "src_depth": src_depths,       # (S, 1, H, W)
            "tgt_img": tgt_img_tensor,     # (3, H, W)
            "tgt_depth": tgt_depth_t,      # (1,H,W)
            "seq": sample["seq"],
            "tgt_view": tgt_view,
            "src_views": np.array(src_views, dtype=np.int64),
        }
