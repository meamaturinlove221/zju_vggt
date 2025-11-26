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

    def __getitem__(self, index):
        # 这里你已有逻辑：算出 seq_name, frame_idx, src_cam_ids, tgt_cam_id 等
        # 然后循环每个 src_cam_id 读图、读 depth

        src_imgs = []
        src_depths = []
        src_pointmaps = []

        for cam_id in src_cam_ids:
            # 1) 读 RGB 图
            img_path = self._image_path(seq_name, cam_id, frame_idx)
            img = Image.open(img_path).convert("RGB")
            img = self.img_transform(img)           # tensor (3,H,W)
            src_imgs.append(img)

            # 2) 读几何 npz
            geom_npz = np.load(self._geom_path(seq_name, cam_id, frame_idx))
            d = geom_npz["depth"]                  # (H_d, W_d)
            pm = geom_npz["pointmap"]              # (H_d, W_d, 3)

            d = torch.from_numpy(d).float().unsqueeze(0)        # (1,H_d,W_d)
            pm = torch.from_numpy(pm).float().permute(2, 0, 1)    # (3,H_d,W_d)

            src_depths.append(d)
            src_pointmaps.append(pm)

        src_imgs = torch.stack(src_imgs, dim=0)            # (S,3,H,W)
        src_depths = torch.stack(src_depths, dim=0)        # (S,1,H_d,W_d)
        src_pointmaps = torch.stack(src_pointmaps, dim=0)  # (S,3,H_d,W_d)

        # target 视角同理，假设只有一个 tgt_cam_id：
        geom_npz_t = np.load(self._geom_path(seq_name, tgt_cam_id, frame_idx))
        d_t = geom_npz_t["depth"]              # (H_d,W_d)
        pm_t = geom_npz_t["pointmap"]          # (H_d,W_d,3)

        d_t = torch.from_numpy(d_t).float().unsqueeze(0)        # (1,H_d,W_d)
        pm_t = torch.from_numpy(pm_t).float().permute(2, 0, 1)    # (3,H_d,W_d)

        img_t = ...  # 你原来读取 tgt_img 的逻辑

        sample = {
            "src_imgs": src_imgs,           # (S,3,H,W)
            "src_depth": src_depths,        # (S,1,H_d,W_d)
            "src_pointmap": src_pointmaps,  # (S,3,H_d,W_d)
            "tgt_img": img_t,               # (3,H,W)
            "tgt_depth": d_t,               # (1,H_d,W_d)
            "tgt_pointmap": pm_t,           # (3,H_d,W_d) 先留着，以后可能会用
        }
        return sampledef
