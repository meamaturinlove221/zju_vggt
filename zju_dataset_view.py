# zju_dataset_view.py
#
# 简单版 ZJU 多视图 → 视图合成数据集：
# - 读取 precompute_zju_vggt_geom.py 生成的 vggt_geom/frame_xxxxxx.npz
# - 每个样本：1 个 target view + num_src_views 个 source view
# - 输出给 train_view_decoder.py 使用：
#   - src_imgs:      (S, 3, H, W)
#   - src_depth:     (S, 1, H_d, W_d)
#   - src_pointmap:  (S, 3, H_d, W_d)
#   - tgt_img:       (3, H, W)
#   - tgt_depth:     (1, H_d, W_d)
#   - tgt_pointmap:  (3, H_d, W_d)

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
            target_view: 目标视角的相机 index（0~V-1）
            frame_subsample: 若想降采样帧数，可以 >1（例如只用每 5 帧）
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

            # 所有 frame_*.npz
            frame_files = sorted(
                f for f in os.listdir(geom_dir) if f.endswith(".npz")
            )

            for fname in frame_files[::frame_subsample]:
                geom_path = osp.join(geom_dir, fname)

                data = np.load(geom_path)
                if "img_paths" not in data.files:
                    raise KeyError(f"{geom_path} 里没有 'img_paths' 字段")

                img_paths = data["img_paths"]  # (V,)
                V = len(img_paths)

                tv = target_view
                if not (0 <= tv < V):
                    raise ValueError(
                        f"target_view={tv} out of range for seq {seq}, V={V}"
                    )

                # 源视角 = 除了 target_view 之外的相机
                src_views = [v for v in range(V) if v != tv]
                if len(src_views) < num_src_views:
                    raise ValueError(
                        f"seq {seq} only has {len(src_views)} source views, "
                        f"but num_src_views={num_src_views}"
                    )
                src_views = src_views[:num_src_views]

                self.samples.append(
                    dict(
                        seq=seq,
                        geom_path=geom_path,
                        tgt_view=tv,
                        src_views=src_views,
                    )
                )

        print(f"[ZJUViewSynthDataset] total samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    # ----------------- 一些辅助函数 -----------------

    def _load_geom(self, geom_path):
        """
        从 npz 里读出：
        - img_paths: (V,)
        - depth_all: 统一成 (V, H_d, W_d)
        - point_all: 统一成 (V, 3, H_d, W_d)（如果存在的话）
        """
        data = np.load(geom_path)

        img_paths = data["img_paths"]  # (V,)

        # ---- depth 可能叫 depth 或 depthmap ----
        if "depth" in data.files:
            depth_all = data["depth"]
        elif "depthmap" in data.files:
            depth_all = data["depthmap"]
        else:
            raise KeyError(f"{geom_path} 里既没有 'depth' 也没有 'depthmap'")

        depth_all = np.asarray(depth_all)

        # 统一到 (V, H_d, W_d)
        if depth_all.ndim == 3:
            # 已经是 (V, H, W)
            pass
        elif depth_all.ndim == 4:
            # 可能是 (V, H, W, 1) 或 (V, 1, H, W)
            if depth_all.shape[-1] == 1:
                # (V, H, W, 1) -> (V, H, W)
                depth_all = depth_all[..., 0]
            elif depth_all.shape[1] == 1:
                # (V, 1, H, W) -> (V, H, W)
                depth_all = depth_all[:, 0, ...]
            else:
                # 实在不确定，强行 reshape: (V, H, W)
                V = depth_all.shape[0]
                depth_all = depth_all.reshape(
                    V, depth_all.shape[-2], depth_all.shape[-1])
        else:
            raise ValueError(f"不支持的 depth 维度: {depth_all.shape}")

        # ---- pointmap 可选 ----
        point_all = None
        if "pointmap" in data.files:
            point_all = data["pointmap"]
            point_all = np.asarray(point_all)

            # 统一到 (V, 3, H_d, W_d)
            if point_all.ndim != 4:
                raise ValueError(f"pointmap 维度不对: {point_all.shape}")

            if point_all.shape[-1] == 3:
                # (V, H, W, 3) -> (V, 3, H, W)
                point_all = np.transpose(point_all, (0, 3, 1, 2))
            elif point_all.shape[1] == 3:
                # (V, 3, H, W) 已 OK
                pass
            else:
                raise ValueError(f"无法识别的 pointmap 形状: {point_all.shape}")

        return img_paths, depth_all, point_all

    # ----------------- 关键的 __getitem__ -----------------

    def __getitem__(self, index):
        meta = self.samples[index]
        seq = meta["seq"]
        geom_path = meta["geom_path"]
        tgt_view = meta["tgt_view"]
        src_views = meta["src_views"]

        img_paths, depth_all, point_all = self._load_geom(geom_path)

        # ---------- 目标视角 ----------
        tgt_img_path = img_paths[tgt_view]
        tgt_img = Image.open(tgt_img_path).convert("RGB")
        tgt_img = TF.to_tensor(tgt_img)  # (3, H, W)

        d_t = depth_all[tgt_view]  # (H_d, W_d)
        d_t = torch.from_numpy(d_t).float().unsqueeze(0)  # (1, H_d, W_d)
        H_d, W_d = d_t.shape[-2], d_t.shape[-1]

        if point_all is not None:
            pm_t_np = point_all[tgt_view]  # (3, H_d, W_d)
            pm_t = torch.from_numpy(pm_t_np).float()
        else:
            pm_t = torch.zeros(3, H_d, W_d, dtype=torch.float32)

        # ---------- 源视角 ----------
        src_imgs = []
        src_depths = []
        src_pointmaps = []

        for v in src_views:
            img_path = img_paths[v]
            img = Image.open(img_path).convert("RGB")
            img = TF.to_tensor(img)  # (3, H, W)
            src_imgs.append(img)

            d = depth_all[v]  # (H_d, W_d)
            d = torch.from_numpy(d).float().unsqueeze(0)  # (1, H_d, W_d)
            src_depths.append(d)

            if point_all is not None:
                pm_np = point_all[v]  # (3, H_d, W_d)
                pm = torch.from_numpy(pm_np).float()
            else:
                pm = torch.zeros_like(pm_t)
            src_pointmaps.append(pm)

        src_imgs = torch.stack(src_imgs, dim=0)         # (S, 3, H,   W)
        src_depths = torch.stack(src_depths, dim=0)     # (S, 1, H_d, W_d)
        src_pointmaps = torch.stack(src_pointmaps, dim=0)  # (S, 3, H_d, W_d)

        sample = {
            "src_imgs": src_imgs,           # (S, 3, H,   W)
            "src_depth": src_depths,        # (S, 1, H_d, W_d)
            "src_pointmap": src_pointmaps,  # (S, 3, H_d, W_d)
            "tgt_img": tgt_img,             # (3, H,   W)
            "tgt_depth": d_t,               # (1, H_d, W_d)
            "tgt_pointmap": pm_t,           # (3, H_d, W_d)
        }
        return sample
