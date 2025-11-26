# zju_dataset_view.py
#
# 简单版 ZJU 多视图 → 视图合成数据集：
# - 读 precompute_zju_vggt_geom.py 生成的 vggt_geom/frame_xxxxxx.npz
# - 每个样本：1 个 target view + num_src_views 个 source view
# - 输出给 train_view_decoder.py 使用：
#   - src_imgs:  (S, 3, H, W)
#   - src_depth: (S, 1, H_d, W_d)
#   - tgt_img:   (3, H, W)
#   - tgt_depth: (1, H_d, W_d)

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

                # 读一次 npz 拿视角数 V
                data = np.load(geom_path)
                img_paths = data["img_paths"]  # 形状 (V,)
                V = img_paths.shape[0]

                if not (0 <= target_view < V):
                    raise ValueError(
                        f"target_view={target_view} out of range for seq {seq}, V={V}"
                    )

                # source 视角 = 除了 target_view 以外的所有视角
                src_views = [v for v in range(V) if v != target_view]
                if len(src_views) < num_src_views:
                    # ZJU 常见是 4 个视角，所以一般够用
                    raise ValueError(
                        f"seq {seq} has only {len(src_views)} source views, "
                        f"but num_src_views={num_src_views}"
                    )
                # 简单起见，取前 num_src_views 个
                src_views = src_views[:num_src_views]

                # 记录一个样本的信息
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
        """
        返回：
            src_imgs:  (S, 3, H, W)
            src_depth: (S, 1, H_d, W_d)
            tgt_img:   (3, H, W)
            tgt_depth: (1, H_d, W_d)
        """
        info = self.samples[index]
        geom_path = info["geom_path"]
        tgt_view = info["tgt_view"]
        src_views = info["src_views"]

        # 读取预计算的 VGGT 几何结果
        data = np.load(geom_path)
        img_paths = data["img_paths"]      # (V,)
        depth_all = data["depth"]          # (V, H_d, W_d)
        # pointmap_all = data["pointmap"]  # (V, H_d, W_d, 3) 目前先用不到，可保留

        # ---------- 目标视角 ----------
        tgt_img_path = str(img_paths[tgt_view])
        tgt_img_pil = Image.open(tgt_img_path).convert("RGB")
        # (3, H, W), [0,1]
        tgt_img = TF.to_tensor(tgt_img_pil)

        tgt_depth_np = depth_all[tgt_view]                     # (H_d, W_d)
        tgt_depth = torch.from_numpy(
            tgt_depth_np).float().unsqueeze(0)  # (1, H_d, W_d)

        # ---------- 源视角 ----------
        src_imgs = []
        src_depths = []

        for v in src_views:
            src_img_path = str(img_paths[v])
            src_img_pil = Image.open(src_img_path).convert("RGB")
            src_img = TF.to_tensor(src_img_pil)                # (3, H, W)
            src_imgs.append(src_img)

            d_np = depth_all[v]                                # (H_d, W_d)
            d = torch.from_numpy(d_np).float().unsqueeze(0)    # (1, H_d, W_d)
            src_depths.append(d)

        src_imgs = torch.stack(src_imgs, dim=0)                # (S, 3, H, W)
        # (S, 1, H_d, W_d)
        src_depths = torch.stack(src_depths, dim=0)

        sample = {
            "src_imgs": src_imgs,
            "src_depth": src_depths,
            "tgt_img": tgt_img,
            "tgt_depth": tgt_depth,
        }
        return sample
