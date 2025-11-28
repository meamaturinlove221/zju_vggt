# zju_dataset_view.py
#
# ZJU MoCap 多视图 → 视图合成数据集
# 适配 vggt_geom/*.npz 的字段:
#   ['cam_names', 'img_paths', 'depth', 'depth_conf',
#    'pointmap', 'extrinsic', 'intrinsic']
#
# 每个样本:
#   src_imgs      : (S, 3, H, W)
#   src_depth     : (S, 1, Hd, Wd)
#   src_pointmap  : (S, 3, Hd, Wd)
#   tgt_img       : (3, H, W)
#   tgt_depth     : (1, Hd, Wd)
#   tgt_pointmap  : (3, Hd, Wd)
#
# 默认 target_view=0，source 视角取除它之外的前 num_src_views 个。

import os
import os.path as osp
from typing import List, Dict, Any

import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF


class ZJUViewSynthDataset(Dataset):
    def __init__(
        self,
        root: str,
        seq_names: List[str],
        num_src_views: int = 3,
        target_view: int = 0,
        frame_subsample: int = 1,
        img_size: int = 1024,   # 输出 RGB 的分辨率 (img_size, img_size)
    ):
        """
        Args:
            root: ZJU_MoCap 根目录，比如 F:/datasets/ZJU_MoCap/data/zju_mocap
            seq_names: 序列列表，例如 ["CoreView_390"]
            num_src_views: 每个样本使用多少个 source 视角
            target_view: 目标视角 index（默认 0）
            frame_subsample: 帧降采样间隔（1 表示每帧都用，2 表示隔一帧取一帧）
            img_size: RGB resize 的目标边长
        """
        self.root = root
        self.seq_names = seq_names
        self.num_src_views = num_src_views
        self.target_view = target_view
        self.frame_subsample = frame_subsample
        self.img_size = img_size

        self.samples: List[Dict[str, Any]] = []

        for seq in seq_names:
            geom_dir = osp.join(root, seq, "vggt_geom")
            if not osp.isdir(geom_dir):
                raise FileNotFoundError(
                    f"[ZJUViewSynthDataset] geom dir not found: {geom_dir}"
                )

            frame_files = sorted(
                f for f in os.listdir(geom_dir) if f.endswith(".npz")
            )

            for fname in frame_files[::frame_subsample]:
                geom_path = osp.join(geom_dir, fname)

                # 读一次拿视角数 V
                data = np.load(geom_path, allow_pickle=True)
                img_paths = data["img_paths"]  # (V,)
                V = img_paths.shape[0]

                if V < 2:
                    continue  # 视角太少就跳过

                if not (0 <= target_view < V):
                    raise ValueError(
                        f"target_view={target_view} out of range for seq {seq}, V={V}"
                    )

                if num_src_views > V - 1:
                    raise ValueError(
                        f"seq {seq} has only {V-1} candidate source views, "
                        f"but num_src_views={num_src_views}"
                    )

                self.samples.append(
                    dict(
                        seq=seq,
                        geom_path=geom_path,
                        V=V,
                    )
                )

        print(f"[ZJUViewSynthDataset] total samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    # ----------------- 工具函数 -----------------

    def _load_rgb(self, path: str) -> torch.Tensor:
        """读取 RGB 并 resize 到 (img_size, img_size)，输出 (3,H,W) tensor."""
        img = Image.open(path).convert("RGB")
        if self.img_size is not None:
            img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        img_t = TF.to_tensor(img)  # [0,1], (3,H,W)
        return img_t

    def _resolve_img_path(self, root: str, p) -> str:
        """
        npz 里的 img_paths 可能是相对路径 / 绝对路径 / bytes，
        这里统一转成 python 字符串并补上 root（如果不是绝对路径）。
        """
        p_str = str(p)
        if not osp.isabs(p_str):
            p_str = osp.join(root, p_str)
        return p_str

    # ----------------- 取单个样本 -----------------

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        meta = self.samples[index]
        seq = meta["seq"]
        geom_path = meta["geom_path"]

        data = np.load(geom_path, allow_pickle=True)

        img_paths = data["img_paths"]     # (V,)
        depth_all = data["depth"]         # (V, Hd, Wd)
        point_all = data["pointmap"]      # (V, Hd, Wd, 3)
        extr_all = data["extrinsic"]      # (V, 4, 4) / (V, 3, 4) 视你的预处理而定
        intr_all = data["intrinsic"]      # (V, 3, 3) 之类

        V = img_paths.shape[0]

        # --------- 选择 target + source 相机 index ---------
        tgt_view = self.target_view
        if tgt_view < 0 or tgt_view >= V:
            tgt_view = 0

        # 所有可用 src 视角（排除 target）
        candidate_src = [i for i in range(V) if i != tgt_view]
        # 这里简单取前 num_src_views 个；想随机的话可以 np.random.permutation
        candidate_src = candidate_src[: self.num_src_views]

        # --------- 构建 source 视角数据 ---------
        src_imgs = []
        src_depths = []
        src_pointmaps = []
        src_extrs = []
        src_intrs = []

        for vid in candidate_src:
            # 1) RGB
            img_path = self._resolve_img_path(self.root, img_paths[vid])
            img_t = self._load_rgb(img_path)        # (3,H,W)
            src_imgs.append(img_t)

            # 2) depth: (Hd,Wd) -> (1,Hd,Wd)
            d = depth_all[vid]                      # numpy (Hd,Wd)
            d_t = torch.from_numpy(d).float().unsqueeze(0)
            src_depths.append(d_t)

            # 3) pointmap: (Hd,Wd,3) -> (3,Hd,Wd)
            pm = point_all[vid]                     # numpy (Hd,Wd,3)
            pm_t = torch.from_numpy(pm).float().permute(2, 0, 1)
            src_pointmaps.append(pm_t)

            # 4) 外参 / 内参
            e = torch.from_numpy(extr_all[vid]).float()
            K = torch.from_numpy(intr_all[vid]).float()
            src_extrs.append(e)
            src_intrs.append(K)

        src_imgs = torch.stack(src_imgs, dim=0)             # (S,3,H,W)
        src_depths = torch.stack(src_depths, dim=0)         # (S,1,Hd,Wd)
        src_pointmaps = torch.stack(src_pointmaps, dim=0)   # (S,3,Hd,Wd)
        src_extrs = torch.stack(src_extrs, dim=0)           # (S,4,4) / (S,3,4)
        src_intrs = torch.stack(src_intrs, dim=0)           # (S,3,3)

        # --------- target 视角 ---------
        tgt_img_path = self._resolve_img_path(self.root, img_paths[tgt_view])
        tgt_img = self._load_rgb(tgt_img_path)              # (3,H,W)

        d_t = depth_all[tgt_view]                           # (Hd,Wd)
        d_t = torch.from_numpy(d_t).float().unsqueeze(0)    # (1,Hd,Wd)

        pm_t = point_all[tgt_view]                          # (Hd,Wd,3)
        pm_t = torch.from_numpy(pm_t).float().permute(2, 0, 1)  # (3,Hd,Wd)

        tgt_extr = torch.from_numpy(extr_all[tgt_view]).float()
        tgt_intr = torch.from_numpy(intr_all[tgt_view]).float()

        sample = {
            "src_imgs": src_imgs,               # (S,3,H,W)
            "src_depth": src_depths,            # (S,1,Hd,Wd)
            "src_pointmap": src_pointmaps,      # (S,3,Hd,Wd)
            "src_extr": src_extrs,              # (S,4,4) / (S,3,4)
            "src_intr": src_intrs,              # (S,3,3)

            "tgt_img": tgt_img,                 # (3,H,W)
            "tgt_depth": d_t,                   # (1,Hd,Wd)
            "tgt_pointmap": pm_t,               # (3,Hd,Wd)
            "tgt_extr": tgt_extr,               # (4,4) / (3,4)
            "tgt_intr": tgt_intr,               # (3,3)

            "seq": seq,
            "frame_name": osp.basename(geom_path).replace(".npz", ""),
            "src_views": torch.tensor(candidate_src, dtype=torch.long),
            "tgt_view": torch.tensor(tgt_view, dtype=torch.long),
        }

        return sample
