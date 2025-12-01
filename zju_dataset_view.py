# zju_dataset_view.py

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
        frame_subsample=1,
        split=None,              # 新增：支持 "train" / "val" / "test" / None
        train_ratio=0.9,         # 训练集比例，简单按 9:1 切
        split_seed=0,            # 为了可复现，用一个固定随机种子
    ):
        """
        Args:
            root:           ZJU_MoCap 根目录，例如 F:/datasets/ZJU_MoCap/data/zju_mocap
            seq_names:      序列名字列表，比如 ["CoreView_390"]
            num_src_views:  每个样本使用多少个源视角 S
            frame_subsample:帧间隔抽样步长（>1 时做降采样）
            split:          None / "train" / "val" / "test"
            train_ratio:    训练集比例
            split_seed:     用于划分 train/val 的随机种子
        """
        self.root = root
        self.seq_names = seq_names
        self.num_src_views = num_src_views
        self.frame_subsample = frame_subsample

        # 先收集所有样本（all frames）
        all_samples = []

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
                all_samples.append(
                    dict(
                        seq=seq,
                        geom_path=geom_path,
                    )
                )

        # 根据 split 做一个简单的划分
        if split is None:
            self.samples = all_samples
        else:
            rng = np.random.RandomState(split_seed)
            idx_all = np.arange(len(all_samples))
            rng.shuffle(idx_all)

            num_train = int(len(idx_all) * train_ratio)
            if split == "train":
                chosen_idx = idx_all[:num_train]
            elif split in ("val", "test"):
                chosen_idx = idx_all[num_train:]
            else:
                raise ValueError(f"Unknown split={split}, expected one of "
                                 f'["train","val","test",None]')

            self.samples = [all_samples[i] for i in chosen_idx]

        print(f"[ZJUViewSynthDataset] total frames(all) = {len(all_samples)}, "
              f"split={split}, used={len(self.samples)}")

    # ----------------- 小工具函数 ----------------- #
    def __len__(self):
        return len(self.samples)

    def _resolve_img_path(self, path_str):
        """
        把 npz 里的相对路径转成绝对路径。

        precompute_zju_vggt_geom.py 里保存的是 img_paths=np.array(img_paths)，
        里面可能是 bytes 或相对路径，这里统一处理一下。:contentReference[oaicite:1]{index=1}
        """
        if isinstance(path_str, bytes):
            path_str = path_str.decode("utf-8")
        if osp.isabs(path_str):
            return path_str
        return osp.join(self.root, path_str)

    def _process_depth_like(self, arr: np.ndarray) -> np.ndarray:
        """
        兼容 (H,W) 和 (H,W,1) 两种存法，统一成 (H,W)。
        """
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        return arr

    # ----------------- 关键的 __getitem__ ----------------- #
    def __getitem__(self, index):
        """
        返回一个 sample 字典，字段包括：
            - src_imgs:        (S, 3, H,  W)
            - src_depth:       (S, 1, Hd, Wd)
            - src_depth_conf:  (S, 1, Hd, Wd)
            - src_pointmap:    (S, 3, Hd, Wd)
            - tgt_img:         (3,  H,  W)
            - tgt_depth:       (1,  Hd, Wd)
            - tgt_depth_conf:  (1,  Hd, Wd)
            - tgt_conf:        (1,  Hd, Wd)  # 和上面同一个 tensor，兼容旧代码
            - tgt_pointmap:    (3,  Hd, Wd)
        """
        meta = self.samples[index]
        geom_path = meta["geom_path"]

        # 这里读的是 precompute_zju_vggt_geom.py 生成的 npz
        data = np.load(geom_path, allow_pickle=True)

        img_paths = data["img_paths"]      # (V,)
        depth = data["depth"]              # (V,Hd,Wd) 或 (V,Hd,Wd,1)
        depth_conf = data["depth_conf"]    # (V,Hd,Wd) 或 (V,Hd,Wd,1)
        pointmap = data["pointmap"]        # (V,Hd,Wd,3)

        V = img_paths.shape[0]
        cam_ids = np.arange(V)

        # --------- 随机选 target / source 视角 ---------- #
        # 打乱所有视角，前几个做 source，最后一个做 target
        perm = np.random.permutation(cam_ids)
        num_src = min(self.num_src_views, V - 1)
        src_ids = perm[:num_src]
        tgt_id = perm[num_src]

        # --------- 准备 source 视角数据 ---------- #
        src_imgs = []
        src_depths = []
        src_confs = []
        src_pointmaps = []

        for vid in src_ids:
            # 1) RGB
            img_path = self._resolve_img_path(img_paths[vid])
            img = Image.open(img_path).convert("RGB")
            img_t = TF.to_tensor(img)           # (3,H,W), [0,1] float32

            # 2) depth / conf / pointmap
            d = self._process_depth_like(depth[vid])          # (Hd,Wd)
            c = self._process_depth_like(depth_conf[vid])     # (Hd,Wd)
            pm = pointmap[vid]                                # (Hd,Wd,3)

            d_t = torch.from_numpy(d).float().unsqueeze(0)    # (1,Hd,Wd)
            c_t = torch.from_numpy(c).float().unsqueeze(0)    # (1,Hd,Wd)
            pm_t = torch.from_numpy(pm).permute(2, 0, 1).float()  # (3,Hd,Wd)

            src_imgs.append(img_t)
            src_depths.append(d_t)
            src_confs.append(c_t)
            src_pointmaps.append(pm_t)

        # --------- 准备 target 视角数据 ---------- #
        tgt_img_path = self._resolve_img_path(img_paths[tgt_id])
        tgt_img_pil = Image.open(tgt_img_path).convert("RGB")
        tgt_img = TF.to_tensor(tgt_img_pil)                    # (3,H,W)

        d = self._process_depth_like(depth[tgt_id])            # (Hd,Wd)
        c = self._process_depth_like(depth_conf[tgt_id])       # (Hd,Wd)
        pm = pointmap[tgt_id]                                  # (Hd,Wd,3)

        tgt_depth = torch.from_numpy(d).float().unsqueeze(0)   # (1,Hd,Wd)
        tgt_conf = torch.from_numpy(c).float().unsqueeze(0)    # (1,Hd,Wd)
        tgt_pointmap = torch.from_numpy(pm).permute(
            2, 0, 1).float()                                   # (3,Hd,Wd)

        # --------- 堆叠成 tensor ---------- #
        src_imgs = torch.stack(src_imgs, dim=0)          # (S,3,H,W)
        src_depths = torch.stack(src_depths, dim=0)      # (S,1,Hd,Wd)
        src_confs = torch.stack(src_confs, dim=0)        # (S,1,Hd,Wd)
        src_pointmaps = torch.stack(src_pointmaps, dim=0)  # (S,3,Hd,Wd)

        sample = {
            "src_imgs": src_imgs,
            "src_depth": src_depths,
            "src_depth_conf": src_confs,
            "src_pointmap": src_pointmaps,
            "tgt_img": tgt_img,
            "tgt_depth": tgt_depth,
            "tgt_depth_conf": tgt_conf,
            # 兼容老代码：同时导出一个叫 tgt_conf 的 key
            "tgt_conf": tgt_conf,
            "tgt_pointmap": tgt_pointmap,
        }

        return sample
