# zju_dataset_view.py
#
# 简单版 ZJU 多视图合成数据集：
# - 读 precompute_zju_vggt_geom.py 生成的 vggt_geom/frame_xxxxxx.npz
# - 每个 npz 里有：
#   ['cam_names', 'img_paths', 'depth', 'depth_conf',
#    'pointmap', 'extrinsic', 'intrinsic']
#
# 每个 __getitem__：
#   - 随机选 1 个 target 视角 + num_src_views 个 source 视角
#   - 返回：
#       src_imgs:        (S,3,H,W)
#       src_depth:       (S,1,Hd,Wd)
#       src_pointmap:    (S,3,Hd,Wd)
#       src_depth_conf:  (S,1,Hd,Wd)
#       tgt_img:         (3,H,W)
#       tgt_depth:       (1,Hd,Wd)
#       tgt_depth_conf:  (1,Hd,Wd)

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
        num_src_views=1,
        frame_subsample=1,
    ):
        """
        Args:
            root: ZJU_MoCap 根目录，比如 F:/datasets/ZJU_MoCap/data/zju_mocap
            seq_names: 序列列表，例如 ["CoreView_390"]
            num_src_views: 每个样本使用多少个 source 视角
            frame_subsample: 帧降采样（>1 表示跳帧）
        """
        self.root = root
        self.seq_names = seq_names
        self.num_src_views = num_src_views
        self.frame_subsample = frame_subsample

        self.samples = []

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
                # 不在这里读数据，只记录路径
                self.samples.append(
                    dict(
                        seq=seq,
                        geom_path=geom_path,
                    )
                )

        print(f"[ZJUViewSynthDataset] total samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def _resolve_img_path(self, path_str: str):
        """处理 img_paths 里存的路径：可能是相对路径，也可能是绝对路径。"""
        if isinstance(path_str, bytes):
            path_str = path_str.decode("utf-8")

        # 已经是绝对路径就直接用
        if osp.isabs(path_str):
            return path_str

        # 否则认为是相对 root 的路径
        return osp.join(self.root, path_str)

    def __getitem__(self, index):
        meta = self.samples[index]
        geom_path = meta["geom_path"]

        data = np.load(geom_path, allow_pickle=True)

        # 预期字段：
        # cam_names:   (V,)
        # img_paths:   (V,)
        # depth:       (V,Hd,Wd)
        # depth_conf:  (V,Hd,Wd)
        # pointmap:    (V,Hd,Wd,3)
        img_paths = data["img_paths"]
        depth = data["depth"]
        depth_conf = data["depth_conf"]
        pointmap = data["pointmap"]

        V = img_paths.shape[0]
        cam_ids = np.arange(V)

        # 随机打乱相机顺序
        perm = np.random.permutation(cam_ids)

        # 防止视角不够
        num_src = min(self.num_src_views, V - 1)
        src_ids = perm[:num_src]
        tgt_id = perm[num_src]

        # --------- 构建 source ----------
        src_imgs = []
        src_depths = []
        src_pointmaps = []
        src_confs = []

        for vid in src_ids:
            # 1) RGB
            img_path = self._resolve_img_path(img_paths[vid])
            img = Image.open(img_path).convert("RGB")
            img_t = TF.to_tensor(img)           # (3,H,W)

            # 2) depth / conf / pointmap
            d = depth[vid]                      # (Hd,Wd)
            c = depth_conf[vid]                 # (Hd,Wd)
            pm = pointmap[vid]                  # (Hd,Wd,3)

            d_t = torch.from_numpy(d).float().unsqueeze(0)          # (1,Hd,Wd)
            c_t = torch.from_numpy(c).float().unsqueeze(0)          # (1,Hd,Wd)
            pm_t = torch.from_numpy(pm).float().permute(2, 0, 1)    # (3,Hd,Wd)

            src_imgs.append(img_t)
            src_depths.append(d_t)
            src_pointmaps.append(pm_t)
            src_confs.append(c_t)

        src_imgs = torch.stack(src_imgs, dim=0)            # (S,3,H,W)
        src_depths = torch.stack(src_depths, dim=0)        # (S,1,Hd,Wd)
        src_pointmaps = torch.stack(src_pointmaps, dim=0)  # (S,3,Hd,Wd)
        src_confs = torch.stack(src_confs, dim=0)          # (S,1,Hd,Wd)

        # --------- 构建 target ----------
        img_path_t = self._resolve_img_path(img_paths[tgt_id])
        img_tgt = Image.open(img_path_t).convert("RGB")
        tgt_img = TF.to_tensor(img_tgt)                    # (3,H,W)

        d_t = depth[tgt_id]                                # (Hd,Wd)
        c_t = depth_conf[tgt_id]
        pm_t = pointmap[tgt_id]

        tgt_depth = torch.from_numpy(d_t).float().unsqueeze(0)      # (1,Hd,Wd)
        tgt_conf = torch.from_numpy(c_t).float().unsqueeze(0)       # (1,Hd,Wd)
        tgt_pointmap = torch.from_numpy(pm_t).float().permute(2, 0, 1)

        sample = {
            "src_imgs": src_imgs,                # (S,3,H,W)
            "src_depth": src_depths,             # (S,1,Hd,Wd)
            "src_pointmap": src_pointmaps,       # (S,3,Hd,Wd)
            "src_depth_conf": src_confs,         # (S,1,Hd,Wd)
            "tgt_img": tgt_img,                  # (3,H,W)
            "tgt_depth": tgt_depth,              # (1,Hd,Wd)
            "tgt_depth_conf": tgt_conf,          # (1,Hd,Wd)
            "tgt_pointmap": tgt_pointmap,        # (3,Hd,Wd) 先留着
        }
        return sample
