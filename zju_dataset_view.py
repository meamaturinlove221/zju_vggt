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
        num_src_views=1,
        frame_subsample=1,
    ):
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
        if isinstance(path_str, bytes):
            path_str = path_str.decode("utf-8")
        if osp.isabs(path_str):
            return path_str
        return osp.join(self.root, path_str)

    def __getitem__(self, index):
        meta = self.samples[index]
        geom_path = meta["geom_path"]

        data = np.load(geom_path, allow_pickle=True)

        img_paths = data["img_paths"]      # (V,)
        depth = data["depth"]              # 可能是 (V,Hd,Wd) 或 (V,Hd,Wd,1)
        depth_conf = data["depth_conf"]    # 同理
        pointmap = data["pointmap"]        # (V,Hd,Wd,3)

        V = img_paths.shape[0]
        cam_ids = np.arange(V)

        perm = np.random.permutation(cam_ids)
        num_src = min(self.num_src_views, V - 1)
        src_ids = perm[:num_src]
        tgt_id = perm[num_src]

        # --------- source ----------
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
            d = depth[vid]                      # 可能是 (Hd,Wd) 或 (Hd,Wd,1)
            c = depth_conf[vid]                 # 同上
            pm = pointmap[vid]                  # (Hd,Wd,3)

            # ---- 关键修正：把最后那个 1 维 squeeze 掉 ----
            if d.ndim == 3 and d.shape[-1] == 1:
                d = d[..., 0]                   # (Hd,Wd)
            if c.ndim == 3 and c.shape[-1] == 1:
                c = c[..., 0]                   # (Hd,Wd)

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

        # --------- target ----------
        img_path_t = self._resolve_img_path(img_paths[tgt_id])
        img_tgt = Image.open(img_path_t).convert("RGB")
        tgt_img = TF.to_tensor(img_tgt)                    # (3,H,W)

        # (Hd,Wd) or (Hd,Wd,1)
        d_t = depth[tgt_id]
        c_t = depth_conf[tgt_id]
        pm_t = pointmap[tgt_id]

        if d_t.ndim == 3 and d_t.shape[-1] == 1:
            d_t = d_t[..., 0]
        if c_t.ndim == 3 and c_t.shape[-1] == 1:
            c_t = c_t[..., 0]

        tgt_depth = torch.from_numpy(d_t).float().unsqueeze(0)      # (1,Hd,Wd)
        tgt_conf = torch.from_numpy(c_t).float().unsqueeze(0)       # (1,Hd,Wd)
        tgt_pointmap = torch.from_numpy(pm_t).float().permute(2, 0, 1)
        conf_all = data["depth_conf"]   # (V, Hd, Wd)

        # target 视角
        conf_t = conf_all[tgt_v]        # (Hd, Wd)
        conf_t = torch.from_numpy(conf_t).float().unsqueeze(0)   # (1,Hd,Wd)
        sample = {
            "src_imgs": src_imgs,                # (S,3,H,W)
            "src_depth": src_depths,             # (S,1,Hd,Wd)
            "src_pointmap": src_pointmaps,       # (S,3,Hd,Wd)
            "src_depth_conf": src_confs,         # (S,1,Hd,Wd)
            "tgt_img": tgt_img,                  # (3,H,W)
            "tgt_depth": tgt_depth,              # (1,Hd,Wd)
            "tgt_depth_conf": tgt_conf,          # (1,Hd,Wd)
            "tgt_pointmap": tgt_pointmap,        # (3,Hd,Wd)

            "tgt_conf": tgt_conf,                # (1,Hd,Wd)
        }
        return sample
