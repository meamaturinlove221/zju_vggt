# infer_view_decoder.py
import torch
from torchvision.utils import save_image
from zju_dataset_view import ZJUViewSynthDataset
from view_decoder import SimpleViewDecoder

CKPT = "checkpoints_view_decoder/viewdec_epoch05.pth"


def main():
    dataset = ZJUViewSynthDataset(
        root=ZJU_ROOT,
        seq_names=["CoreView_390"],
        num_src_views=3,
        split="val",  # 你可以在 dataset 里简单加一个 split 控制
    )

    model = SimpleViewDecoder().cuda()
    model.load_state_dict(torch.load(CKPT))
    model.eval()

    os.makedirs("vis_baseline", exist_ok=True)

    with torch.no_grad():
        for i in range(0, min(len(dataset), 50)):
            batch = dataset[i]
            # 单张样本自己加个 batch 维
            src_imgs = batch["src_imgs"].unsqueeze(0).cuda()
            src_depth = batch["src_depth"].unsqueeze(0).cuda()
            src_pointmap = batch["src_pointmap"].unsqueeze(0).cuda()
            tgt_img = batch["tgt_img"].unsqueeze(0).cuda()

            pred = model(src_imgs, src_depth, src_pointmap)  # (1,3,H,W)

            pair = torch.cat([pred, tgt_img], dim=3)  # (1,3,H,2W)
            save_image(pair, f"vis_baseline/frame_{i:04d}.png")


if __name__ == "__main__":
    main()
