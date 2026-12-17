import argparse, os, sys, glob
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm
import numpy as np
import torch
from ldm.util import instantiate_from_config

from torch.utils.data import DataLoader, Subset

import torchvision
from torchvision import transforms
from torchvision.utils import save_image
from ldm.data.dataset_paths import prepare_image_output
from ldm.data.personalized import Positive_sample_with_generated_mask
import random

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    pl_sd = torch.load(ckpt, map_location="cpu")
    sd = pl_sd["state_dict"]
    config.model.params.ckpt_path = ckpt
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose:
        print("missing keys:")
        print(m)
    if len(u) > 0 and verbose:
        print("unexpected keys:")
        print(u)

    return model

def make_batch(image, mask, device):
    image = np.array(Image.open(image).convert("RGB"))
    image = image.astype(np.float32)/255.0
    image = image[None].transpose(0,3,1,2)
    image = torch.from_numpy(image).to(device)*2-1
    mask = np.array(Image.open(mask).convert("L"))
    mask = mask.astype(np.float32)/255.0
    mask = mask[None]
    mask[mask < 0.5] = 0
    mask[mask >= 0.5] = 1
    mask = torch.from_numpy(mask).to(device)
    print(image.shape, mask.shape)
    batch = {"image": image, "mask": mask,}
    return batch
def log_local( images,masked_img, cnt,sample_name,sample_name2,anomaly_name,ori_img=None,sub_dir=None):
    root='test-results/%s'%sub_dir
    for k in images:
        N = images[k].shape[0]
        images[k] = images[k][:N]
        if isinstance(images[k], torch.Tensor):
            images[k] = images[k].detach().cpu()
            images[k] = torch.clamp(images[k], -1., 1.)
    resize = transforms.Resize(images['samples_inpainting'].size(-1))
    for k in images:
        continue
        if k in ['samples_inpainting','mask']:
            grid = torchvision.utils.make_grid(images[k], nrow=4)
            grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid * 255).astype(np.uint8)
            filename = "{}-{}-{}-{:02}-2out-{}.png".format(sample_name,sample_name2,anomaly_name,cnt,k[:4])
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)
    #masked_img=resize(masked_img)
    # filename = "{}-{}-{}-{:02}-0mask.png".format(sample_name,sample_name2,anomaly_name,cnt)
    # path = os.path.join(root, filename)
    # save_image(masked_img,path,nrow=masked_img.size(0))
    if ori_img is not None:
        ori_img=torch.cat([ori_img,images['samples_inpainting']],dim=0)
        ori_img = resize(ori_img)
        filename = "{}-{}-{}-{:02}-1ori.png".format(sample_name, sample_name2, anomaly_name, cnt)
        path = os.path.join(root, filename)
        save_image((ori_img+1)/2, path, nrow=masked_img.size(0))

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        required=True,
    )
    parser.add_argument(
        "--sample_name",
        default='capsule',
    )
    parser.add_argument(
        "--anomaly_name",
        default='crack',
    )
    parser.add_argument(
        "--adaptive_mask",
        action="store_true", default=False,
        help='whether use adaptive attention reweighting',
    )
    parser.add_argument(
        "--downsample_method",
        type=str, default="tbf",
        choices=["bilinear", "tbf"],
        help="Mask-to-latent projection. Default 'tbf' = CRISP LFP "
             "(Trim + Bilinear + Fill); pass 'bilinear' for the original "
             "AnomalyDiffusion bilinear result.",
    )

    parser.add_argument(
        "--force_lfp_mask",
        action="store_true", default=False,
        help="Disable CRISP's >20% large-mask bilinear fallback and force "
             "LFP (tbf) projection even for large masks.",
    )
    parser.add_argument(
        "--num_images", type=int, default=500,
        help="Number of images to generate (default 500).")
    parser.add_argument(
        "--batch_size", type=int, default=8,
        help="Generation batch size (default 8).")
    parser.add_argument(
        "--base_image_mode", type=str, default="rotate",
        choices=["rotate", "random"],
        help="Normal base-image selection: uniform rotation (default) or "
             "random sampling with replacement.")
    parser.add_argument(
        "--cfg_a", type=float, default=None,
        help="Stage-A CFG scale. Default: 3.0 for both Stage-A and Stage-B.")
    parser.add_argument(
        "--cfg_b", type=float, default=1.0,
        help="Stage-B residual gain in "
             "eps = eps_uc + cfg_a*(eps_A-eps_uc) + cfg_b*eps_R. "
             "Only used with --stage_b_root.")
    parser.add_argument(
        "--stage_a_root", type=str, default="logs/anomaly-checkpoints",
        help="Stage-A run root containing checkpoints/ (default: logs path).")
    parser.add_argument(
        "--lora_ckpt", type=str, default=None,
        help="Legacy single-bank LoRA state dict loaded as bank 0.")
    parser.add_argument(
        "--lora_stage0_ckpt", type=str, default=None,
        help="Frozen Stage-0 background LoRA bank (bank 0).")
    parser.add_argument(
        "--lora_stage_a_ckpt", type=str, default=None,
        help="Stage-A anomaly LoRA bank; requires --lora_stage0_ckpt.")
    parser.add_argument("--psp_lite", type=int, default=0, choices=[0, 1])
    parser.add_argument("--psp_inner_channels", type=int, default=512)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules", type=str, default="to_q,to_k,to_v,to_out.0")
    parser.add_argument(
        "--stage_b_no_psp", action="store_true", default=False,
        help="Stage-B residual branch was trained without PSP.")
    parser.add_argument(
        "--stage_b_root", type=str, default=None,
        help="Optional Stage-B run root. Enables BPRC residual inference.")
    parser.add_argument(
        "--output_suffix", type=str, default="",
        help="Suffix appended to generated_dataset/<sample>/<anomaly>.")
    parser.add_argument("--start_index", type=int, default=0,
                        help="First ZJU mask index for sharded generation.")
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducible base/mask/noise selection.")

    # setup_seed(42)
    parser.add_argument("--image_format", choices=("png", "jpg"), default="png",
                        help="Save lossless PNG by default. Use jpg for historical runs.")
    opt = parser.parse_args()
    if opt.cfg_a is None:
        opt.cfg_a = 3.0
    if opt.start_index < 0 or opt.num_images <= 0 or opt.batch_size <= 0:
        parser.error("start_index must be non-negative and counts must be positive")
    if opt.lora_ckpt and opt.lora_stage0_ckpt:
        parser.error("Specify only one of --lora_ckpt and --lora_stage0_ckpt")
    setup_seed(opt.seed)
    config = OmegaConf.load("configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml")
    actual_resume = './models/ldm/text2img-large/model.ckpt'
    if not torch.cuda.is_available():
        config.model.params.cond_stage_config.params.device = "cpu"
    model = load_model_from_config(config, actual_resume)
    model.force_lfp_mask = bool(opt.force_lfp_mask)
    sample_name=opt.sample_name
    anomaly_name=opt.anomaly_name
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    model.prepare_spatial_encoder(
        optimze_together=True, psp_lite=bool(opt.psp_lite),
        psp_inner_channels=opt.psp_inner_channels)
    _lora0 = opt.lora_stage0_ckpt or opt.lora_ckpt
    if _lora0 or opt.lora_stage_a_ckpt:
        _targets = [x.strip() for x in
                    str(opt.lora_target_modules).split(",") if x.strip()]
        model.enable_lora(rank=opt.lora_rank, alpha=opt.lora_alpha,
                          dropout=opt.lora_dropout, targets=_targets)
        if _lora0:
            model.load_lora(_lora0, bank='0')
        if opt.lora_stage_a_ckpt:
            model.enable_stage_a_lora(rank=opt.lora_rank,
                                      alpha=opt.lora_alpha,
                                      dropout=opt.lora_dropout)
            model.load_lora(opt.lora_stage_a_ckpt, bank='A')
    _ckpt_dir = os.path.join(opt.stage_a_root, "checkpoints")
    if not os.path.isdir(_ckpt_dir):
        _ckpt_dir = opt.stage_a_root
    if opt.stage_b_root:
        model.enable_stage_b_generation(
            stage_a_ckpt_root=opt.stage_a_root,
            stage_b_ckpt_root=opt.stage_b_root,
            cfg_a=float(opt.cfg_a),
            cfg_b=float(opt.cfg_b))
        if bool(opt.stage_b_no_psp):
            model.embedding_manager.spatial_encoder = False
            print("[Stage-B generation] noPSP: residual branch PSP disabled")
    else:
        ckpt = torch.load(os.path.join(_ckpt_dir, "spatial_encoder.pt"), map_location="cpu")
        model.embedding_manager.spatial_encoder_model.load_state_dict(ckpt)
        model.embedding_manager.load(os.path.join(_ckpt_dir, "embeddings.pt"))
        del ckpt
    model.eval()
    # Separate shard random streams. Global indices determine mask/base pairs.
    if opt.start_index:
        setup_seed(opt.seed + opt.start_index)
    dataset = Positive_sample_with_generated_mask(
        opt.data_root, sample_name, anomaly_name, repeats=1, size=256,
        set='train', per_image_tokens=False,
        base_image_mode=opt.base_image_mode,
        mask_start_index=opt.start_index)
    if not len(dataset) or (opt.start_index and opt.num_images > len(dataset)):
        raise ValueError(f"Not enough masks after index {opt.start_index}: {len(dataset)}")
    # Preserve cycling for small unsharded pools but never overrun a shard.
    indices = [i % len(dataset) for i in range(opt.num_images)]
    dataloader = DataLoader(Subset(dataset, indices), batch_size=opt.batch_size, shuffle=False)
    save_dir = 'generated_dataset/%s/%s%s' % (
        sample_name, anomaly_name, opt.output_suffix)
    for part in ("image", "mask", "image-mask", "ori", "recon"):
        prepare_image_output(os.path.join(save_dir, part), opt.image_format)
    index = opt.start_index
    with torch.no_grad(), model.ema_scope():
        for batch in dataloader:
            mask = batch['mask'].cpu()
            ori = batch['image'].permute(0, 3, 1, 2)
            images = model.log_images(
                batch, N=len(mask), sample=False, inpaint=True,
                unconditional_only=True, adaptive_mask=opt.adaptive_mask,
                downsample_method=opt.downsample_method, cfg_a=opt.cfg_a)
            generated = (images['samples_inpainting'].cpu() + 1) / 2
            recon = (images['reconstruction'].cpu() + 1) / 2
            if len(generated) != len(mask) or len(recon) != len(mask):
                raise RuntimeError("Generated batch size differs from input")
            for i in range(len(mask)):
                views = {"image": generated[i], "mask": mask[i],
                         "ori": (ori[i] + 1) / 2, "recon": recon[i],
                         "image-mask": torch.stack([generated[i], mask[i].repeat(3, 1, 1)])}
                for part, tensor in views.items():
                    save_image(tensor, os.path.join(save_dir, part, f"{index}.{opt.image_format}"))
                index += 1

#python generate_with_mask.py --sample_name=screw --anomaly_name=thread_side --adaptive_mask
#python generate_with_mask.py --sample_name=wood --anomaly_name=color --adaptive_mask
