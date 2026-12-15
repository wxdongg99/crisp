import argparse, os, sys, glob
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm
import numpy as np
import torch
from ldm.util import instantiate_from_config

from ldm.models.diffusion.ddim import DDIMSampler
from torch.utils.data import DataLoader

import torchvision
from torchvision import transforms
from torchvision.utils import save_image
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
            filename = "{}-{}-{}-{:02}-2out-{}.jpg".format(sample_name,sample_name2,anomaly_name,cnt,k[:4])
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)
    #masked_img=resize(masked_img)
    # filename = "{}-{}-{}-{:02}-0mask.jpg".format(sample_name,sample_name2,anomaly_name,cnt)
    # path = os.path.join(root, filename)
    # save_image(masked_img,path,nrow=masked_img.size(0))
    if ori_img is not None:
        ori_img=torch.cat([ori_img,images['samples_inpainting']],dim=0)
        ori_img = resize(ori_img)
        filename = "{}-{}-{}-{:02}-1ori.jpg".format(sample_name, sample_name2, anomaly_name, cnt)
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
    opt = parser.parse_args()
    if opt.cfg_a is None:
        opt.cfg_a = 3.0
    setup_seed(opt.seed)
    config = OmegaConf.load("configs/latent-diffusion/txt2img-1p4B-finetune-encoder+embedding.yaml")
    actual_resume = './models/ldm/text2img-large/model.ckpt'
    model = load_model_from_config(config, actual_resume)
    model.force_lfp_mask = bool(opt.force_lfp_mask)
    sample_name=opt.sample_name
    anomaly_name=opt.anomaly_name
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    model = model.to(device)
    sampler = DDIMSampler(model)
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
        ckpt = torch.load(os.path.join(_ckpt_dir, "spatial_encoder.pt"))
        model.embedding_manager.spatial_encoder_model.load_state_dict(ckpt)
        model.embedding_manager.load(os.path.join(_ckpt_dir, "embeddings.pt"))
    dataset = Positive_sample_with_generated_mask(
        opt.data_root, sample_name, anomaly_name, repeats=1, size=256,
        set='train', per_image_tokens=False,
        base_image_mode=opt.base_image_mode,
        mask_start_index=opt.start_index)
    dataloader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=False, drop_last=True)
    save_dir = 'generated_dataset/%s/%s%s' % (
        sample_name, anomaly_name, opt.output_suffix)
    os.makedirs(save_dir,exist_ok=True)
    os.makedirs(os.path.join(save_dir,'image'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'mask'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'image-mask'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'ori'), exist_ok=True)
    os.makedirs(os.path.join(save_dir, 'recon'), exist_ok=True)
    cnt=0
    with torch.no_grad():
        for epoch in range(1000):
            for idx, batch in enumerate(dataloader):
                if cnt >= opt.num_images:
                    exit()
                with model.ema_scope():
                    mask=batch['mask'].cpu()
                    ori_images=batch['image'].permute(0,3,1,2)
                    images=model.log_images(
                        batch, sample=False, inpaint=True,
                        unconditional_only=True,
                        adaptive_mask=opt.adaptive_mask,
                        downsample_method=opt.downsample_method,
                        cfg_a=opt.cfg_a)
                    imgs=images['samples_inpainting'].cpu()
                    recon_image=images['reconstruction']
                    for i in range(len(imgs)):
                        save_image((imgs[i] + 1) / 2, os.path.join(save_dir, 'image', '%d.jpg' % (opt.start_index + cnt)), normalize=False)
                        save_image((ori_images[i] + 1) / 2, os.path.join(save_dir, 'ori', '%d.jpg' % (opt.start_index + cnt)),
                                   normalize=False)
                        save_image((recon_image[i]+1) / 2, os.path.join(save_dir, 'recon', '%d.jpg' % (opt.start_index + cnt)),
                                   normalize=False)
                        save_image(mask[i], os.path.join(save_dir, 'mask','%d.jpg' % cnt))
                        save_image(torch.stack([(imgs[i]+1)/2,mask[i].repeat(3,1,1)],dim=0), os.path.join(save_dir, 'image-mask', '%d.jpg' % (opt.start_index + cnt)))
                        cnt+=1

#python generate_with_mask.py --sample_name=screw --anomaly_name=thread_side --adaptive_mask
#python generate_with_mask.py --sample_name=wood --anomaly_name=color --adaptive_mask
