import os, json, torch
from diffusers import UNet2DConditionModel, AutoencoderKL
from transformers import CLIPTextModel
from torch.optim import AdamW

CKPT=os.environ.get("MAGIC_CKPT","/media/cc/U2本地磁盘/pycharm_project/anomal_diffusion/anomalydiffusion/baselines/codes/MAGIC/model/magic_screw_full_noise_1.0/screw/thread_side")
DEV="cuda:0"
print("torch",torch.__version__,"cuda",torch.cuda.get_device_name(0))
torch.cuda.set_device(0)
torch.cuda.reset_peak_memory_stats()
unet=UNet2DConditionModel.from_pretrained(CKPT,subfolder="unet",torch_dtype=torch.float32).to(DEV)
print("unet_params_total",sum(p.numel() for p in unet.parameters()))
print("unet_params_trainable",sum(p.numel() for p in unet.parameters() if p.requires_grad))
print("unet_config",json.dumps({k:getattr(unet.config,k,None) for k in ["in_channels","out_channels","sample_size","cross_attention_dim","block_out_channels"]},default=str))
# frozen VAE/text encoder: measure load memory but don't include them in training
vae=AutoencoderKL.from_pretrained(CKPT,subfolder="vae",torch_dtype=torch.float32).to(DEV); vae.requires_grad_(False)
te=CLIPTextModel.from_pretrained(CKPT,subfolder="text_encoder",torch_dtype=torch.float32).to(DEV); te.requires_grad_(False)
print("frozen_vae_params",sum(p.numel() for p in vae.parameters()))
print("frozen_text_params",sum(p.numel() for p in te.parameters()))
print("mem_after_load_GiB",torch.cuda.memory_allocated()/2**30)

def run_step(tag, grad_ckpt):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    unet.disable_gradient_checkpointing()
    if grad_ckpt: unet.enable_gradient_checkpointing()
    unet.train()
    opt=AdamW(unet.parameters(),lr=5e-6,betas=(0.9,0.999),weight_decay=1e-2,eps=1e-8)
    B=4; h=w=64
    x=torch.randn(B,9,h,w,device=DEV,dtype=torch.float32)
    t=torch.randint(0,1000,(B,),device=DEV)
    enc=torch.randn(B,77,1024,device=DEV,dtype=torch.float32)
    try:
        pred=unet(x,t,enc).sample
        target=torch.randn_like(pred)
        loss=torch.nn.functional.mse_loss(pred,target)
        loss.backward(); opt.step()
        print(tag,"OK loss",loss.item(),"peak_alloc_GiB",torch.cuda.max_memory_allocated()/2**30,"peak_reserved_GiB",torch.cuda.max_memory_reserved()/2**30)
    except torch.cuda.OutOfMemoryError as e:
        print(tag,"OOM",str(e)[:160],"peak_alloc_GiB",torch.cuda.max_memory_allocated()/2**30,"peak_reserved_GiB",torch.cuda.max_memory_reserved()/2**30)
    finally:
        del opt
        try: del x,t,enc,pred,target,loss
        except Exception: pass
        torch.cuda.empty_cache(); unet.zero_grad(set_to_none=True)

run_step("default_no_grad_ckpt",False)
run_step("gradient_checkpointing",True)
