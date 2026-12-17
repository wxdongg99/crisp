import argparse, os, sys, datetime, glob, importlib, csv
import numpy as np
import time
import torch

import torchvision
import pytorch_lightning as pl

from packaging import version
from omegaconf import OmegaConf
from torch.utils.data import random_split, DataLoader, Dataset, Subset
from functools import partial
from PIL import Image

from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning.utilities.distributed import rank_zero_only
from pytorch_lightning.utilities import rank_zero_info

from ldm.data.base import Txt2ImgIterableBaseDataset
from ldm.data.dataset_paths import assert_disjoint_images
from ldm.util import instantiate_from_config, validate_training_checkpoint


PAIRED_DATASETS = {
    "ldm.data.personalized.Personalized_mvtec_encoder",
    "ldm.data.personalized.Personalized_mvtec_mask",
}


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


def get_parser(**parser_kwargs):
    def str2bool(v):
        if isinstance(v, bool):
            return v
        if v.lower() in ("yes", "true", "t", "y", "1"):
            return True
        elif v.lower() in ("no", "false", "f", "n", "0"):
            return False
        else:
            raise argparse.ArgumentTypeError("Boolean value expected.")

    parser = argparse.ArgumentParser(**parser_kwargs)
    parser.add_argument(
        "--log_loss",
        action="store_true", default=False,
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--random_mask",
        action="store_true", default=False,
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--mvtec_path",
        type=str, default=None,
        help="mvtec_path",
        required=True
    )
    parser.add_argument(
        "--data_enhance",
        action="store_true", default=False,
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--override_max_steps", type=int, default=0,
        help="Override trainer.max_steps when > 0.")
    parser.add_argument(
        "--attention_mask",
        action="store_true", default=False,
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--sample_name",
        type=str,
        default='',
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--anomaly_name",
        type=str,
        default='',
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--test_dataset",
        action="store_true", default=False,
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--spatial_encoder_embedding",
        action="store_true", default=False,
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--spatial_encoder",
        action="store_true",default=False,
        help="whether use ht encoder",
    )
    parser.add_argument(
        "--stage", type=str, default="single",
        choices=["single", "0", "A", "B"],
        help="'single' = original AnomalyDiffusion single-stage training; "
             "'0'/'A'/'B' = CRISP BPRC Stage-0/Stage-A/Stage-B.")
    parser.add_argument(
        "--stage_a_ckpt_root", type=str, default="",
        help="Stage-A run root containing checkpoints/embeddings.pt and "
             "checkpoints/spatial_encoder.pt (required for --stage B).")
    parser.add_argument(
        "--stage_b_no_psp", action="store_true", default=False,
        help="Stage-B: disable the trainable PSP in the residual branch; "
             "Stage-A principal keeps its frozen PSP.")
    parser.add_argument(
        "--lora_enable", type=int, default=0, choices=[0, 1],
        help="Enable LoRA on UNet attention linears for Stage-A.")
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--lora_lr", type=float, default=1e-4,
                        help="Separate learning rate for LoRA parameters.")
    parser.add_argument(
        "--lora_mode", type=str, default="dual", choices=["single", "dual"],
        help="Stage-A LoRA bank: single shared bank or dual Stage-0+Stage-A banks.")
    parser.add_argument(
        "--stage0_flex_lora", type=int, default=0, choices=[0, 1],
        help="Stage-0: train bg tokens first, then only LoRA.")
    parser.add_argument("--stage0_flex_switch_step", type=int, default=4000)
    parser.add_argument("--psp_lite", type=int, default=0, choices=[0, 1],
                        help="Use 512-channel lightweight PSP style heads.")
    parser.add_argument("--psp_inner_channels", type=int, default=512)
    parser.add_argument(
        "--lora_init_ckpt", type=str, default="",
        help="Optional LoRA .pt to initialize from, e.g. Stage-0 LoRA for "
             "Stage-A training.")
    parser.add_argument(
        "--lora_target_modules", type=str,
        default="to_q,to_k,to_v,to_out.0",
        help="Comma-separated attention linear suffixes.")
    parser.add_argument(
        "--lfp_cache_enable", type=int, default=1, choices=[0, 1],
        help="Cache LFP projections for unaugmented samples (default 1).")
    parser.add_argument("--fused_adam", type=int, choices=[0, 1], default=None,
                        help="Use fused Adam for joint embedding/PSP training (torch 2).")
    parser.add_argument("--cache_image_posterior", type=int, choices=[0, 1], default=None,
                        help="Cache frozen VAE moments for unaugmented paired images.")
    parser.add_argument("--vae_encode_fp32", type=int, choices=[0, 1], default=None,
                        help="Keep RGB and LFP mask VAE encoding in FP32 during AMP.")
    parser.add_argument(
        "--stage0_val_bg_mask", type=int, default=1, choices=[0, 1],
        help="Stage-0 validation: use inverted background mask (default 1).")
    parser.add_argument(
        "--use_sdpa", type=int, default=-1, choices=[-1, 0, 1, 2],
        help="Attention layout: -1 keeps config, 0 einsum, 1 legacy SDPA, "
             "2 four-dimensional SDPA (torch >= 2). Adaptive weights use einsum.")
    parser.add_argument(
        "--stage_b_init_from", type=str, default="random",
        choices=["random", "stage_a"],
        help="Initialize Stage-B residual embedding manager randomly or from "
             "the Stage-A checkpoint.")
    parser.add_argument(
        "--cfg_b", type=float, default=1.0,
        help="Stage-B residual gain cfg_b in eps = eps_A + cfg_b*eps_R.")
    parser.add_argument(
        "--stage_a_freeze_class_ti", type=int, default=0,
        help="Stage A: freeze the class TI bank.")
    parser.add_argument(
        "--stage_a_freeze_psp", type=int, default=0,
        help="Stage A: freeze the PSP spatial encoder.")
    parser.add_argument(
        "--mask_pool_type", type=str, default="tbf",
        choices=["bilinear", "tbf"],
        help="Training mask-to-latent projection; default tbf = LFP.")
    parser.add_argument(
        "--bg_token_enable", type=int, default=0,
        help="Enable per-class K-token background bank.")
    parser.add_argument(
        "--bg_token_k", type=int, default=4,
        help="Number of bg tokens per class (default 4).")
    parser.add_argument(
        "--bg_token_freeze", type=int, default=0,
        help="Freeze bg tokens (used when loading Stage-0 into later stages).")
    parser.add_argument(
        "--bg_token_ckpt", type=str, default="",
        help="Stage-0 embeddings.pt to load bg_token weights from.")
    parser.add_argument(
        "-n",
        "--name",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="postfix for logdir",
    )
    parser.add_argument(
        "-r",
        "--resume",
        type=str,
        const=True,
        default="",
        nargs="?",
        help="resume from logdir or checkpoint in logdir",
    )
    parser.add_argument(
        "-b",
        "--base",
        nargs="*",
        metavar="base_config.yaml",
        help="paths to base configs. Loaded from left-to-right. "
             "Parameters can be overwritten or added with command-line options of the form `--key value`.",
        default=list(),
    )
    parser.add_argument(
        "-t",
        "--train",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="train",
    )
    parser.add_argument(
        "--no-test",
        type=str2bool,
        const=True,
        default=False,
        nargs="?",
        help="disable test",
    )
    parser.add_argument(
        "-p",
        "--project",
        help="name of new or path to existing project"
    )
    parser.add_argument(
        "-d",
        "--debug",
        type=str2bool,
        nargs="?",
        const=True,
        default=False,
        help="enable post-mortem debugging",
    )
    parser.add_argument(
        "-s",
        "--seed",
        type=int,
        default=23,
        help="seed for seed_everything",
    )
    parser.add_argument(
        "-f",
        "--postfix",
        type=str,
        default="",
        help="post-postfix for default name",
    )
    parser.add_argument(
        "-l",
        "--logdir",
        type=str,
        default="logs",
        help="directory for logging dat shit",
    )
    parser.add_argument(
        "--scale_lr",
        type=str2bool,
        nargs="?",
        const=True,
        default=True,
        help="scale base-lr by ngpu * batch_size * n_accumulate",
    )

    parser.add_argument(
        "--datadir_in_name",
        type=str2bool,
        nargs="?",
        const=True,
        default=True,
        help="Prepend the final directory in the data_root to the output directory name")

    parser.add_argument("--actual_resume",
                        type=str,
                        required=True,
                        help="Path to model to actually resume from")

    parser.add_argument("--data_root",
                        type=str,
                        help="Path to directory with training images")

    parser.add_argument("--embedding_manager_ckpt",
                        type=str,
                        default="",
                        help="Initialize embedding manager from a checkpoint")

    parser.add_argument("--placeholder_string",
                        type=str,
                        help="Placeholder string which will be used to denote the concept in future prompts. Overwrites the config options.")

    parser.add_argument("--init_word",
                        type=str,
                        help="Word to use as source for initial token embedding")

    parser.add_argument(
        "--val_loss_enable", type=int, default=1, choices=[0, 1],
        help="Enable validation loss logging (default: 1). Set 0 to disable "
             "the validation loop and its loss curve.")
    parser.add_argument(
        "--val_loss_interval", type=int, default=0,
        help="Run validation every N optimizer steps. 0 (default) uses the "
             "trainer's log_every_n_steps so validation and train-loss logging "
             "have the same cadence.")
    return parser


def parse_options():
    # main is also imported by Lightning to resolve the data module/callbacks.
    parser = get_parser()
    parser = Trainer.add_argparse_args(parser)

    opt, unknown = parser.parse_known_args()
    if not int(getattr(opt, "val_loss_enable", 1)):
        opt.limit_val_batches = 0
        opt.num_sanity_val_steps = 0
    else:
        _val_iv = int(getattr(opt, "val_loss_interval", 0) or 0)
        if _val_iv <= 0:
            _val_iv = int(getattr(opt, "log_every_n_steps", 50) or 50)
        opt.val_check_interval = _val_iv
    return opt, unknown


def nondefault_trainer_args(opt):
    parser = argparse.ArgumentParser()
    parser = Trainer.add_argparse_args(parser)
    args = parser.parse_args([])
    return sorted(k for k in vars(args) if getattr(opt, k) != getattr(args, k))


class WrappedDataset(Dataset):
    """Wraps an arbitrary object with __len__ and __getitem__ into a pytorch dataset"""

    def __init__(self, dataset):
        self.data = dataset

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def worker_init_fn(_):
    worker_info = torch.utils.data.get_worker_info()

    dataset = worker_info.dataset
    worker_id = worker_info.id

    if isinstance(dataset, Txt2ImgIterableBaseDataset):
        split_size = dataset.num_records // worker_info.num_workers
        # reset num_records to the true number to retain reliable length information
        dataset.sample_ids = dataset.valid_ids[worker_id * split_size:(worker_id + 1) * split_size]
        current_id = np.random.choice(len(np.random.get_state()[1]), 1)
        return np.random.seed(np.random.get_state()[1][current_id] + worker_id)
    else:
        return np.random.seed(np.random.get_state()[1][0] + worker_id)


class DataModuleFromConfig(pl.LightningDataModule):
    def __init__(self, batch_size, train=None, validation=None, test=None, predict=None,
                 wrap=False, num_workers=None, shuffle_test_loader=False, use_worker_init_fn=False,
                 shuffle_val_dataloader=False):
        super().__init__()
        self.batch_size = batch_size
        self.dataset_configs = dict()
        self.num_workers = num_workers if num_workers is not None else batch_size * 2
        self.use_worker_init_fn = use_worker_init_fn
        if train is not None:
            self.dataset_configs["train"] = train
            self.train_dataloader = self._train_dataloader
        if validation is not None:
            self.dataset_configs["validation"] = validation
            self.val_dataloader = partial(self._val_dataloader, shuffle=shuffle_val_dataloader)
        if test is not None:
            self.dataset_configs["test"] = test
            self.test_dataloader = partial(self._test_dataloader, shuffle=shuffle_test_loader)
        if predict is not None:
            self.dataset_configs["predict"] = predict
            self.predict_dataloader = self._predict_dataloader
        self.wrap = wrap

    def prepare_data(self):
        for data_cfg in self.dataset_configs.values():
            # Local paired datasets need no download. setup() builds them once.
            if data_cfg["target"] not in PAIRED_DATASETS:
                instantiate_from_config(data_cfg)

    def setup(self, stage=None):
        self.datasets = dict(
            (k, instantiate_from_config(self.dataset_configs[k]))
            for k in self.dataset_configs)
        if all(self.dataset_configs.get(k, {}).get("target") in PAIRED_DATASETS
               for k in ("train", "validation")):
            assert_disjoint_images(self.datasets["train"].img_files,
                                   self.datasets["validation"].img_files)
        if self.wrap:
            for k in self.datasets:
                self.datasets[k] = WrappedDataset(self.datasets[k])

    def _train_dataloader(self):
        is_iterable_dataset = isinstance(self.datasets['train'], Txt2ImgIterableBaseDataset)
        if is_iterable_dataset or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["train"], batch_size=self.batch_size,
                          num_workers=self.num_workers, shuffle=False if is_iterable_dataset else True,
                          worker_init_fn=init_fn)

    def _val_dataloader(self, shuffle=False):
        if isinstance(self.datasets['validation'], Txt2ImgIterableBaseDataset) or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["validation"],
                          batch_size=self.batch_size,
                          num_workers=self.num_workers,
                          worker_init_fn=init_fn,
                          shuffle=shuffle)

    def _test_dataloader(self, shuffle=False):
        is_iterable_dataset = isinstance(self.datasets['train'], Txt2ImgIterableBaseDataset)
        if is_iterable_dataset or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None

        # do not shuffle dataloader for iterable dataset
        shuffle = shuffle and (not is_iterable_dataset)

        return DataLoader(self.datasets["test"], batch_size=self.batch_size,
                          num_workers=self.num_workers, worker_init_fn=init_fn, shuffle=shuffle)

    def _predict_dataloader(self, shuffle=False):
        if isinstance(self.datasets['predict'], Txt2ImgIterableBaseDataset) or self.use_worker_init_fn:
            init_fn = worker_init_fn
        else:
            init_fn = None
        return DataLoader(self.datasets["predict"], batch_size=self.batch_size,
                          num_workers=self.num_workers, worker_init_fn=init_fn)


class SetupCallback(Callback):
    def __init__(self, resume, now, logdir, ckptdir, cfgdir, config, lightning_config):
        super().__init__()
        self.resume = resume
        self.now = now
        self.logdir = logdir
        self.ckptdir = ckptdir
        self.cfgdir = cfgdir
        self.config = config
        self.lightning_config = lightning_config

    def on_keyboard_interrupt(self, trainer, pl_module):
        if trainer.global_rank == 0:
            print("Summoning checkpoint.")
            ckpt_path = os.path.join(self.ckptdir, "last.ckpt")
            trainer.save_checkpoint(ckpt_path)

    def on_fit_start(self, trainer, pl_module):
        if trainer.global_rank == 0:
            # Create logdirs and save configs
            os.makedirs(self.logdir, exist_ok=True)
            os.makedirs(self.ckptdir, exist_ok=True)
            os.makedirs(self.cfgdir, exist_ok=True)

            if "callbacks" in self.lightning_config:
                if 'metrics_over_trainsteps_checkpoint' in self.lightning_config['callbacks']:
                    os.makedirs(os.path.join(self.ckptdir, 'trainstep_checkpoints'), exist_ok=True)
            print("Project config")
            print(OmegaConf.to_yaml(self.config))
            OmegaConf.save(self.config,
                           os.path.join(self.cfgdir, "{}-project.yaml".format(self.now)))

            print("Lightning config")
            print(OmegaConf.to_yaml(self.lightning_config))
            OmegaConf.save(OmegaConf.create({"lightning": self.lightning_config}),
                           os.path.join(self.cfgdir, "{}-lightning.yaml".format(self.now)))

        else:
            # ModelCheckpoint callback created log directory --- remove it
            if not self.resume and os.path.exists(self.logdir):
                dst, name = os.path.split(self.logdir)
                dst = os.path.join(dst, "child_runs", name)
                os.makedirs(os.path.split(dst)[0], exist_ok=True)
                try:
                    os.rename(self.logdir, dst)
                except FileNotFoundError:
                    pass


class ImageLogger(Callback):
    def __init__(self, batch_frequency, max_images, clamp=True, increase_log_steps=True,
                 rescale=True, disabled=False, log_on_batch_idx=False, log_first_step=False,
                 log_images_kwargs=None,test_dataset=False,sample_name=None,anomaly_name=None,attention_mask=False,
                 val_batch_frequency=1000, val_image_per_epoch=True,
                 train_image_per_epoch=True):
        super().__init__()
        self.rescale = rescale
        self.batch_freq = batch_frequency
        self.val_batch_freq = val_batch_frequency
        self.val_image_per_epoch = val_image_per_epoch
        self.train_image_per_epoch = train_image_per_epoch
        self._last_val_image_epoch = -1
        self._last_train_image_epoch = -1
        self.max_images = max_images
        self.logger_log_images = {}
        if hasattr(pl.loggers, "TestTubeLogger"):
            self.logger_log_images[pl.loggers.TestTubeLogger] = self._testtube
        self.save_dir=None
        self.test_dataset=test_dataset
        if test_dataset:
            sub_dir='attn-mask' if attention_mask else 'ori'
            self.save_dir='save_models/%s/%s/%s'%(sub_dir,sample_name,anomaly_name)
        self.log_steps = [2 ** n for n in range(int(np.log2(self.batch_freq)) + 1)]
        if not increase_log_steps:
            self.log_steps = [self.batch_freq]
        self.clamp = clamp
        self.disabled = disabled
        self.log_on_batch_idx = log_on_batch_idx
        self.log_images_kwargs = log_images_kwargs if log_images_kwargs else {}
        self.log_first_step = log_first_step
        self.log_images_kwargs['inpaint'] = True
        self.log_images_kwargs['sample'] = False
    @rank_zero_only
    def _testtube(self, pl_module, images, batch_idx, split):
        for k in images:
            grid = torchvision.utils.make_grid(images[k])
            grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w

            tag = f"{split}/{k}"
            pl_module.logger.experiment.add_image(
                tag, grid,
                global_step=pl_module.global_step)

    @rank_zero_only
    def log_local(self, save_dir, split, images,
                  global_step, current_epoch, batch_idx):
        root = os.path.join(save_dir, "images", split)
        if self.save_dir is not None:
            root= self.save_dir
        for k in images:
            grid = torchvision.utils.make_grid(images[k], nrow=4)
            if self.rescale:
                grid = (grid + 1.0) / 2.0  # -1,1 -> 0,1; c,h,w
            grid = grid.transpose(0, 1).transpose(1, 2).squeeze(-1)
            grid = grid.numpy()
            grid = (grid * 255).astype(np.uint8)
            filename = "{:06}_e-{:06}_b-{:06}-{}_gs.png".format(
                global_step,
                current_epoch,
                batch_idx,
                k
            )
            path = os.path.join(root, filename)
            os.makedirs(os.path.split(path)[0], exist_ok=True)
            Image.fromarray(grid).save(path)

            #wandb.log({"%s"%k: wandb.Image(str(path))}, step= batch_idx)
    def log_img(self, pl_module, batch, batch_idx, split="train"):
        check_idx = batch_idx if self.log_on_batch_idx else pl_module.global_step
        # print(check_idx,self.batch_freq,split)
        if split == "val":
            if self.val_image_per_epoch:
                epoch = int(getattr(pl_module, "current_epoch", 0))
                freq_ok = (epoch != self._last_val_image_epoch)
                if freq_ok:
                    self._last_val_image_epoch = epoch
            else:
                freq_ok = (check_idx % self.val_batch_freq == 0)
        elif self.train_image_per_epoch:
            epoch = int(getattr(pl_module, "current_epoch", 0))
            freq_ok = (epoch != self._last_train_image_epoch)
            if freq_ok:
                self._last_train_image_epoch = epoch
        else:
            freq_ok = self.check_frequency(check_idx)
        if ((freq_ok) and
                hasattr(pl_module, "log_images") and
                callable(pl_module.log_images) and
                self.max_images > 0):
            logger = type(pl_module.logger)

            is_train = pl_module.training
            if is_train:
                pl_module.eval()

            with torch.no_grad():
                images = pl_module.log_images(batch, split=split, **self.log_images_kwargs)

            for k in images:
                N = min(images[k].shape[0], self.max_images)
                images[k] = images[k][:N]
                if isinstance(images[k], torch.Tensor):
                    images[k] = images[k].detach().cpu()
                    if self.clamp:
                        images[k] = torch.clamp(images[k], -1., 1.)

            self.log_local(pl_module.logger.save_dir, split, images,
                           pl_module.global_step, pl_module.current_epoch, batch_idx)

            logger_log_images = self.logger_log_images.get(logger, lambda *args, **kwargs: None)
            logger_log_images(pl_module, images, pl_module.global_step, split)

            if is_train:
                pl_module.train()

    def check_frequency(self, check_idx):
        if ((check_idx % self.batch_freq) == 0 or (check_idx in self.log_steps)) and (
                check_idx > 0 or self.log_first_step):
            try:
                self.log_steps.pop(0)
            except IndexError as e:
                print(e)
                pass
            return True
        return False

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if not self.disabled and (pl_module.global_step > 0 or self.log_first_step):
            self.log_img(pl_module, batch, batch_idx, split="train")

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):#每个epoch validate一次
        if self.test_dataset:
            return
        if not self.disabled and pl_module.global_step > 0:
            self.log_img(pl_module, batch, batch_idx, split="val")
        if hasattr(pl_module, 'calibrate_grad_norm'):
            if (pl_module.calibrate_grad_norm and batch_idx % 25 == 0) and batch_idx > 0:
                self.log_gradients(trainer, pl_module, batch_idx=batch_idx)


class CUDACallback(Callback):
    # see https://github.com/SeanNaren/minGPT/blob/master/mingpt/callback.py
    @staticmethod
    def _gpu(trainer):
        dev = getattr(getattr(trainer, "strategy", None), "root_device", None)
        return int(getattr(dev, "index", 0) or 0)

    def on_train_epoch_start(self, trainer, pl_module):
        # Reset the memory use counter
        if pl_module.device.type != "cuda":
            return
        gpu = self._gpu(trainer)
        torch.cuda.reset_peak_memory_stats(gpu)
        torch.cuda.synchronize(gpu)
        self.start_time = time.time()

    def on_train_epoch_end(self, trainer, pl_module):
        if pl_module.device.type != "cuda":
            return
        gpu = self._gpu(trainer)
        torch.cuda.synchronize(gpu)
        max_memory = torch.cuda.max_memory_allocated(gpu) / 2 ** 20
        epoch_time = time.time() - self.start_time

        try:
            max_memory = trainer.training_type_plugin.reduce(max_memory)
            epoch_time = trainer.training_type_plugin.reduce(epoch_time)

            rank_zero_info(f"Average Epoch time: {epoch_time:.2f} seconds")
            rank_zero_info(f"Average Peak memory {max_memory:.2f}MiB")
        except AttributeError:
            pass


class ModeSwapCallback(Callback):

    def __init__(self, swap_step=2000):
        super().__init__()
        self.is_frozen = False
        self.swap_step = swap_step

    def on_train_epoch_start(self, trainer, pl_module):
        if trainer.global_step < self.swap_step and not self.is_frozen:
            self.is_frozen = True
            trainer.optimizers = [pl_module.configure_opt_embedding()]

        if trainer.global_step > self.swap_step and self.is_frozen:
            self.is_frozen = False
            trainer.optimizers = [pl_module.configure_opt_model()]


@torch.no_grad()
def load_background_bank(manager, path):
    """Check all required classes and shapes before freezing Stage-A tokens."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    tokens = saved.get("bg_token_embeddings", {})
    expected = manager.bg_token_embeddings
    for key, param in expected.items():
        if key not in tokens or tokens[key].shape != param.shape:
            raise ValueError(f"Missing or incompatible background tokens for {key} in {path}")
    for key, param in expected.items():
        param.copy_(tokens[key])
    print(f"[BgTokenTI] loaded {len(expected)} classes from {path}")


def configure_run(opt, now):
    """Resume in place with -r, or fork with --resume_from_checkpoint and --logdir."""
    if opt.name and opt.resume:
        raise ValueError(
            "-n/--name and -r/--resume cannot be specified both."
            "If you want to resume training in a new log folder, "
            "use -n/--name in combination with --resume_from_checkpoint"
        )
    if opt.resume:
        path = os.path.abspath(opt.resume)
        if os.path.isfile(path):
            if os.path.basename(os.path.dirname(path)) != "checkpoints":
                raise ValueError("For a standalone snapshot use --resume_from_checkpoint "
                                 "with --base and a separate --logdir")
            logdir = os.path.dirname(os.path.dirname(path))
            ckpt = path
        else:
            logdir = path
            ckpt = os.path.join(logdir, "checkpoints", "last.ckpt")

        opt.resume_from_checkpoint = ckpt
        base_configs = sorted(glob.glob(os.path.join(logdir, "configs/*.yaml")))
        opt.base = base_configs + opt.base
        nowname = os.path.basename(logdir)
    else:
        if opt.name:
            name = "_" + opt.name
        elif opt.base:
            cfg_fname = os.path.split(opt.base[0])[-1]
            cfg_name = os.path.splitext(cfg_fname)[0]
            name = "_" + cfg_name
        else:
            name = ""

        nowname = now + name + opt.postfix
        logdir = os.path.join(opt.logdir, "anomaly-checkpoints")

    validate_training_checkpoint(opt.resume_from_checkpoint)
    return nowname, logdir


if __name__ == "__main__":
    opt, unknown = parse_options()
    now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    sys.path.append(os.getcwd())
    nowname, logdir = configure_run(opt, now)
    ckptdir = os.path.join(logdir, "checkpoints")
    cfgdir = os.path.join(logdir, "configs")
    seed_everything(opt.seed)

    try:
        # init and save configs
        configs = [OmegaConf.load(cfg) for cfg in opt.base]
        cli = OmegaConf.from_dotlist(unknown)
        config = OmegaConf.merge(*configs, cli)
        lightning_config = config.pop("lightning", OmegaConf.create())
        # merge trainer cli with config
        trainer_config = lightning_config.get("trainer", OmegaConf.create())
        # default to ddp
        trainer_config["accelerator"] = "ddp"
        for k in nondefault_trainer_args(opt):
            trainer_config[k] = getattr(opt, k)
        if not "gpus" in trainer_config:
            del trainer_config["accelerator"]
            cpu = True
        else:
            gpuinfo = trainer_config["gpus"]
            print(f"Running on GPUs {gpuinfo}")
            cpu = False
        trainer_opt = argparse.Namespace(**trainer_config)
        lightning_config.trainer = trainer_config

        # model

        # config.model.params.personalization_config.params.init_word = opt.init_word
        config.model.params.personalization_config.params.embedding_manager_ckpt = opt.embedding_manager_ckpt
        if opt.placeholder_string:
            config.model.params.personalization_config.params.placeholder_strings = [opt.placeholder_string]

        if opt.init_word:
            config.model.params.personalization_config.params.initializer_words[0] = opt.init_word
        _sdpa = int(getattr(opt, "use_sdpa", -1))
        if _sdpa >= 0:
            config.model.params.unet_config.params.use_sdpa = _sdpa
        for key in ("fused_adam", "cache_image_posterior", "vae_encode_fp32"):
            if getattr(opt, key) is not None:
                config.model.params[key] = bool(getattr(opt, key))
        if opt.actual_resume:
            model = load_model_from_config(config, opt.actual_resume)
        else:
            model = instantiate_from_config(config.model)
        if hasattr(model, "monitor"):
            config.model.params.monitor = model.monitor
        if opt.spatial_encoder_embedding:
            model.prepare_spatial_encoder(
                optimze_together=True, data_enhance=opt.data_enhance,
                psp_lite=bool(int(getattr(opt, 'psp_lite', 0))),
                psp_inner_channels=int(getattr(opt, 'psp_inner_channels', 512)))
        elif opt.spatial_encoder:
            model.prepare_spatial_encoder(
                psp_lite=bool(int(getattr(opt, 'psp_lite', 0))),
                psp_inner_channels=int(getattr(opt, 'psp_inner_channels', 512)))

        stage = str(getattr(opt, 'stage', 'single'))
        _lora_cfg = config.model.params.get("lora", {}) or {}
        _lora_enable = int(getattr(opt, "lora_enable", 0)) or int(
            bool(_lora_cfg.get("enable", False)))
        _lora_mode = str(_lora_cfg.get("mode", getattr(opt, "lora_mode", "dual")))
        if _lora_enable:
            _targets = _lora_cfg.get("target_modules")
            if not _targets:
                _targets = getattr(opt, "lora_target_modules", "to_q,to_k,to_v,to_out.0")
            targets = [x.strip() for x in str(_targets).split(",") if x.strip()]
            _rank = int(_lora_cfg.get("rank", getattr(opt, "lora_rank", 16)))
            _alpha = float(_lora_cfg.get("alpha", getattr(opt, "lora_alpha", 16.0)))
            _dropout = float(_lora_cfg.get("dropout", getattr(opt, "lora_dropout", 0.05)))
            model.enable_lora(
                rank=_rank, alpha=_alpha,
                dropout=_dropout, targets=targets)
            model.lora_lr = float(_lora_cfg.get("lr", getattr(opt, "lora_lr", 1e-4)))
            _lora_init = str(_lora_cfg.get("init_ckpt", getattr(opt, "lora_init_ckpt", "")) or "")
            if _lora_init:
                if not os.path.isfile(_lora_init):
                    raise FileNotFoundError(
                        f"LoRA init checkpoint not found: {_lora_init}")
                model.load_lora(_lora_init, bank='0')
            if stage == 'A' and _lora_mode == 'dual':
                # Stage-A has its own anomaly bank; bank 0 stays frozen.
                model.enable_stage_a_lora(
                    rank=_rank, alpha=_alpha, dropout=_dropout)
            elif stage == 'A':
                model.lora_train_bank = '0'
                print("[LoRA] single shared bank (Stage-A mode=single)")
            if stage == '0' and int(getattr(opt, 'stage0_flex_lora', 0)):
                model.stage0_flex_lora = True
                model.stage0_flex_switch_step = int(
                    getattr(opt, 'stage0_flex_switch_step', 4000))
                model._stage0_flex_tokens = None
                print(f"[Stage-0 flex] switch_step={model.stage0_flex_switch_step}")
            print("[LoRA] trainable params: "
                  f"{sum(p.numel() for p in model.lora_parameters()):,}")
        if int(getattr(opt, 'bg_token_enable', 0)) and \
                model.embedding_manager is not None:
            em = model.embedding_manager
            em.training_stage = stage
            em.prepare_bg_token_embeddings(
                k_bg=int(getattr(opt, 'bg_token_k', 4)),
                init_word='background')
            bg_ckpt = str(getattr(opt, 'bg_token_ckpt', '') or '')
            if bg_ckpt:
                load_background_bank(em, bg_ckpt)
            elif stage == 'A' and not opt.resume_from_checkpoint:
                raise ValueError("Stage-A requires --bg_token_ckpt or a full training checkpoint")
        if stage == '0':
            if not opt.bg_token_enable:
                raise ValueError("Stage-0 requires --bg_token_enable 1")
            model.training_stage = '0'
            model.stage0_val_bg_mask = bool(int(opt.stage0_val_bg_mask))
            em = model.embedding_manager
            em.training_stage = '0'
            for p in em.string_to_param_dict.parameters():
                p.requires_grad_(False)
            if getattr(em, 'spatial_encoder_model', None) is not None:
                for p in em.spatial_encoder_model.parameters():
                    p.requires_grad_(False)
            for p in em.bg_token_embeddings.parameters():
                p.requires_grad_(True)
            em.bg_token_frozen = False
            print('[Stage-0] bg-token training: class TI frozen, '
                  'PSP frozen, bg tokens trainable')
        if stage == 'A':
            if not int(getattr(opt, 'bg_token_enable', 0)):
                raise ValueError(
                    "--stage A requires --bg_token_enable 1 and a Stage-0 "
                    "--bg_token_ckpt; Stage-A principal uses frozen bg tokens")
            model.training_stage = 'A'
            em = model.embedding_manager
            em.training_stage = 'A'
            em.freeze_bg_token_embeddings(True)
            for p in em.string_to_param_dict.parameters():
                p.requires_grad_(
                    not bool(int(opt.stage_a_freeze_class_ti)))
            if getattr(em, 'spatial_encoder_model', None) is not None:
                for p in em.spatial_encoder_model.parameters():
                    p.requires_grad_(
                        not bool(int(opt.stage_a_freeze_psp)))
            print('[Stage-A] bg tokens frozen; '
                  f"class TI trainable={not bool(opt.stage_a_freeze_class_ti)}, "
                  f"PSP trainable={not bool(opt.stage_a_freeze_psp)}")
        if stage == 'B':
            if not str(getattr(opt, 'stage_a_ckpt_root', '') or ''):
                raise ValueError(
                    "--stage B requires --stage_a_ckpt_root pointing to a "
                    "trained Stage-A run")
            model.enable_stage_b_residual(
                stage_a_ckpt_root=str(opt.stage_a_ckpt_root),
                init_from=str(getattr(opt, 'stage_b_init_from', 'random')),
                cfg_b=float(getattr(opt, 'cfg_b', 1.0)))
            if bool(getattr(opt, 'stage_b_no_psp', False)):
                em = model.embedding_manager
                em.spatial_encoder = False
                print("[Stage-B] noPSP: residual branch PSP disabled; "
                      "Stage-A frozen PSP remains active")
        # Training mask projection (LFP by default).
        model.mask_pool_type = str(getattr(opt, 'mask_pool_type', 'tbf'))
        model.lfp_cache_enable = bool(int(getattr(opt, 'lfp_cache_enable', 1)))
        if opt.bg_token_freeze and model.embedding_manager is not None and not (
                stage == '0' and model.stage0_flex_lora):
            model.embedding_manager.freeze_bg_token_embeddings(True)
        if opt.test_dataset:
            model.prepare_test_dataset(opt.sample_name,opt.anomaly_name)
        if opt.attention_mask:
            model.attention_mask=True
            model.model.diffusion_model.attention_mask=True
        if opt.log_loss:
            model.log_loss=True
        # trainer and callbacks
        trainer_kwargs = dict()

        # default logger configs
        default_logger_cfgs = {
            "wandb": {
                "target": "pytorch_lightning.loggers.WandbLogger",
                "params": {
                    "name": nowname,
                    "save_dir": logdir,
                    "offline": opt.debug,
                    "id": nowname,
                }
            },
            "testtube": {
                "target": "pytorch_lightning.loggers.TestTubeLogger",
                "params": {
                    "name": "testtube",
                    "save_dir": logdir,
                }
            },
        }
        if not hasattr(pl.loggers, "TestTubeLogger"):
            # PyTorch Lightning 1.9 removed TestTubeLogger; use CSVLogger
            # on environments without the legacy logger.
            default_logger_cfgs["testtube"] = {
                "target": "pytorch_lightning.loggers.CSVLogger",
                "params": {"save_dir": logdir, "name": nowname},
            }
        default_logger_cfg = default_logger_cfgs["testtube"]
        if "logger" in lightning_config:
            logger_cfg = lightning_config.logger
        else:
            logger_cfg = OmegaConf.create()
        logger_cfg = OmegaConf.merge(default_logger_cfg, logger_cfg)
        trainer_kwargs["logger"] = instantiate_from_config(logger_cfg)

        # modelcheckpoint - use TrainResult/EvalResult(checkpoint_on=metric) to
        # specify which metric is used to determine best models
        default_modelckpt_cfg = {
            "target": "pytorch_lightning.callbacks.ModelCheckpoint",
            "params": {
                "dirpath": ckptdir,
                "filename": "{epoch:06}",
                "verbose": True,
                "save_last": True,
            }
        }
        if hasattr(model, "monitor"):
            print(f"Monitoring {model.monitor} as checkpoint metric.")
            default_modelckpt_cfg["params"]["monitor"] = model.monitor
            default_modelckpt_cfg["params"]["save_top_k"] = 1

        if "modelcheckpoint" in lightning_config:
            modelckpt_cfg = lightning_config.modelcheckpoint
        else:
            modelckpt_cfg = OmegaConf.create()
        modelckpt_cfg = OmegaConf.merge(default_modelckpt_cfg, modelckpt_cfg)
        print(f"Merged modelckpt-cfg: \n{modelckpt_cfg}")
        if version.parse(pl.__version__) < version.parse('1.4.0'):
            trainer_kwargs["checkpoint_callback"] = instantiate_from_config(modelckpt_cfg)

        # add callback which sets up log directory
        default_callbacks_cfg = {
            "setup_callback": {
                "target": "main.SetupCallback",
                "params": {
                    "resume": opt.resume,
                    "now": now,
                    "logdir": logdir,
                    "ckptdir": ckptdir,
                    "cfgdir": cfgdir,
                    "config": config,
                    "lightning_config": lightning_config,
                }
            },
            "image_logger": {
                "target": "main.ImageLogger",
                "params": {
                    "batch_frequency": 750,
                    "max_images": 4,
                    "clamp": True,
                    "test_dataset":opt.test_dataset,
                    "sample_name": opt.sample_name,
                    "anomaly_name":opt.anomaly_name,
                    "attention_mask":opt.attention_mask
                }
            },
            "learning_rate_logger": {
                "target": "main.LearningRateMonitor",
                "params": {
                    "logging_interval": "step",
                    # "log_momentum": True
                }
            },
            "cuda_callback": {
                "target": "main.CUDACallback"
            },
        }
        if version.parse(pl.__version__) >= version.parse('1.4.0'):
            default_callbacks_cfg.update({'checkpoint_callback': modelckpt_cfg})

        if "callbacks" in lightning_config:
            callbacks_cfg = lightning_config.callbacks
        else:
            callbacks_cfg = OmegaConf.create()

        if 'metrics_over_trainsteps_checkpoint' in callbacks_cfg:
            print(
                'Caution: Saving checkpoints every n train steps without deleting. This might require some free space.')
            default_metrics_over_trainsteps_ckpt_dict = {
                'metrics_over_trainsteps_checkpoint':
                    {"target": 'pytorch_lightning.callbacks.ModelCheckpoint',
                     'params': {
                         "dirpath": os.path.join(ckptdir, 'trainstep_checkpoints'),
                         "filename": "{epoch:06}-{step:09}",
                         "verbose": True,
                         'save_top_k': -1,
                         'every_n_train_steps': 10000,
                         'save_weights_only': True
                     }
                     }
            }
            default_callbacks_cfg.update(default_metrics_over_trainsteps_ckpt_dict)

        callbacks_cfg = OmegaConf.merge(default_callbacks_cfg, callbacks_cfg)
        if 'ignore_keys_callback' in callbacks_cfg and hasattr(trainer_opt, 'resume_from_checkpoint'):
            callbacks_cfg.ignore_keys_callback.params['ckpt_path'] = trainer_opt.resume_from_checkpoint
        elif 'ignore_keys_callback' in callbacks_cfg:
            del callbacks_cfg['ignore_keys_callback']

        trainer_kwargs["callbacks"] = [instantiate_from_config(callbacks_cfg[k]) for k in callbacks_cfg]
        trainer_kwargs["max_steps"] = trainer_opt.max_steps
        if int(getattr(opt, 'override_max_steps', 0)) > 0:
            trainer_kwargs["max_steps"] = int(opt.override_max_steps)
            print(f'Override max_steps to {trainer_kwargs["max_steps"]}')
        trainer = Trainer.from_argparse_args(trainer_opt, **trainer_kwargs)
        trainer.logdir = logdir  ###
        if opt.spatial_encoder_embedding:
            config.data.params.train.params.mvtec_path = opt.mvtec_path
            config.data.params.train.target = 'ldm.data.personalized.Personalized_mvtec_encoder'
            config.data.params.train.params.data_enhance=opt.data_enhance
            if opt.random_mask:
                config.data.params.train.params.random_mask = True
            config.data.params.validation.params.mvtec_path = opt.mvtec_path
            config.data.params.validation.target = 'ldm.data.personalized.Personalized_mvtec_encoder'
            config.data.params.validation.params.set = 'validate'
        elif opt.spatial_encoder:
            config.data.params.train.target = 'ldm.data.personalized.PersonalizedBase_json'
            config.data.params.validation.target = 'ldm.data.personalized.PersonalizedBase_json'
            #config.data.params.train.params.data_root = opt.data_root + '/train'
        # data
        elif opt.test_dataset:
            config.data.params.train.target = 'ldm.data.personalized.Personalized_mvtec'
            config.data.params.train.params.sample_name = opt.sample_name
            config.data.params.train.params.anomaly_name = opt.anomaly_name

            config.data.params.validation.target = 'ldm.data.personalized.Personalized_mvtec'
            config.data.params.validation.params.sample_name = opt.sample_name
            config.data.params.validation.params.anomaly_name = opt.anomaly_name
        else:
            config.data.params.train.params.data_root = opt.data_root+'/train'
            config.data.params.validation.params.data_root = opt.data_root+'/test'
        # Stage-0: only background supervision (normal + inverted anomaly mask)
        if str(getattr(opt, 'stage', '')) == '0':
            if not opt.spatial_encoder_embedding:
                raise ValueError(
                    "--stage 0 requires --spatial_encoder_embedding so the "
                    "mask-encoder dataset is selected")
            config.data.params.train.params.set = 'bg_only'
            config.data.params.validation.params.set = 'validate'
            print('[Stage-0] dataset set=bg_only')
        #data = instantiate_from_config(config.data)

        data = instantiate_from_config(config.data)
        data.prepare_data()
        data.setup()
        print("#### Data #####")
        for k in data.datasets:
            print(f"{k}, {data.datasets[k].__class__.__name__}, {len(data.datasets[k])}")

        # configure learning rate
        bs, base_lr = config.data.params.batch_size, config.model.base_learning_rate
        if not cpu:
            ngpu = len(lightning_config.trainer.gpus.strip(",").split(','))
        else:
            ngpu = 1
        if 'accumulate_grad_batches' in lightning_config.trainer:
            accumulate_grad_batches = lightning_config.trainer.accumulate_grad_batches
        else:
            accumulate_grad_batches = 1
        print(f"accumulate_grad_batches = {accumulate_grad_batches}")
        lightning_config.trainer.accumulate_grad_batches = accumulate_grad_batches
        if opt.scale_lr:
            model.learning_rate = accumulate_grad_batches * ngpu * bs * base_lr
            print(
                "Setting learning rate to {:.2e} = {} (accumulate_grad_batches) * {} (num_gpus) * {} (batchsize) * {:.2e} (base_lr)".format(
                    model.learning_rate, accumulate_grad_batches, ngpu, bs, base_lr))
        else:
            model.learning_rate = base_lr
            print("++++ NOT USING LR SCALING ++++")
            print(f"Setting learning rate to {model.learning_rate:.2e}")


        # allow checkpointing via USR1
        def melk(*args, **kwargs):
            # run all checkpoint hooks
            if trainer.global_rank == 0:
                print("Summoning checkpoint.")
                ckpt_path = os.path.join(ckptdir, "last.ckpt")
                trainer.save_checkpoint(ckpt_path)


        def divein(*args, **kwargs):
            if trainer.global_rank == 0:
                import pudb;
                pudb.set_trace()


        import signal

        signal.signal(signal.SIGUSR1, melk)
        signal.signal(signal.SIGUSR2, divein)

        # run
        if opt.train:
            try:
                trainer.fit(model, data)
            except Exception:
                # A failed restore must never replace the last known good checkpoint
                # or its matching inference files with partially initialized weights.
                if not opt.resume_from_checkpoint:
                    melk()
                raise
        if not opt.no_test and not trainer.interrupted:
            trainer.test(model, data)
    except Exception:
        if opt.debug and trainer.global_rank == 0:
            try:
                import pudb as debugger
            except ImportError:
                import pdb as debugger
            debugger.post_mortem()
        raise
    finally:
        # move newly created debug project to debug_runs
        if opt.debug and not opt.resume and trainer.global_rank == 0:
            dst, name = os.path.split(logdir)
            dst = os.path.join(dst, "debug_runs", name)
            os.makedirs(os.path.split(dst)[0], exist_ok=True)
            os.rename(logdir, dst)
        if "trainer" in locals() and trainer.global_rank == 0:
            print(trainer.profiler.summary())
