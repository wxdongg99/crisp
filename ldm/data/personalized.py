import os
import numpy as np
import PIL
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
import json
import random
from .mask_generate import generate_mask


def _pil_resample(name):
    """Pillow 9/10 compatible resampling constant."""
    if name == "LINEAR":
        name = "BILINEAR"
    resampling = getattr(PIL.Image, "Resampling", PIL.Image)
    return getattr(resampling, name, getattr(PIL.Image, name))

from .dataset_paths import (
    anomaly_slice,
    list_image_files,
    list_image_files_recursive,
    normalize_gt_mask_array,
    pair_image_mask_files,
    parse_name_anomaly_file,
)
import cv2
from utils import random_transform
import numpy as np
imagenet_templates_smallest = [
    'a photo of a {}',
]

imagenet_templates_small = [
    'a photo of a {}',
    'a rendering of a {}',
    'a cropped photo of the {}',
    'the photo of a {}',
    'a photo of a clean {}',
    'a photo of a dirty {}',
    'a dark photo of the {}',
    'a photo of my {}',
    'a photo of the cool {}',
    'a close-up photo of a {}',
    'a bright photo of the {}',
    'a cropped photo of a {}',
    'a photo of the {}',
    'a good photo of the {}',
    'a photo of one {}',
    'a close-up photo of the {}',
    'a rendition of the {}',
    'a photo of the clean {}',
    'a rendition of a {}',
    'a photo of a nice {}',
    'a good photo of a {}',
    'a photo of the nice {}',
    'a photo of the small {}',
    'a photo of the weird {}',
    'a photo of the large {}',
    'a photo of a cool {}',
    'a photo of a small {}',
    'an illustration of a {}',
    'a rendering of a {}',
    'a cropped photo of the {}',
    'the photo of a {}',
    'an illustration of a clean {}',
    'an illustration of a dirty {}',
    'a dark photo of the {}',
    'an illustration of my {}',
    'an illustration of the cool {}',
    'a close-up photo of a {}',
    'a bright photo of the {}',
    'a cropped photo of a {}',
    'an illustration of the {}',
    'a good photo of the {}',
    'an illustration of one {}',
    'a close-up photo of the {}',
    'a rendition of the {}',
    'an illustration of the clean {}',
    'a rendition of a {}',
    'an illustration of a nice {}',
    'a good photo of a {}',
    'an illustration of the nice {}',
    'an illustration of the small {}',
    'an illustration of the weird {}',
    'an illustration of the large {}',
    'an illustration of a cool {}',
    'an illustration of a small {}',
    'a depiction of a {}',
    'a rendering of a {}',
    'a cropped photo of the {}',
    'the photo of a {}',
    'a depiction of a clean {}',
    'a depiction of a dirty {}',
    'a dark photo of the {}',
    'a depiction of my {}',
    'a depiction of the cool {}',
    'a close-up photo of a {}',
    'a bright photo of the {}',
    'a cropped photo of a {}',
    'a depiction of the {}',
    'a good photo of the {}',
    'a depiction of one {}',
    'a close-up photo of the {}',
    'a rendition of the {}',
    'a depiction of the clean {}',
    'a rendition of a {}',
    'a depiction of a nice {}',
    'a good photo of a {}',
    'a depiction of the nice {}',
    'a depiction of the small {}',
    'a depiction of the weird {}',
    'a depiction of the large {}',
    'a depiction of a cool {}',
    'a depiction of a small {}',
]

imagenet_dual_templates_small = [
    'a photo of a {} with {}',
    'a rendering of a {} with {}',
    'a cropped photo of the {} with {}',
    'the photo of a {} with {}',
    'a photo of a clean {} with {}',
    'a photo of a dirty {} with {}',
    'a dark photo of the {} with {}',
    'a photo of my {} with {}',
    'a photo of the cool {} with {}',
    'a close-up photo of a {} with {}',
    'a bright photo of the {} with {}',
    'a cropped photo of a {} with {}',
    'a photo of the {} with {}',
    'a good photo of the {} with {}',
    'a photo of one {} with {}',
    'a close-up photo of the {} with {}',
    'a rendition of the {} with {}',
    'a photo of the clean {} with {}',
    'a rendition of a {} with {}',
    'a photo of a nice {} with {}',
    'a good photo of a {} with {}',
    'a photo of the nice {} with {}',
    'a photo of the small {} with {}',
    'a photo of the weird {} with {}',
    'a photo of the large {} with {}',
    'a photo of a cool {} with {}',
    'a photo of a small {} with {}',
]

per_img_token_list = [
    'א', 'ב', 'ג', 'ד', 'ה', 'ו', 'ז', 'ח', 'ט', 'י', 'כ', 'ל', 'מ', 'נ', 'ס', 'ע', 'פ', 'צ', 'ק', 'ר', 'ש', 'ת',
]

class Personalized_mvtec_encoder(Dataset):
    def __init__(self,
                 mvtec_path,
                 size=None,
                 repeats=1,
                 interpolation="bicubic",
                 flip_p=0.5,
                 set="train",
                 placeholder_token="*",
                 per_image_tokens=False,
                 center_crop=False,
                 mixing_prob=0.25,
                 coarse_class_text=None,
                 data_enhance=False,
                 random_mask=False,
                 **kwargs
                 ):
        self.data_enhance=None
        self.set_tag=str(set)
        if data_enhance:
            self.data_enhance=random_transform()
        self.data_root=mvtec_path
        sample_anomaly_pairs = parse_name_anomaly_file(
            os.path.join('name-anomaly.txt'))
        self.data=[]
        if data_enhance:
            size=512
        self.size = size
        self.interpolation = {"linear": _pil_resample("LINEAR"),
                              "bilinear": _pil_resample("BILINEAR"),
                              "bicubic": _pil_resample("BICUBIC"),
                              "lanczos": _pil_resample("LANCZOS"),
                              }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)
        self.img_files = []
        for sample_name,anomaly_name in sample_anomaly_pairs:
            print(sample_name,anomaly_name)
            img_path=os.path.join(self.data_root,sample_name,'test',anomaly_name)
            mask_path=os.path.join(self.data_root,sample_name,'ground_truth',anomaly_name)
            img_files, mask_files = pair_image_mask_files(img_path, mask_path)
            selected = anomaly_slice(len(img_files), set)
            self.img_files.extend(img_files[selected])
            for img_filename, mask_filename in zip(img_files[selected], mask_files[selected]):
                image = Image.open(img_filename)
                mask = Image.open(mask_filename).convert("L")
                if not image.mode == "RGB":
                    image = image.convert("RGB")
                img = np.array(image).astype(np.uint8)
                mas = np.array(mask).astype(np.float32)
                image = Image.fromarray(img)
                mask = Image.fromarray(mas)
                image = image.resize((size, size), resample=self.interpolation)
                mask = mask.resize((size, size), resample=self.interpolation)
                image = np.array(image).astype(np.uint8)
                mask = normalize_gt_mask_array(np.array(mask))
                image= (image / 127.5 - 1.0).astype(np.float32)
                self.data.append((image,mask,sample_name+'+'+anomaly_name))

        # Stage-0 bg-token supervision: train only on background pixels.
        # Anomaly samples keep background (inverted mask = 1); normal images
        # are appended with an all-one mask.
        if set == 'bg_only':
            inverted = []
            for img, msk, name in self.data:
                bg = 1.0 - msk.astype(np.float32)
                bg = (bg >= 0.5).astype(np.float32)
                inverted.append((img, bg, name))
            self.data = inverted
            n_anomaly = len(self.data)
            normal_images = {}
            normal_mask = np.ones((size, size), dtype=np.float32)
            for sample_name, anomaly_name in sample_anomaly_pairs:
                cls_key = sample_name + '+' + anomaly_name
                good_dir = os.path.join(
                    self.data_root, sample_name, 'train', 'good')
                # ZJU stores all normal training images in train/good/all.
                all_dir = os.path.join(good_dir, 'all')
                per_class_dir = os.path.join(good_dir, anomaly_name)
                if os.path.isdir(all_dir):
                    good_dir = all_dir
                elif os.path.isdir(per_class_dir):
                    good_dir = per_class_dir
                if not os.path.isdir(good_dir):
                    print(f'[BgOnly] WARN: missing normal dir {good_dir}')
                    continue
                good_files = list_image_files(good_dir)
                for fname in good_files:
                    path = os.path.join(good_dir, fname)
                    self.img_files.append(path)
                    if path not in normal_images:
                        with Image.open(path) as source:
                            image = source.convert('RGB').resize(
                                (size, size), resample=self.interpolation)
                            normal_images[path] = (np.asarray(image) / 127.5 - 1.0).astype(np.float32)
                    # Keep one sample per class, sharing the decoded pixels.
                    self.data.append((normal_images[path], normal_mask, cls_key))
            if not normal_images:
                raise ValueError(f"[BgOnly] No normal training images under {self.data_root}")
            print(f'[BgOnly] {n_anomaly} anomaly background crops + '
                  f'{len(self.data) - n_anomaly} normal samples '
                  f'({len(normal_images)} unique files)')

        self.num_images = len(self.data)
        self._length = self.num_images

        self.placeholder_token = placeholder_token

        self.per_image_tokens = per_image_tokens
        self.center_crop = center_crop
        self.mixing_prob = mixing_prob

        self.coarse_class_text = coarse_class_text

        if per_image_tokens:
            assert self.num_images < len(per_img_token_list), f"Can't use per-image tokens when the training set contains more than {len(per_img_token_list)} tokens. To enable larger sets, add more tokens to 'per_img_token_list'."

        if set in ("train", "bg_only"):
            self._length = self.num_images * repeats
        else:
            # Validation must cover every held-out sample, not a fixed 4-item
            # prefix (which also made the split look smaller than it was).
            self._length = self.num_images
        self.random_mask=random_mask



    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        idx=idx%self.num_images
        example = {}


        placeholder_string = self.placeholder_token
        if self.coarse_class_text:
            placeholder_string = f"{self.coarse_class_text} {placeholder_string}"

        if self.per_image_tokens and np.random.uniform() < self.mixing_prob:
            text = random.choice(imagenet_dual_templates_small).format(placeholder_string, per_img_token_list[idx])
        else:
            text = random.choice(imagenet_templates_small).format(placeholder_string)
        image=self.data[idx][0]
        if self.random_mask:
            mask=generate_mask(256)
        else:
            mask=self.data[idx][1]
        example["caption"] = text
        example["image"] = image
        example["mask"] = mask
        example["name"]=self.data[idx][2]
        # Stable per-sample key for the LFP cache.  The split tag prevents
        # train/validation collisions (their local indices both start at 0).
        if not self.random_mask:
            example["data_uid"] = f"{self.set_tag}:{self.data[idx][2]}:{idx}"
        example["mask_is_background"] = self.set_tag == "bg_only"
        return example

class Personalized_mvtec_mask(Dataset):
    #返回sample_name的所有anomaly_name的mask
    def __init__(self,
                 mvtec_path,
                 sample_name,
                 anomaly_name,
                 size=256,
                 repeats=1,
                 interpolation="bicubic",
                 flip_p=0.5,
                 set="train",
                 placeholder_token="*",
                 per_image_tokens=False,
                 center_crop=False,
                 mixing_prob=0.25,
                 coarse_class_text=None,
                 **kwargs
                 ):
        self.data_root = mvtec_path
        self.img_path=os.path.join(self.data_root,sample_name,'test',anomaly_name)
        self.mask_path=os.path.join(self.data_root,sample_name,'ground_truth',anomaly_name)
        img_files, mask_files = pair_image_mask_files(
            self.img_path, self.mask_path)
        selected = anomaly_slice(len(img_files), set)
        self.img_files = img_files[selected]
        self.mask_files = mask_files[selected]
        self.num_images = len(self.img_files)
        self._length = self.num_images * (repeats if set == "train" else 1)

        self.placeholder_token = placeholder_token

        self.per_image_tokens = per_image_tokens
        self.center_crop = center_crop
        self.mixing_prob = mixing_prob

        self.coarse_class_text = coarse_class_text

        if per_image_tokens:
            assert self.num_images < len(per_img_token_list), f"Can't use per-image tokens when the training set contains more than {len(per_img_token_list)} tokens. To enable larger sets, add more tokens to 'per_img_token_list'."

        self.size = size
        self.interpolation = {"linear": _pil_resample("LINEAR"),
                              "bilinear": _pil_resample("BILINEAR"),
                              "bicubic": _pil_resample("BICUBIC"),
                              "lanczos": _pil_resample("LANCZOS"),
                              }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)
    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = {}
        placeholder_string = self.placeholder_token
        if self.coarse_class_text:
            placeholder_string = f"{self.coarse_class_text} {placeholder_string}"

        if self.per_image_tokens and np.random.uniform() < self.mixing_prob:
            text = random.choice(imagenet_dual_templates_small).format(placeholder_string, per_img_token_list[i % self.num_images])
        else:
            text = random.choice(imagenet_templates_small).format(placeholder_string)

        example["caption"] = text
        idx = i % self.num_images
        source_filename = self.mask_files[idx]
        image = Image.open(source_filename)
        if not image.mode == "RGB":
            image = image.convert("RGB")
        img = np.array(image).astype(np.uint8)
        image = Image.fromarray(img)
        if self.size is not None:
            image = image.resize((self.size, self.size), resample=self.interpolation)
        image = np.array(image).astype(np.uint8)
        example["image"] = (image / 127.5 - 1.0).astype(np.float32)
        return example


class Positive_sample_with_generated_mask(Dataset):
    #return the normal samples for sample_name with a randomly chosen mask.
    def __init__(self,
                 mvtec_path,
                 sample_name,
                 anomaly_name,
                 size=256,
                 repeats=1,
                 interpolation="bicubic",
                 flip_p=0.5,
                 set="train",
                 placeholder_token="*",
                 per_image_tokens=False,
                 center_crop=False,
                 mixing_prob=0.25,
                 coarse_class_text=None,
                 random_mask=False,
                 base_image_mode="rotate",
                 mask_start_index=0,
                 **kwargs
                 ):
        if base_image_mode not in ("rotate", "random"):
            raise ValueError(
                f"base_image_mode must be 'rotate' or 'random', "
                f"got {base_image_mode!r}")
        self.base_image_mode = base_image_mode
        self.name=sample_name + '+' + anomaly_name
        self.data_root = mvtec_path
        self.mask_root='./generated_mask'
        self.img_path=os.path.join(self.data_root,sample_name,'train','good')
        self.mask_path=os.path.join(self.mask_root,sample_name,anomaly_name)
        img_files=list_image_files(self.img_path)
        if img_files:
            img_files=[os.path.join(self.img_path, f) for f in img_files]
        else:
            img_files=list_image_files_recursive(self.img_path)
        mask_files=[
            os.path.join(self.mask_path, f)
            for f in list_image_files(self.mask_path)
        ]
        self.img_files=img_files
        self.mask_files=mask_files
        self.mask_start_index = int(mask_start_index or 0)
        if self.mask_start_index:
            self.mask_files = self.mask_files[self.mask_start_index:]
        self.num_images = len(self.mask_files)
        self._length = self.num_images

        self.placeholder_token = placeholder_token

        self.per_image_tokens = per_image_tokens
        self.center_crop = center_crop
        self.mixing_prob = mixing_prob

        self.coarse_class_text = coarse_class_text

        if per_image_tokens:
            assert self.num_images < len(per_img_token_list), f"Can't use per-image tokens when the training set contains more than {len(per_img_token_list)} tokens. To enable larger sets, add more tokens to 'per_img_token_list'."

        if set == "train":
            self._length = self.num_images * repeats
        else:
            self._length = 4

        self.size = size
        self.interpolation = {"linear": _pil_resample("LINEAR"),
                              "bilinear": _pil_resample("BILINEAR"),
                              "bicubic": _pil_resample("BICUBIC"),
                              "lanczos": _pil_resample("LANCZOS"),
                              }[interpolation]
        self.flip = transforms.RandomHorizontalFlip(p=flip_p)
        self.random_mask=random_mask
    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = {}


        placeholder_string = self.placeholder_token
        if self.coarse_class_text:
            placeholder_string = f"{self.coarse_class_text} {placeholder_string}"

        if self.per_image_tokens and np.random.uniform() < self.mixing_prob:
            text = random.choice(imagenet_dual_templates_small).format(placeholder_string, per_img_token_list[i % self.num_images])
        else:
            text = random.choice(imagenet_templates_small).format(placeholder_string)

        example["caption"] = text
        idx = i % self.num_images
        source_filename = self.mask_files[idx]
        if self.base_image_mode == "random":
            target_filename = self.img_files[
                random.randint(0, len(self.img_files) - 1)]
        else:
            # Uniformly cycle through normal base images (default).
            target_filename = self.img_files[
                (idx + self.mask_start_index) % len(self.img_files)]
        image = Image.open(target_filename)
        mask = Image.open(source_filename).convert("L")
        if not image.mode == "RGB":
            image = image.convert("RGB")
        img = np.array(image).astype(np.uint8)
        mas = np.array(mask).astype(np.float32)
        image = Image.fromarray(img)
        mask = Image.fromarray(mas)
        if self.size is not None:
            image = image.resize((self.size, self.size), resample=self.interpolation)
            mask = mask.resize((self.size, self.size), resample=self.interpolation)
            # mask = mask.resize((32, 32), resample=self.interpolation)
        # image = self.flip(image)
        # mask = self.flip(mask)
        image = np.array(image).astype(np.uint8)
        if self.random_mask:
            mask = generate_mask(self.size).numpy().astype(np.float32) * 255
        else:
            mask = np.array(mask)
        example["image"] = (image / 127.5 - 1.0).astype(np.float32)
        mask = normalize_gt_mask_array(mask)
        example["mask"] = mask
        example["name"]=self.name
        return example
