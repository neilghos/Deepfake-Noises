import os
import random
from typing import Callable

from PIL import Image, ImageFile
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True


class PairedDeepfakeDataset(Dataset):
    def __init__(
        self,
        files_with_paths: list[str] | dict[str, list[str]],
        preprocess: None | Callable = None,
        augmentations: None | Callable = None,
    ):
        self.preprocess = preprocess
        self.augmentations = augmentations

        if isinstance(files_with_paths, dict):
            txt_files = [f for sublist in files_with_paths.values() for f in sublist]
        else:
            txt_files = list(files_with_paths)

        all_paths = []
        for txt_file in sorted(set(txt_files)):
            root = txt_file.rsplit("/", 1)[0]
            with open(txt_file, "r") as f:
                for line in f:
                    p = line.strip()
                    if not p:
                        continue
                    if not os.path.exists(p):
                        p = f"{root}/{p}"
                    all_paths.append(p)

        real_paths = []
        fake_paths = []
        real_by_frame = {}
        real_by_video = {}

        for p in all_paths:
            parts = p.split("/")
            dataset, source, video, frame = parts[-4], parts[-3], parts[-2], parts[-1]
            if "real" in source:
                real_paths.append(p)
                real_by_frame[(dataset, video, frame)] = p
                real_by_video.setdefault((dataset, video), []).append(p)
            else:
                fake_paths.append(p)

        self.pairs = []
        for fp in fake_paths:
            parts = fp.split("/")
            dataset, video, frame = parts[-4], parts[-2], parts[-1]
            base_video = video.split("_")[0]

            rp = real_by_frame.get((dataset, base_video, frame))
            if rp is None:
                rp = real_by_frame.get((dataset, video, frame))
            if rp is None and (dataset, base_video) in real_by_video:
                rp = random.choice(real_by_video[(dataset, base_video)])
            if rp is None:
                rp = random.choice(real_paths)

            self.pairs.append((rp, fp))

    def print_statistics(self):
        print(f"PairedDeepfakeDataset: {len(self.pairs)} pairs")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        real_path, fake_path = self.pairs[idx]
        real_img = Image.open(real_path).convert("RGB")
        fake_img = Image.open(fake_path).convert("RGB")

        if self.augmentations is not None:
            real_img = self.augmentations(real_img)
            fake_img = self.augmentations(fake_img)

        if self.preprocess is not None:
            real_img = self.preprocess(real_img)
            fake_img = self.preprocess(fake_img)

        return {"real_image": real_img, "fake_image": fake_img}
