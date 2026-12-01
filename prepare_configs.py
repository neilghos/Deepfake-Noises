import argparse
import os
import random
from glob import glob

ROOT = os.path.dirname(os.path.abspath(__file__))
TWIND_OUT = f"{ROOT}/datasets/TwinD"
TWIND_CFG = f"{ROOT}/config/datasets/TwinD"
ZS_OUT = f"{ROOT}/datasets/ZeroShot"
ZS_CFG = f"{ROOT}/config/datasets/ZeroShot"
IMG_EXTS = (".png", ".jpg", ".jpeg")


def prepare_twind(seed: int = 42):
    if not os.path.isdir(TWIND_OUT):
        print(f"Skipping TwinD (not found: {TWIND_OUT})")
        return

    all_pngs = sorted(glob(f"{TWIND_OUT}/*/*/*/*.png"))
    split_paths = {}
    for p in all_pngs:
        parts = p.split("/")
        dataset, method, video, frame = parts[-4], parts[-3], parts[-2], parts[-1]
        split_paths.setdefault((dataset, method, video), []).append(
            f"datasets/TwinD/{dataset}/{method}/{video}/{frame}"
        )

    rng = random.Random(seed)
    all_base_videos = sorted({(d, v.split("_")[0]) for d, _, v in split_paths})
    rng.shuffle(all_base_videos)
    val_count = max(1, int(0.1 * len(all_base_videos)))
    val_bases = set(all_base_videos[:val_count])

    os.makedirs(f"{TWIND_CFG}/train", exist_ok=True)
    os.makedirs(f"{TWIND_CFG}/val", exist_ok=True)

    datasets_methods = sorted({(d, m) for d, m, _ in split_paths})
    for dataset, method in datasets_methods:
        trn_lines, val_lines = [], []
        for (d, m, v), paths in split_paths.items():
            if d != dataset or m != method:
                continue
            target = val_lines if (d, v.split("_")[0]) in val_bases else trn_lines
            target.extend(sorted(paths))

        tag = f"{dataset}_{method}".replace("+", "p")
        with open(f"{TWIND_CFG}/train/{tag}.txt", "w") as f:
            f.write("\n".join(trn_lines) + ("\n" if trn_lines else ""))
        with open(f"{TWIND_CFG}/val/{tag}.txt", "w") as f:
            f.write("\n".join(val_lines) + ("\n" if val_lines else ""))
        print(f"TwinD/{tag}: train={len(trn_lines)}, val={len(val_lines)}")


def prepare_zeroshot():
    if not os.path.isdir(ZS_OUT):
        print(f"Skipping ZeroShot (not found: {ZS_OUT})")
        return

    os.makedirs(ZS_CFG, exist_ok=True)
    for name in sorted(os.listdir(ZS_OUT)):
        ds_dir = f"{ZS_OUT}/{name}"
        if not os.path.isdir(ds_dir) or name.startswith("."):
            continue
        paths = sorted(
            os.path.relpath(p, ROOT)
            for p in glob(f"{ds_dir}/**/*.*", recursive=True)
            if p.lower().endswith(IMG_EXTS)
        )
        with open(f"{ZS_CFG}/{name}.txt", "w") as f:
            f.write("\n".join(paths) + ("\n" if paths else ""))
        print(f"ZeroShot/{name}: {len(paths)} images")


def main():
    parser = argparse.ArgumentParser(description="Generate .txt split configs from datasets/TwinD and datasets/ZeroShot.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for TwinD 90/10 video-disjoint split")
    args = parser.parse_args()

    prepare_twind(seed=args.seed)
    prepare_zeroshot()


if __name__ == "__main__":
    main()
