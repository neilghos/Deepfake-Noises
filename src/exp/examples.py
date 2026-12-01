from .. import config as C
from ..config import Config

experiments = {
    "example-training": [
        Config(
            backbone=C.Backbone.CLIP_L_14,
            head=C.Head.Linear,
            unfreeze_layers=["pre_layrnorm", "layer_norm1", "layer_norm2", "post_layernorm"],
            loss=C.Loss(ce_labels=1.0),
            run_dir="runs/example",
            trn_files=[
                "config/datasets/FF/test/DF.txt",
                "config/datasets/FF/test/F2F.txt",
                "config/datasets/FF/test/FS.txt",
                "config/datasets/FF/test/NT.txt",
                "config/datasets/FF/test/real.txt",
            ],
            val_files=[
                "config/datasets/FF/test/DF.txt",
                "config/datasets/FF/test/F2F.txt",
                "config/datasets/FF/test/FS.txt",
                "config/datasets/FF/test/NT.txt",
                "config/datasets/FF/test/real.txt",
            ],
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            batch_size=2,
            mini_batch_size=2,
            max_epochs=1,
            wandb=False,
            devices=[0],
        )
    ],
    "example-test": [
        Config(
            run_dir="runs/test",
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            batch_size=128,
            mini_batch_size=128,
            wandb=False,
            devices=[0],
        )
    ],
    "GenD_CLIP--CDFv2-example": [
        Config(
            run_dir="runs/test",
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            checkpoint="yermandy/GenD_CLIP_L_14",
            max_epochs=1,
            wandb=False,
            devices=[0],
        )
    ],
    "GenD_PE--CDFv2-example": [
        Config(
            run_dir="runs/test",
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            checkpoint="yermandy/GenD_PE_L",
            max_epochs=1,
            wandb=False,
            devices=[0],
        )
    ],
    "GenD_DINO--CDFv2-example": [
        Config(
            run_dir="runs/test",
            tst_files=[
                "config/datasets/CDFv2/test/Celeb-real.txt",
                "config/datasets/CDFv2/test/Celeb-synthesis.txt",
                "config/datasets/CDFv2/test/YouTube-real.txt",
            ],
            checkpoint="yermandy/GenD_DINOv3_L",
            max_epochs=1,
            wandb=False,
            devices=[0],
        )
    ],
    "noise-kl-zeroshot": [
        Config(
            model_type="noise_kl",
            backbone=C.Backbone.DINOv2_ViT_B,
            freeze_feature_extractor=True,
            unfreeze_layers=["layernorm"],
            load_pairs=True,
            run_dir="runs/noise_kl",
            trn_files=[
                "config/datasets/TwinD/train/FFpp_DF.txt",
                "config/datasets/TwinD/train/FFpp_F2F.txt",
                "config/datasets/TwinD/train/FFpp_FS.txt",
                "config/datasets/TwinD/train/FFpp_NT.txt",
                "config/datasets/TwinD/train/FFpp_real.txt",
            ],
            val_files=[
                "config/datasets/TwinD/val/FFpp_DF.txt",
                "config/datasets/TwinD/val/FFpp_F2F.txt",
                "config/datasets/TwinD/val/FFpp_FS.txt",
                "config/datasets/TwinD/val/FFpp_NT.txt",
                "config/datasets/TwinD/val/FFpp_real.txt",
            ],
            tst_files={
                "CelebDF": ["config/datasets/ZeroShot/CelebDF.txt"],
                "DFDC": ["config/datasets/ZeroShot/DFDC.txt"],
                "WildDeepfake": ["config/datasets/ZeroShot/WildDeepfake.txt"],
            },
            batch_size=512,
            mini_batch_size=32,
            num_workers=2,
            max_epochs=30,
            lr_scheduler="cyclic",
            num_epochs_in_cycle=10,
            early_stopping_patience=30,
            lr=3e-4,
            min_lr=1e-6,
            seed=0,
            wandb=False,
            devices=[0],
        )
    ],
    "gend-zeroshot-baseline": [
        Config(
            model_type="GenD",
            backbone=C.Backbone.DINOv2_ViT_B,
            head=C.Head.NLinear,
            freeze_feature_extractor=True,
            unfreeze_layers=["layernorm"],
            loss=C.Loss(ce_labels=1.0, uniformity=0.5, alignment_labels=0.1),
            run_dir="runs/gend_zeroshot",
            trn_files=[
                "config/datasets/TwinD/train/FFpp_DF.txt",
                "config/datasets/TwinD/train/FFpp_F2F.txt",
                "config/datasets/TwinD/train/FFpp_FS.txt",
                "config/datasets/TwinD/train/FFpp_NT.txt",
                "config/datasets/TwinD/train/FFpp_real.txt",
            ],
            val_files=[
                "config/datasets/TwinD/val/FFpp_DF.txt",
                "config/datasets/TwinD/val/FFpp_F2F.txt",
                "config/datasets/TwinD/val/FFpp_FS.txt",
                "config/datasets/TwinD/val/FFpp_NT.txt",
                "config/datasets/TwinD/val/FFpp_real.txt",
            ],
            tst_files={
                "CelebDF": ["config/datasets/ZeroShot/CelebDF.txt"],
                "DFDC": ["config/datasets/ZeroShot/DFDC.txt"],
                "WildDeepfake": ["config/datasets/ZeroShot/WildDeepfake.txt"],
            },
            batch_size=512,
            mini_batch_size=32,
            num_workers=2,
            max_epochs=30,
            lr_scheduler="cyclic",
            num_epochs_in_cycle=10,
            early_stopping_patience=30,
            lr=3e-4,
            min_lr=1e-6,
            seed=0,
            wandb=False,
            devices=[0],
        )
    ],
    "noise-kl-zeroshot-unpaired": [
        Config(
            model_type="noise_kl",
            backbone=C.Backbone.DINOv2_ViT_B,
            freeze_feature_extractor=True,
            unfreeze_layers=["layernorm"],
            load_pairs=False,
            run_dir="runs/noise_kl",
            trn_files=[
                "config/datasets/TwinD/train/FFpp_DF.txt",
                "config/datasets/TwinD/train/FFpp_F2F.txt",
                "config/datasets/TwinD/train/FFpp_FS.txt",
                "config/datasets/TwinD/train/FFpp_NT.txt",
                "config/datasets/TwinD/train/FFpp_real.txt",
            ],
            val_files=[
                "config/datasets/TwinD/val/FFpp_DF.txt",
                "config/datasets/TwinD/val/FFpp_F2F.txt",
                "config/datasets/TwinD/val/FFpp_FS.txt",
                "config/datasets/TwinD/val/FFpp_NT.txt",
                "config/datasets/TwinD/val/FFpp_real.txt",
            ],
            tst_files={
                "CelebDF": ["config/datasets/ZeroShot/CelebDF.txt"],
                "DFDC": ["config/datasets/ZeroShot/DFDC.txt"],
                "WildDeepfake": ["config/datasets/ZeroShot/WildDeepfake.txt"],
            },
            batch_size=512,
            mini_batch_size=32,
            num_workers=2,
            max_epochs=30,
            lr_scheduler="cyclic",
            num_epochs_in_cycle=10,
            early_stopping_patience=30,
            lr=3e-4,
            min_lr=1e-6,
            seed=0,
            wandb=False,
            devices=[0],
        )
    ],
}
