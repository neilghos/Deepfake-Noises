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
    "noise-kl-bpr": [
        Config(
            model_type="noise_kl",
            noise_kl_loss="bpr",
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
    "noise-kl-hinge": [
        Config(
            model_type="noise_kl",
            noise_kl_loss="hinge",
            auc_margin=1.0,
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
            max_epochs=15,
            lr_scheduler="cyclic",
            num_epochs_in_cycle=10,
            early_stopping_patience=15,
            lr=3e-4,
            min_lr=1e-6,
            seed=0,
            wandb=False,
            devices=[0],
        )
    ],
    "noise-kl-bpr-unpaired": [
        Config(
            model_type="noise_kl",
            noise_kl_loss="bpr",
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
            max_epochs=15,
            lr_scheduler="cyclic",
            num_epochs_in_cycle=10,
            early_stopping_patience=15,
            lr=3e-4,
            min_lr=1e-6,
            seed=0,
            wandb=False,
            devices=[0],
        )
    ],
}


def _add_noise_kl_ablation(name: str, **overrides):
    base = dict(
        model_type="noise_kl",
        noise_kl_loss="bpr",
        backbone=C.Backbone.DINOv2_ViT_B,
        freeze_feature_extractor=True,
        unfreeze_layers=["layernorm"],
        load_pairs=True,
        run_dir="runs/noise_kl_ablation",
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
        max_epochs=15,
        lr_scheduler="cyclic",
        num_epochs_in_cycle=10,
        early_stopping_patience=15,
        lr=3e-4,
        min_lr=1e-6,
        seed=0,
        wandb=False,
        devices=[0],
    )
    base.update(overrides)
    experiments[name] = [Config(**base)]


_add_noise_kl_ablation("noise-kl-ablation-dino-only", noise_kl_branch="dino_only")
_add_noise_kl_ablation("noise-kl-ablation-noise-only", noise_kl_branch="noise_only")
_add_noise_kl_ablation("noise-kl-ablation-no-kl-reg", kl_reg_weight=0.0)
_add_noise_kl_ablation("noise-kl-ablation-linear-head", noise_kl_head="linear")


def _add_scaled(name: str, **overrides):
    base = dict(
        freeze_feature_extractor=True,
        load_pairs=False,
        run_dir="runs/scaled",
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
        mini_batch_size=16,
        num_workers=2,
        lr_scheduler="cyclic",
        num_epochs_in_cycle=10,
        early_stopping_patience=30,
        lr=3e-4,
        min_lr=1e-6,
        seed=0,
        wandb=False,
        devices=[0],
    )
    base.update(overrides)
    experiments[name] = [Config(**base)]


# DINOv2-Large (304M)
_add_scaled(
    "gend-dinov2-l-baseline",
    model_type="GenD",
    backbone=C.Backbone.DINOv2_ViT_L,
    head=C.Head.NLinear,
    unfreeze_layers=["layernorm"],
    loss=C.Loss(ce_labels=1.0, uniformity=0.5, alignment_labels=0.1),
    max_epochs=30,
)
_add_scaled(
    "noise-kl-dinov2-l",
    model_type="noise_kl",
    noise_kl_loss="bpr",
    backbone=C.Backbone.DINOv2_ViT_L,
    unfreeze_layers=["layernorm"],
    max_epochs=15,
)

# CLIP ViT-L/14 (GenD's WACV backbone)
_add_scaled(
    "gend-clip-l-baseline",
    model_type="GenD",
    backbone=C.Backbone.CLIP_L_14,
    head=C.Head.NLinear,
    unfreeze_layers=["pre_layrnorm", "layer_norm1", "layer_norm2", "post_layernorm"],
    loss=C.Loss(ce_labels=1.0, uniformity=0.5, alignment_labels=0.1),
    max_epochs=30,
)
_add_scaled(
    "noise-kl-clip-l",
    model_type="noise_kl",
    noise_kl_loss="bpr",
    backbone=C.Backbone.CLIP_L_14,
    unfreeze_layers=["pre_layrnorm", "layer_norm1", "layer_norm2", "post_layernorm"],
    max_epochs=15,
)

# Self-supervised (Real-only, zero fake images)
_add_scaled(
    "noise-kl-selfsup-dinov2-b",
    model_type="noise_kl",
    noise_kl_loss="bpr",
    self_supervised=True,
    backbone=C.Backbone.DINOv2_ViT_B,
    unfreeze_layers=["layernorm"],
    trn_files=["config/datasets/TwinD/train/FFpp_real.txt"],
    mini_batch_size=32,
    max_epochs=15,
)
_add_scaled(
    "noise-kl-selfsup-clip-l",
    model_type="noise_kl",
    noise_kl_loss="bpr",
    self_supervised=True,
    backbone=C.Backbone.CLIP_L_14,
    unfreeze_layers=["pre_layrnorm", "layer_norm1", "layer_norm2", "post_layernorm"],
    trn_files=["config/datasets/TwinD/train/FFpp_real.txt"],
    mini_batch_size=16,
    max_epochs=15,
)
