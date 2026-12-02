import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import Config
from src.heads.head import HeadOutput
from src.model.base import BaseDeepakeDetectionModel


def kl_diag_gaussian(mu_q: torch.Tensor, logvar_q: torch.Tensor, mu_p: torch.Tensor, logvar_p: torch.Tensor) -> torch.Tensor:
    var_q = logvar_q.exp()
    var_p = logvar_p.exp()
    kl = 0.5 * (var_q / var_p + (mu_q - mu_p).pow(2) / var_p - 1.0 + (logvar_p - logvar_q))
    return kl.sum(dim=-1)


class NoiseKL(BaseDeepakeDetectionModel):
    def __init__(self, config: Config):
        super().__init__(config, verbose=True)

        bb_lower = config.backbone.lower()
        if "clip" in bb_lower:
            from src.encoders.clip_encoder import CLIPEncoder

            self.feature_extractor = CLIPEncoder(config.backbone)
        elif "vit_pe" in bb_lower:
            from src.encoders.perception_encoder import PerceptionEncoder

            img_size = config.backbone_args.img_size if config.backbone_args is not None else 224
            self.feature_extractor = PerceptionEncoder(config.backbone, img_size)
        elif "dino" in bb_lower:
            from src.encoders.dino_encoder import DINOEncoder

            merge = config.backbone_args.merge_cls_token_with_patches if config.backbone_args is not None else None
            self.feature_extractor = DINOEncoder(config.backbone, merge)
        else:
            raise ValueError(f"Unknown backbone: {config.backbone}")

        self.feature_extractor.requires_grad_(not config.freeze_feature_extractor)
        if config.unfreeze_layers:
            for name, param in self.feature_extractor.named_parameters():
                if any(layer in name for layer in config.unfreeze_layers):
                    param.requires_grad = True

        self.noise_net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        branch = config.noise_kl_branch
        backbone_dim = self.feature_extractor.get_features_dim()
        if branch == "both":
            feat_dim = backbone_dim + 128
        elif branch == "dino_only":
            feat_dim = backbone_dim
        else:
            feat_dim = 128
        z_dim = 64
        if config.noise_kl_head == "linear":
            self.linear_head = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.GELU(),
                nn.Linear(256, 2),
            )
        else:
            self.dist_head = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.GELU(),
                nn.Linear(256, z_dim * 2),
            )
            # Two learnable source noise distributions: 0 = organic, 1 = AI
            self.src_mu = nn.Parameter(torch.randn(2, z_dim) * 0.1)
            self.src_logvar = nn.Parameter(torch.zeros(2, z_dim))

    def get_preprocessing(self):
        return self.feature_extractor.preprocess

    def encode_features(self, images: torch.Tensor) -> torch.Tensor:
        branch = self.config.noise_kl_branch
        feats = []
        if branch in ("both", "dino_only"):
            feats.append(self.feature_extractor(images))
        if branch in ("both", "noise_only"):
            noise_res = images - F.avg_pool2d(images, kernel_size=5, stride=1, padding=2)
            feats.append(self.noise_net(noise_res))
        return torch.cat(feats, dim=-1)

    def encode_dist(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.dist_head(self.encode_features(images)).chunk(2, dim=-1)
        logvar = logvar.clamp(-6.0, 4.0)
        return mu, logvar

    def kl_logits(self, mu: torch.Tensor, logvar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src_logvar = self.src_logvar.clamp(-6.0, 4.0)
        d0 = kl_diag_gaussian(mu, logvar, self.src_mu[0:1], src_logvar[0:1])
        d1 = kl_diag_gaussian(mu, logvar, self.src_mu[1:2], src_logvar[1:2])
        # Inverse KL: smaller KL divergence -> higher logit
        logits = -torch.stack([d0, d1], dim=-1)
        return logits, d0, d1

    def forward(self, images: torch.Tensor) -> HeadOutput:
        if self.config.noise_kl_head == "linear":
            feat = self.encode_features(images)
            logits = self.linear_head(feat)
            return HeadOutput(logits_labels=logits, l2_embeddings=F.normalize(feat, p=2, dim=-1))
        mu, logvar = self.encode_dist(images)
        logits, _, _ = self.kl_logits(mu, logvar)
        return HeadOutput(logits_labels=logits, l2_embeddings=F.normalize(mu, p=2, dim=-1))

    def make_pseudo_fake(self, real_img: torch.Tensor) -> torch.Tensor:
        b, _, h, w = real_img.shape
        device, dtype = real_img.device, real_img.dtype

        # Noise + frequency + color perturbation
        sigma = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(0.02, 0.15)
        pert = real_img + torch.randn_like(real_img) * sigma
        blurred = F.avg_pool2d(pert, kernel_size=3, stride=1, padding=1)
        sharpened = pert + 0.5 * (pert - blurred)
        use_blur = torch.rand((b, 1, 1, 1), device=device) < 0.5
        pert = torch.where(use_blur, blurred, sharpened)

        scale = torch.empty((b, 3, 1, 1), device=device, dtype=dtype).uniform_(0.9, 1.1)
        shift = torch.empty((b, 3, 1, 1), device=device, dtype=dtype).uniform_(-0.08, 0.08)
        pert = pert * scale + shift

        # Soft random elliptical face-blend mask
        ys = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
        xs = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype).view(1, 1, 1, w)
        cx = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(-0.2, 0.2)
        cy = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(-0.2, 0.2)
        rx = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(0.25, 0.55)
        ry = torch.empty((b, 1, 1, 1), device=device, dtype=dtype).uniform_(0.25, 0.55)
        dist = ((xs - cx) / rx).pow(2) + ((ys - cy) / ry).pow(2)
        mask = torch.sigmoid(8.0 * (1.0 - dist))
        return mask * pert + (1.0 - mask) * real_img

    def training_step(self, batch, batch_idx):
        is_paired = "real_image" in batch
        if is_paired:
            real_img = batch["real_image"]
            fake_img = batch["fake_image"]
            images = torch.cat([real_img, fake_img], dim=0)
            labels = torch.cat(
                [
                    torch.zeros(real_img.size(0), dtype=torch.long, device=real_img.device),
                    torch.ones(fake_img.size(0), dtype=torch.long, device=fake_img.device),
                ]
            )
        elif self.config.self_supervised:
            b = self.get_batch(batch)
            real_img = b.images[b.labels == 0]
            if real_img.numel() == 0:
                real_img = b.images
            fake_img = self.make_pseudo_fake(real_img)
            images = torch.cat([real_img, fake_img], dim=0)
            labels = torch.cat(
                [
                    torch.zeros(real_img.size(0), dtype=torch.long, device=real_img.device),
                    torch.ones(fake_img.size(0), dtype=torch.long, device=fake_img.device),
                ]
            )
            is_paired = True
        else:
            b = self.get_batch(batch)
            images = b.images
            labels = b.labels

        if self.config.noise_kl_head == "linear":
            logits = self.linear_head(self.encode_features(images))
            kl_true = logits.new_zeros(())
            scores = logits[:, 1] - logits[:, 0]
        else:
            mu, logvar = self.encode_dist(images)
            logits, d0, d1 = self.kl_logits(mu, logvar)
            kl_true = torch.where(labels == 0, d0, d1).mean()
            scores = d0 - d1  # higher = more likely fake

        loss_type = self.config.noise_kl_loss

        if loss_type == "ce":
            loss_main = F.cross_entropy(logits, labels)
        else:
            if is_paired:
                n = real_img.size(0)
                diff = scores[n:] - scores[:n]
            else:
                s_real = scores[labels == 0]
                s_fake = scores[labels == 1]
                if s_real.numel() == 0 or s_fake.numel() == 0:
                    diff = scores.new_zeros(1)
                else:
                    diff = s_fake[:, None] - s_real[None, :]

            if loss_type == "bpr":
                loss_main = F.softplus(-diff).mean()
            else:  # "hinge"
                loss_main = F.relu(self.config.auc_margin - diff).mean()

        loss = loss_main + self.config.kl_reg_weight * kl_true

        bs = images.size(0)
        self.log("train/loss", loss, prog_bar=True, on_epoch=True, on_step=False, batch_size=bs)
        self.log(f"train/loss_{loss_type}", loss_main, on_epoch=True, on_step=False, batch_size=bs)
        self.log("train/kl_true", kl_true, on_epoch=True, on_step=False, batch_size=bs)
        return loss

    def on_train_epoch_end(self):
        if self.config.noise_kl_head == "linear":
            return
        src_lv = self.src_logvar.clamp(-6.0, 4.0)
        sym_kl = 0.5 * (
            kl_diag_gaussian(self.src_mu[0:1], src_lv[0:1], self.src_mu[1:2], src_lv[1:2])
            + kl_diag_gaussian(self.src_mu[1:2], src_lv[1:2], self.src_mu[0:1], src_lv[0:1])
        ).item()
        self.log("model/source_sym_kl", sym_kl)

    def validation_step(self, batch, batch_idx):
        batch = self.get_batch(batch)
        outputs = self.forward(batch.images)
        probs = outputs.logits_labels.softmax(dim=1)
        self.val_step_outputs.labels.update(batch.labels)
        self.val_step_outputs.probs.update(probs.detach())
        self.val_step_outputs.idx.update(batch.idx)

    def on_validation_epoch_end(self):
        if self.logger.log_dir is None:
            return
        self.log_all_metrics(self.val_step_outputs, "val", self.trainer.datamodule.val_dataset)

    def test_step(self, batch, batch_idx):
        batch = self.get_batch(batch)
        outputs = self.forward(batch.images)
        probs = outputs.logits_labels.softmax(dim=1)
        self.test_step_outputs.labels.update(batch.labels)
        self.test_step_outputs.probs.update(probs.detach())
        self.test_step_outputs.idx.update(batch.idx)

    def configure_optimizers(self):
        self.trainer.fit_loop.setup_data()
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
            betas=self.config.betas,
        )
        optimizers = {"optimizer": optimizer}
        scheduler = None
        if self.config.lr_scheduler == "cosine":
            t_max = self.config.max_epochs * len(self.trainer.train_dataloader)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=t_max, eta_min=self.config.min_lr
            )
        elif self.config.lr_scheduler == "cyclic":
            cycle_steps = int(self.config.num_epochs_in_cycle * len(self.trainer.train_dataloader))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=cycle_steps, T_mult=1, eta_min=self.config.min_lr
            )
        if scheduler is not None:
            optimizers["lr_scheduler"] = {"scheduler": scheduler, "interval": "step", "frequency": 1}
        return optimizers
