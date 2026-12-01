import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from src.config import Config
from src.heads.head import HeadOutput
from src.model.base import BaseDeepakeDetectionModel


class DINOImagePreprocess:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image: Image.Image) -> torch.Tensor:
        return self.processor(images=image, return_tensors="pt")["pixel_values"][0]


def kl_diag_gaussian(mu_q: torch.Tensor, logvar_q: torch.Tensor, mu_p: torch.Tensor, logvar_p: torch.Tensor) -> torch.Tensor:
    var_q = logvar_q.exp()
    var_p = logvar_p.exp()
    kl = 0.5 * (var_q / var_p + (mu_q - mu_p).pow(2) / var_p - 1.0 + (logvar_p - logvar_q))
    return kl.sum(dim=-1)


class NoiseKL(BaseDeepakeDetectionModel):
    def __init__(self, config: Config):
        super().__init__(config, verbose=True)

        self.processor = AutoImageProcessor.from_pretrained(config.backbone)
        self.backbone = AutoModel.from_pretrained(config.backbone)
        self.backbone.requires_grad_(not config.freeze_feature_extractor)
        if config.unfreeze_layers:
            for name, param in self.backbone.named_parameters():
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

        feat_dim = self.backbone.config.hidden_size + 128
        z_dim = 64
        self.dist_head = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Linear(256, z_dim * 2),
        )

        # Two learnable source noise distributions: 0 = organic, 1 = AI
        self.src_mu = nn.Parameter(torch.randn(2, z_dim) * 0.1)
        self.src_logvar = nn.Parameter(torch.zeros(2, z_dim))

    def get_preprocessing(self):
        return DINOImagePreprocess(self.processor)

    def encode_dist(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dino_cls = self.backbone(images).last_hidden_state[:, 0]
        noise_res = images - F.avg_pool2d(images, kernel_size=5, stride=1, padding=2)
        noise_feat = self.noise_net(noise_res)
        mu, logvar = self.dist_head(torch.cat([dino_cls, noise_feat], dim=-1)).chunk(2, dim=-1)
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
        mu, logvar = self.encode_dist(images)
        logits, _, _ = self.kl_logits(mu, logvar)
        return HeadOutput(logits_labels=logits, l2_embeddings=F.normalize(mu, p=2, dim=-1))

    def training_step(self, batch, batch_idx):
        if "real_image" in batch:
            real_img = batch["real_image"]
            fake_img = batch["fake_image"]
            images = torch.cat([real_img, fake_img], dim=0)
            labels = torch.cat(
                [
                    torch.zeros(real_img.size(0), dtype=torch.long, device=real_img.device),
                    torch.ones(fake_img.size(0), dtype=torch.long, device=fake_img.device),
                ]
            )
        else:
            b = self.get_batch(batch)
            images = b.images
            labels = b.labels

        mu, logvar = self.encode_dist(images)
        logits, d0, d1 = self.kl_logits(mu, logvar)

        loss_ce = F.cross_entropy(logits, labels)
        kl_true = torch.where(labels == 0, d0, d1).mean()
        loss = loss_ce + 0.05 * kl_true

        bs = images.size(0)
        self.log("train/loss", loss, prog_bar=True, on_epoch=True, on_step=False, batch_size=bs)
        self.log("train/loss_ce", loss_ce, on_epoch=True, on_step=False, batch_size=bs)
        self.log("train/kl_true", kl_true, on_epoch=True, on_step=False, batch_size=bs)
        return loss

    def on_train_epoch_end(self):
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
