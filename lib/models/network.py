import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CMGF_REC(nn.Module):
    def __init__(
            self,
            visual_backbone: nn.Module,
            language_encoder: nn.Module,
            multi_scale_module: nn.Module,
            cmgf_module: nn.Module,
            attention_module: nn.Module,
            head_module: nn.Module,
    ):
        """
        The main architecture for Referring Expression Comprehension.
        Integrates Cross-Modal Gated Fusion (CMGF) and Coordinate-Aware Prediction Head.
        """
        super(CMGF_REC, self).__init__()
        self.visual_encoder = visual_backbone
        self.lang_encoder = language_encoder
        self.multi_scale_module = multi_scale_module

        # Renamed to align with the paper's terminology
        self.cmgf_layers = cmgf_module
        self.cross_attn = attention_module
        self.coord_aware_head = head_module

        # Projection layer for Contrastive Learning (CL)
        self.visual_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, 512)
        )
        self.cl_loss = nn.CrossEntropyLoss()

    def frozen(self, module):
        """
        Freezes the parameters of a specific module to prevent gradient updates.
        """
        if getattr(module, 'module', False):
            for child in module.module():
                for param in child.parameters():
                    param.requires_grad = False
        else:
            for param in module.parameters():
                param.requires_grad = False

    def forward(self, x, text, aw=None, neg=None, det_label=None, alpha=0.25, temp=0.2):
        """
        Forward pass of the network.

        Args:
            x (torch.Tensor): Input images.
            text (torch.Tensor): Input text queries (indices).
            aw (torch.Tensor, optional): Attribute-weighted text for counterfactual training.
            neg (torch.Tensor, optional): Negative text samples for contrastive learning.
            det_label (torch.Tensor, optional): Ground truth labels for detection.
            alpha (float): Interpolation factor for counterfactual features.
            temp (float): Temperature parameter for contrastive loss.
        """
        bs = text.shape[0]

        # 1. Vision and Language Encoding
        x_feats = self.visual_encoder(x)

        # Ensure input dimensions are correct (Batch, Seq)
        if text.ndim == 3:
            text = text.squeeze(1)

        # Extract linguistic features
        lang_out = self.lang_encoder(text)
        y_feat = lang_out['flat_lang_feat']

        # Handle optional inputs (Counterfactual / Negative samples)
        aw_feat = None
        if aw is not None:
            if aw.ndim == 3: aw = aw.squeeze(1)
            if aw.sum() > 0:
                aw_feat = self.lang_encoder(aw)['flat_lang_feat']

        n_y_feat = None
        if neg is not None:
            if neg.ndim == 3: neg = neg.squeeze(1)
            if neg.sum() > 0:
                n_y_feat = self.lang_encoder(neg)['flat_lang_feat']

        # 2. Cross-Modal Gated Fusion (CMGF)
        # Apply CMGF at each scale of the visual features
        fused_feats = []
        for i in range(len(self.cmgf_layers)):
            f_i = x_feats[i].clone()
            # Fusing visual feature f_i with language feature y_feat
            fused_feats.append(self.cmgf_layers[i](f_i, y_feat))

        # Multi-scale Aggregation
        aggregated_feats = self.multi_scale_module(fused_feats)

        # 3. Cross-Attention Mechanism
        # Final refinement before prediction head
        vt_feats, _, _ = self.cross_attn(y_feat, aggregated_feats[-1])

        # Counterfactual Feature Interpolation (if applicable)
        if aw_feat is not None:
            va_feats, _, _ = self.cross_attn(aw_feat, aggregated_feats[-1])
            cf_feats = alpha * vt_feats + (1 - alpha) * va_feats
        else:
            cf_feats = vt_feats

        # 4. Prediction and Loss Calculation
        if self.training:
            # Hyperparameters based on the proposed method settings
            gamma_det = 1.0
            gamma_cls = 2.0
            gamma_cl = 2.0

            # Detection and Classification Losses from Coordinate-Aware Head
            loss_det, loss_cls = self.coord_aware_head(vt_feats, cf_feats, labels=det_label)

            # Contrastive Learning (CL) Loss
            if n_y_feat is not None:
                ks = math.floor(vt_feats.shape[2] / 2.0)
                pooled = F.avg_pool2d(vt_feats, ks, ks)
                f_v = self.visual_proj(pooled).view(bs, 1, -1)

                f_t = torch.hstack((y_feat.view(bs, 1, -1), n_y_feat.view(bs, 1, -1)))
                f_t = f_t.transpose(1, 2).contiguous()

                # Compute logits for contrastive loss
                logits = torch.bmm(f_v, f_t).view(bs, -1)
                cl_label = det_label[:, :, 4].view(-1).to(torch.int64)
                loss_cl = self.cl_loss(logits / temp, cl_label)
            else:
                loss_cl = torch.tensor(0.0, device=x.device)

            # Total Loss
            total_loss = (gamma_det * loss_det + gamma_cls * loss_cls + gamma_cl * loss_cl).mean()

            return total_loss, loss_det.mean(), loss_cls.mean(), loss_cl.mean()

        else:
            # Inference Mode
            box, cf_preds = self.coord_aware_head(vt_feats, cf_feats)
            return box, cf_preds