import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SubCenterArcFaceLoss(nn.Module):
    """
    ArcFace margin loss applied on class-level cosine similarities
    produced by SubCenterArcFaceHead.
    """

    def __init__(
        self,
        scale=30.0,
        margin=0.25,
        label_smoothing=0.0,
        easy_margin=False,
    ):
        super().__init__()

        self.scale = float(scale)
        self.margin = float(margin)
        self.label_smoothing = float(label_smoothing)
        self.easy_margin = bool(easy_margin)

        self.cos_m = math.cos(self.margin)
        self.sin_m = math.sin(self.margin)
        self.th = math.cos(math.pi - self.margin)
        self.mm = math.sin(math.pi - self.margin) * self.margin

    def forward(self, cosine, labels):
        """
        Args:
            cosine: [B, C]
            labels: [B]
        """

        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))

        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1), 1.0)

        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits = logits * self.scale

        if self.label_smoothing > 0:
            num_classes = logits.size(1)
            with torch.no_grad():
                smooth = self.label_smoothing
                target = torch.zeros_like(logits)
                target.fill_(smooth / (num_classes - 1))
                target.scatter_(1, labels.view(-1, 1), 1.0 - smooth)

            log_prob = F.log_softmax(logits, dim=1)
            loss = (-target * log_prob).sum(dim=1).mean()
        else:
            loss = F.cross_entropy(logits, labels)

        return loss