"""EfficientNet-B0 that grades a retina image 0-4, and the referral score built from it."""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from diabetes_care.retina.data import GRADES, REFER_FROM_GRADE

NUM_GRADES = len(GRADES)


def build_model(pretrained: bool = True) -> nn.Module:
    """EfficientNet-B0 with its last layer swapped: 1000 ImageNet classes -> 5 grades.

    Pre-trained weights already recognise edges, blobs and textures, so we only
    need to teach the network what retinopathy looks like (transfer learning).
    Tests use pretrained=False to avoid downloading the weights.
    """
    model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
    in_features = model.classifier[1].in_features  # 1280
    model.classifier[1] = nn.Linear(in_features, NUM_GRADES)
    return model


def referral_probability(logits: torch.Tensor) -> torch.Tensor:
    """Chance of grade 2 or worse = P(moderate) + P(severe) + P(proliferative)."""
    return torch.softmax(logits, dim=1)[:, REFER_FROM_GRADE:].sum(dim=1)
