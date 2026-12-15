import torch.nn as nn
from torchvision import models as tvm

from common import cli_main


def build(n_classes):
    m = tvm.efficientnet_b0(weights=tvm.EfficientNet_B0_Weights.IMAGENET1K_V1)
    m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, n_classes))
    return m, m.classifier


if __name__ == "__main__":
    cli_main("efficientnet_b0", build)