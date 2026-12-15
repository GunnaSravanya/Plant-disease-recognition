import torch.nn as nn
from torchvision import models as tvm

from common import cli_main


def build(n_classes):
    m = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.IMAGENET1K_V2)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, n_classes)
    return m, m.classifier


if __name__ == "__main__":
    cli_main("mobilenet_v3_large", build)