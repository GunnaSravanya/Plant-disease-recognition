import torch.nn as nn
from torchvision import models as tvm

from common import cli_main


def build(n_classes):
    m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_classes))
    return m, m.fc


if __name__ == "__main__":
    cli_main("resnet50", build)