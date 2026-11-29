import torch.nn as nn


class BNNeck(nn.Module):

    def __init__(self, in_features, num_classes):

        super().__init__()

        self.bn = nn.BatchNorm1d(in_features)
        self.bn.bias.requires_grad_(False)

        self.classifier = nn.Linear(in_features, num_classes, bias=False)

        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, x):

        feat = self.bn(x)

        logits = self.classifier(feat)

        return feat, logits