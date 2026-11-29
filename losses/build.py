from losses.combined_loss import CombinedLoss


def build_loss(cfg):

    loss = CombinedLoss(cfg)

    return loss