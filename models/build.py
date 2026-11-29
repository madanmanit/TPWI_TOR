from models.tor_reid import TORReID


def build_model(cfg, num_classes):

    name = cfg.model.name.lower()

    if name == "tor_reid":
        model = TORReID(cfg, num_classes)
    else:
        raise ValueError(f"Unknown model: {name}")

    return model