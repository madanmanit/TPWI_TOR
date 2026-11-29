"""TOR-ReID models."""

def build_model(cfg, num_classes):
    from .build import build_model as _build_model
    return _build_model(cfg, num_classes)
