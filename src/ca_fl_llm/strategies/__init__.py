from .fedavg import FedAvgStrategy  # noqa: F401
from .fedprox import FedProxStrategy  # noqa: F401
from .ca_fedavg import CAFedAvgStrategy  # noqa: F401


def build_strategy(name: str, **kwargs):
    name = name.lower()
    if name == "fedavg":
        return FedAvgStrategy(**kwargs)
    if name == "fedprox":
        return FedProxStrategy(**kwargs)
    if name in ("ca_fedavg", "ca-fedavg"):
        return CAFedAvgStrategy(**kwargs)
    raise ValueError(f"Unknown strategy: {name}")
