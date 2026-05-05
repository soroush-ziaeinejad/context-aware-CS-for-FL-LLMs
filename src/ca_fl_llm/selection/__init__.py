from .random_selector import RandomSelector  # noqa: F401
from .power_of_choice import PowerOfChoiceSelector  # noqa: F401
from .j_score_selector import JScoreSelector  # noqa: F401


def build_selector(name: str, **kwargs):
    name = name.lower()
    if name == "random":
        return RandomSelector(**kwargs)
    if name == "power_of_choice":
        return PowerOfChoiceSelector(**kwargs)
    if name in ("j_score", "ca_poc"):
        return JScoreSelector(**kwargs)
    raise ValueError(f"Unknown selector: {name}")
