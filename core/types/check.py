import os

import torch.nn as nn
from beartype import BeartypeConf, BeartypeStrategy, beartype
from jaxtyping import jaxtyped

__all__ = ["typechecker", "_TypeCheckedMeta"]

DEBUG = os.getenv("DEBUG", "0") == "1"

# Define the strategy configuration once
conf = BeartypeConf(strategy=BeartypeStrategy.O1 if DEBUG else BeartypeStrategy.O0)

if DEBUG:
    print("Beartype type checking is ENABLED.")


# Define a true wrapper function instead of a partial
typechecker = beartype(conf=conf)
jaxtypedchecker = jaxtyped(typechecker=typechecker)


class _TypeCheckedMeta(type):
    """
    Metaclass that automatically applies @jaxtyped and @typechecked
    """

    checked_methods = ["forward", "_forward"]

    def __new__(cls, name, bases, dct):
        for attr_name, attr_value in dct.items():
            if callable(attr_value) and attr_name in cls.checked_methods:
                wrapped_method = jaxtypedchecker(attr_value)

                dct[attr_name] = wrapped_method

        return super().__new__(cls, name, bases, dct)
