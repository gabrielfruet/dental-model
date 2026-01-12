from torch import nn

from core.types.check import _TypeCheckedMeta


class TypedModule(nn.Module, metaclass=_TypeCheckedMeta):
    """
    Inherit from this class instead of nn.Module to enable
    automatic runtime shape checking.
    """
