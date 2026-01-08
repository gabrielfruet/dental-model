from typing import Generic, Protocol

import torch
from torch import nn

from core.types.generics import InputType, OutputType


class BaseHeadModule(nn.Module, Generic[InputType, OutputType]):
    def forward(self, x: InputType) -> OutputType: ...
