import attrs
import numpy as np
import numpy.typing as npt


@attrs.define
class ClassifiedPolygon:
    polygon: npt.NDArray[np.float32]
    class_id: int
