from abc import ABC, abstractmethod

import numpy as np

class InferenceModel(ABC):
  @abstractmethod
  def predict(self, features: dict[str, np.ndarray], batch_size: int, verbose: int):
    pass

  @abstractmethod
  def close(self) -> None:
    pass