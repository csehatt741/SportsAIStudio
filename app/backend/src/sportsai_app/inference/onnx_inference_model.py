import numpy as np
import onnxruntime as ort

from pathlib import Path

from sportsai_app.inference.inference_model import InferenceModel

class ONNXInferenceModel(InferenceModel):
  def __init__(self, model: Path):
    self.session = ort.InferenceSession(
      model,
      providers=["CUDAExecutionProvider"],
    )

  def predict(self, features: dict[str, np.ndarray], batch_size: int, verbose: int):
    inputs = self.session.get_inputs()
    outputs = self.session.get_outputs()

    output_names = [output.name for output in outputs]

    preds: list[list[np.ndarray]] = []

    total = len(next(iter(features.values())))

    for i in range(0, total, batch_size):
      batch_actual_size = min(batch_size, total - i)
      padding = batch_size - batch_actual_size

      input_feed = {}

      for input in inputs:
        batch_features = features[input.name][i:i + batch_size]

        if padding > 0:
          batch_features = np.pad(
            batch_features,
            [(0, padding)] + [(0, 0)] * (batch_features.ndim - 1),
            mode="constant",
          )

        input_feed[input.name] = batch_features

      pred = self.session.run(
        output_names,
        input_feed,
      )

      pred = [
        output[:batch_actual_size]
        for output in pred
      ]

      preds.append(pred)

    pred = {
      output.name: np.concatenate([pred[i] for pred in preds], axis=0)
      for i, output in enumerate(outputs)
    }

    return pred

  def close(self) -> None:
    self.session = None
