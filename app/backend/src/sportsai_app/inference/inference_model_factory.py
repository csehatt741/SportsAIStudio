from pathlib import Path

from sportsai_app.inference.onnx_inference_model import ONNXInferenceModel

def create_inference_model(model_or_weights_path: Path):
  if model_or_weights_path.suffix == ".onnx":
    return ONNXInferenceModel(model_or_weights_path)
  elif model_or_weights_path.suffix == ".engine":
    from sportsai_app.inference.tensorrt_inference_model import TensorRTInferenceModel

    return TensorRTInferenceModel(model_or_weights_path)
  else:
    raise Exception(f"Unsupported model type: {model_or_weights_path.suffix}")