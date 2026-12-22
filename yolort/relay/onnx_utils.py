import logging

from yolort.utils import requires_module


@requires_module("onnxsim")
def simplify_onnx(model):
    """Keep the original graph if the simplifier fails validation."""
    import onnxsim

    try:
        simplified, valid = onnxsim.simplify(model)
        if valid:
            return simplified
        logging.getLogger(__name__).warning("ONNX simplification failed validation, keeping original graph")
    except Exception as exc:
        logging.getLogger(__name__).warning("ONNX simplification failed, keeping original graph: %s", exc)
    return model
