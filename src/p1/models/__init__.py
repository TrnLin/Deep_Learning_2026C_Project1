"""Model registry, for two kinds of model.

kind="keras" (the default; every candidate for submission). The builder returns a Keras model that obeys
one contract:
* input  (N, 32, 32) float32 in [0, 1], the raw images exactly as predict_fn receives them;
* output (N, 9) class probabilities (softmax) in CLASSES order;
* any input adaptation (channel axis, resizing, scaling) happens inside the model, with built-in Keras
  layers only, so the saved .keras file loads in Cell 2 without extra definitions.

kind="sklearn" (reference baselines only, never submitted). The builder returns an unfitted scikit-learn
estimator that takes flattened images (N, 1024) and integer labels.

Register a builder with @register("name") or @register("name", kind="sklearn"); build it with
build_model("name", **kwargs).
"""

_REGISTRY = {}
_KINDS = {}
KINDS = ("keras", "sklearn")


def register(name, kind="keras"):
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")

    def decorator(builder):
        if name in _REGISTRY:
            raise ValueError(f"model {name!r} is already registered")
        _REGISTRY[name] = builder
        _KINDS[name] = kind
        return builder

    return decorator


def available_models():
    return sorted(_REGISTRY)


def model_kind(name):
    if name not in _REGISTRY:
        raise KeyError(f"unknown model {name!r}; available: {available_models()}")
    return _KINDS[name]


def check_contract(model):
    if tuple(model.input_shape) != (None, 32, 32):
        raise ValueError(f"model input must be (None, 32, 32), got {model.input_shape}")
    if tuple(model.output_shape) != (None, 9):
        raise ValueError(f"model output must be (None, 9), got {model.output_shape}")


def build_model(name, **kwargs):
    kind = model_kind(name)
    model = _REGISTRY[name](**kwargs)
    if kind == "keras":
        check_contract(model)
    return model


from . import classical, cnn, cnn_acb, cnn_compact, mlp, pretrained, resnet, textbook, xception  # noqa: E402,F401  (registers builders)
