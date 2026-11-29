from .convNn import convNn


MODEL_REGISTRY = {
    "convNn": convNn,
}


def get_model_class(model_name):
    """
    Return the model class for a given model name.
    """
    try:
        return MODEL_REGISTRY[model_name]
    except KeyError as e:
        available = ", ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: {available}"
        ) from e


def build_model_kwargs(model_params=None, input_size=None, num_outputs=None):
    """
    Build constructor kwargs for the selected model.

    model_params is already included here so later e.g. configurabl CNN parameters without changing
    training/evaluation code again.
    """
    kwargs = dict(model_params or {})

    if input_size is not None:
        kwargs.setdefault("input_size", tuple(input_size))

    if num_outputs is not None:
        kwargs.setdefault("num_outputs", num_outputs)

    return kwargs


def get_model(model_name, model_params=None, input_size=None, num_outputs=None):
    """
    Instantiate a model from the registry.
    """
    model_class = get_model_class(model_name)
    model_kwargs = build_model_kwargs(
        model_params=model_params,
        input_size=input_size,
        num_outputs=num_outputs,
    )
    return model_class(**model_kwargs)