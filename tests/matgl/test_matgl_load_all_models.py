"""
Test that every pretrained model matgl lists loads, the way the matgl MCP
server loads it (MatGLWrapper, which allowlists what the checkpoints pickle).

Run in: venv/run mlip python -m pytest tests/matgl/test_matgl_load_all_models.py
"""

import pytest
from huggingface_hub import HfApi
from matgl.utils.io import HF_MATGL_ORG

from src.utils.mlips.matgl.matgl_wrapper import MatGLWrapper


def _catalogue() -> list:
    """
    Parametrize over every repository in matgl's Hugging Face org.

    ``matgl.get_available_pretrained_models`` lists every repository in the
    org, and since 2026-12 the org also hosts models in other frameworks'
    formats (MACE ``.model`` files, GRACE TensorFlow ``saved_model``
    directories) that ``matgl.load_model`` cannot read. A matgl checkpoint is a
    repository with a ``model.json``; the others are collected as skips with
    the reason, so a new upstream upload in another format does not turn the
    suite red while a matgl checkpoint that fails to load still does.

    The Hub is queried directly rather than through
    ``get_available_pretrained_models``, which returns ``[]`` on network
    errors; here an unreachable Hub fails collection instead of silently
    collecting nothing.
    """
    params = []
    for info in sorted(
        HfApi().list_models(author=HF_MATGL_ORG, full=True), key=lambda m: m.id
    ):
        name = info.id.split("/", 1)[1]
        files = {s.rfilename for s in info.siblings or []}
        if "model.json" in files:
            params.append(name)
        else:
            reason = f"{info.id} is not a matgl checkpoint (no model.json; library: {info.library_name})"
            params.append(pytest.param(name, marks=pytest.mark.skip(reason=reason)))
    return params


@pytest.mark.parametrize("model_name", _catalogue())
def test_load_pretrained_model(model_name):
    """Verify every pretrained model can be loaded without error."""
    wrapper = MatGLWrapper(model_name=model_name, device="cpu")
    wrapper.load()
    model = wrapper.model
    assert model is not None, f"load_model('{model_name}') returned None"
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params > 0, f"Model '{model_name}' has no parameters"
