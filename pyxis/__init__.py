"""Public Pyxis API. Heavy scientific dependencies are loaded on demand."""

from importlib import import_module

__version__ = "1.0.0"

_EXPORTS = {
    "Part1Config": "config",
    "PyxisLeafGatePlugin": "plugin.leaf_gate_plugin",
    "PluginConfig": "plugin.leaf_gate_plugin",
    "DelayedUtilityEvaluator": "search.delayed_utility",
    "delayed_mcts_utility": "search.delayed_utility",
    "HybridDockingSurrogate": "search.surrogate",
    "RolloutSelector": "search.mcts",
    "NativeConfig": "model.stereolinkgpt",
    "NativePolicy": "model.native_policy",
}

__all__ = ["__version__", *_EXPORTS]


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
