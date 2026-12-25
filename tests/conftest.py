"""Tests run with x64 enabled, so that both precisions can be checked in one process. The package itself never enables it."""
import jax

jax.config.update("jax_enable_x64", True)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long simulations. Deselect with -m 'not slow'.")
