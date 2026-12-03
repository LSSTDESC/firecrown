"""Test the legacy module-level likelihood object, rather than a factory."""

from . import lkmodule

# Defines a module variable "likelihood"
likelihood = lkmodule.empty_likelihood()
