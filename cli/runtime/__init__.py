"""Run-time helpers that the generator embeds verbatim into job scripts.

The modules in this package use only the standard library, numpy and ASE, so a
generated script that carries a copy of them stays self-contained: it never
imports ase-cli-tools at run time. The generator and the tests import them as
ordinary modules, so the code that runs in a job is the code that is tested.
"""
