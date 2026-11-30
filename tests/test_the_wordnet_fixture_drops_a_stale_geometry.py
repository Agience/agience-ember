"""The offline WordNet fixture measures geometry from the index it installs (B-1081).

A test that read the corpus geometry before any index existed leaves `None` cached in
`ember.ontology.match`, and installing an index moves neither the generation that cache is keyed
on nor the transducer stamp it re-verifies against. Whichever test ran first then decided whether a
later one saw a measured propagation. The fixture establishes its own state, so after it runs the
propagator has its measured scale and dog is nearer dog than tree.
"""
from __future__ import annotations

import pytest

from _fakes import _install_offline_wordnet


def test_a_geometry_cached_before_the_index_is_not_served_after_it():
    from crystal.ontology import driver as wn
    from ember.ontology import match

    match._GEOM_CACHE[:] = [(wn.generation(), None, None)]   # a stale "no geometry" read
    if not _install_offline_wordnet():
        pytest.skip("WordNet not available in this environment")
    assert match.xi() is not None and match.propagation_floor() is not None
    _, near = match.propagate({"dog.n.01": 1.0}, ["dog.n.01"])
    _, far = match.propagate({"dog.n.01": 1.0}, ["tree.n.01"])
    assert near < far
