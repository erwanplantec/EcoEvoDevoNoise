"""kheperax 0.2.0 uses jax.tree_map / jax.tree_leaves, which recent jax versions removed (the Metal
backend needs jax >= 0.10). Put them back where they are missing."""
import jax

for _name in ("tree_map", "tree_leaves"):
    if not hasattr(jax, _name):
        setattr(jax, _name, getattr(jax.tree_util, _name))
