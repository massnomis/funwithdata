"""Code shared by the ziondata sites: place names, geometry, cache, the geo store and its client.

Nothing here imports a site. Sites import this package through a guarded import, so a
container that only has its own folder keeps working on its own files.
"""
