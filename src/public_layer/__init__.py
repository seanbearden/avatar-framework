"""The public layer: a generic copy of the avatar's framework that it can publish itself.

The repository stays private (brainstorm entry 7, 2026-12-16: "private it is, and we can make a
public layer or something later"). This package builds a separate, public tree from it:

    select (config/public_layer.yaml allowlist, minus the private lanes)
      -> rewrite (identity -> neutral words)
      -> scan each file; a file with any private match is left out
      -> leave out code that imports a file that was left out
      -> scan the whole tree again; ANY match blocks the publish
      -> publish one plain commit to the public repository (only when `publish: true`)

Nothing is ever rewritten to hide a private fact: a file that holds one stays out. The only
rewrites are the owner's names and handles, which make the framework generic. The report says
which rule matched where (file and line), never the matched text, so a CI log cannot leak it.
"""
