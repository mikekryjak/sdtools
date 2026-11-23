"""Select case folders by wildcard patterns, and name figures after them.

Post-processing scripts take case folders as command-line patterns. Each
pattern is a shell-style wildcard (*, ?, [ab]) for folder names; one with no
wildcard is a prefix, so "run3" means "run3*". A pattern may hold a directory
part ("cases/run3"), read relative to root.

Quote patterns with wildcards on the command line, or the shell expands them
into folder names first: the selection is still right, but the figure name
then holds those names instead of the pattern.
"""

import glob
from pathlib import Path

WILDCARDS = "*?["


def expand_patterns(patterns):
    """Return the patterns, with "*" added to each that has no wildcard."""
    return [p if any(c in p for c in WILDCARDS) else p + "*" for p in patterns]


def find_cases(patterns, root=".", require=None):
    """Return the sorted, unique case folders that match any pattern.

    root: directory the patterns are relative to; an absolute pattern ignores it.
    require: a file every case must hold, e.g. "BOUT.dmp.0.nc"; None keeps all.
    Exits with a message naming the patterns when no folder matches.
    """
    cases = set()
    for pattern in expand_patterns(patterns):
        for c in map(Path, glob.glob(str(Path(root) / pattern))):
            if c.is_dir() and (require is None or (c / require).exists()):
                cases.add(c)
    if not cases:
        raise SystemExit(f"No case folders match {' '.join(expand_patterns(patterns))}")
    return sorted(cases)


def case_tag(case):
    """Return a case's short name: its folder name before the first "-"."""
    return Path(case).resolve().name.split("-")[0]


def patterns_label(patterns):
    """Return the patterns' folder parts joined by "_", for a file name."""
    return "_".join(Path(p).name for p in expand_patterns(patterns))
