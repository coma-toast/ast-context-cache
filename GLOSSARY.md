# ast-context-cache

A local server that indexes code for AI coding agents and keeps what they save between sessions. This glossary fixes the words used for the things it indexes and for how long it keeps their index.

## Language

**Project**:
An indexed directory identified by its canonical absolute path. Each checkout of a repo is its own project.
_Avoid_: repo, workspace

**Space**:
A folder holding one checkout per repo for one task. A space is never indexed itself; it links its checkouts.
_Avoid_: project, container

**Base Clone**:
The main checkout of a repo, kept on its default branch and used as the copy source for new checkouts.
_Avoid_: origin, master copy

**Activity**:
A file change under a project, or a tool call that names it.
_Avoid_: usage, access

**Retention**:
How long a project may go without activity before it goes dormant: a number of days, or never.
_Avoid_: TTL, expiry, pin

**Dormant Project**:
A project whose index has been dropped after its retention elapsed, while its notes, memories and files remain. Its next activity through a tool wakes it.
_Avoid_: pruned, purged, evicted, unloaded

**Wake**:
Rebuilding a dormant project's index in the background on its next tool call.
_Avoid_: restore, reload

**Pinned Project**:
A project kept warm: its watcher does not idle out, its embedding work has priority, and its default retention is longer.
_Avoid_: pinned note (a different thing), kept project

**Pinned Note**:
The single short note per project that survives compaction and is returned at session start.
_Avoid_: pinned project
