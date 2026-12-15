# An idle or missing project loses its index, never its notes or memory

The deleted-project sweep and the dashboard delete used to remove a project's notes, memories and handoffs along with its index. Agents' spaces are created and retired constantly, so their saved context was being lost with them, while idle indexes cost CPU and disk (213 agent spaces re-indexed after every boot on one host). We decided that index data is disposable and rebuilt on demand, while notes, memories and handoffs are durable and expire only by their own rules. Going dormant and the missing-folder sweep both use an index-only removal. A full delete remains, as an explicit, human-triggered action in the dashboard.

## Consequences

- Notes, memories and handoffs recorded for folders that never return accumulate until their own expiry removes them.
- A project that wakes is slow on first use unless a sibling checkout of the same repository is indexed, because only then can its symbols and embeddings be copied instead of rebuilt.
- Base clones stay indexed permanently by default, so that waking checkouts have a copy source.
