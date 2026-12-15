# dragonfly Docker (process keep-alive)

Run the **dragonfly binary** in a container with `restart: unless-stopped` (inside the image, `/usr/local/bin/ast-mcp` is also symlinked to `dragonfly`).

This is **not** the Docker Model Runner (DMR) embedding backend. DMR notes live in the parent [`docker/README.md`](../README.md).

## Why prebuilt binary?

`dragonfly` is CGO-linked (tokenizers + optional ONNX Runtime). A reliable multi-stage in-container Go build needs matching ORT headers/libs per arch. This image **COPYs a Linux `dragonfly`** you built on the host or in CI.

## Quick start

1. Produce a **Linux** binary and place it next to the Dockerfile:

   ```bash
   # On Linux (or a Linux CI builder):
   make build
   cp dragonfly docker/dragonfly/dragonfly
   ```

2. Optional ONNX: place `libonnxruntime.so*` under `docker/dragonfly/lib/`, **or** skip ONNX and set `EMBED_BACKEND` to `ollama` / `http` / `openai` / `docker` in `compose.yml`.

3. Start:

   ```bash
   docker compose -f docker/dragonfly/compose.yml up -d --build
   ```

4. Check: MCP `http://localhost:7821/health`, dashboard `http://localhost:7830`.

Data persists in the `astcache` volume (`HOME=/data` → `/data/.astcache`).

## Mount-only alternative

If you already have a Linux binary and ORT on the host:

```yaml
# example override — mount instead of COPY
volumes:
  - /path/to/linux/dragonfly:/usr/local/bin/dragonfly:ro
  - /path/to/libonnxruntime.so:/usr/local/lib/libonnxruntime.so:ro
  - astcache:/data/.astcache
```

## Shell keep-alive (no Docker)

On the host: `dragonfly supervise` (after `make install`; the legacy `ast-mcp` alias also works). See [skills/operator/SKILL.md](../../skills/operator/SKILL.md).
