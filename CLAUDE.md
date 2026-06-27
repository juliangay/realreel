# Real Reel - Video Factory

## Running Services

The video-factory MCP server runs via Docker. Do NOT run `python server.py` directly.

```bash
docker build -t realreel .
docker run --env-file .env -p 8000:8000 realreel
```

See `README.md` for full setup, architecture, and usage docs.
