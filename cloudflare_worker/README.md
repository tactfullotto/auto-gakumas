# AutoGakumas Hot-Update Cloudflare Worker

Deployed Worker service: **`autogakumas-update`**
- Custom Domain (Default client mirror): `https://gakumas-update.wanggeji.xyz`
- Backup Workers.dev URL: `https://autogakumas-update.zophit.workers.dev`

## Endpoints (Strictly Scoped to `tactfullotto/auto-gakumas`)

| Endpoint | Purpose | Edge Cache |
|---|---|---|
| `GET /v1/health` | Health check & endpoint metadata | `no-store` |
| `GET /v1/manifest.json[?tag=data-latest&refresh=1]` | Proxies `update_manifest.json` from GitHub Release | `max-age=60, s-maxage=120` |
| `GET /v1/pack/<filename>[?tag=data-latest]` | Streams allowlisted packs (`gakumas_library.db.gz`, `assets_index.json.gz`, `demo_bundle.zip`, `gakumas_sim_rs-*.whl`) | `300s` (rolling) / `86400s immutable` (versioned) |
| `GET /v1/asset/<ref>/<relative_path>` | Streams allowlisted incremental assets (`manifest.json`, `reference/*.json`, `cards/**`, `p_items/**`, `drinks/**`) | `30d immutable` (commit SHA) / `300s` (branch) |
| `GET /v1/release/<tag>/<filename>` | Streams full Windows installer (`AutoGakumas-Setup-*-x64.exe[.sha256]`) | Pass-through stream (no isolate buffering) |

All path traversal segments (`..`, `%2f`, backslashes) and non-allowlisted filenames/extensions return HTTP `403`.

## Local Development / Manual Redeploy

```bash
cd cloudflare_worker
npx wrangler dev
npx wrangler deploy
```
