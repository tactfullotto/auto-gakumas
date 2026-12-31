/**
 * AutoGakumas Layered Hot-Update Cloudflare Worker
 *
 * Strictly scoped to `tactfullotto/auto-gakumas` (NO open proxy):
 *   GET /v1/health                         -> Service status & endpoint metadata
 *   GET /v1/manifest.json[?tag=...]        -> Proxies & edge-caches `update_manifest.json`
 *   GET /v1/pack/<filename>[?tag=...]      -> Proxies & edge-caches layered update packs
 *   GET /v1/asset/<ref>/<relative_path>    -> Proxies & edge-caches incremental PNG/JSON assets
 *   GET /v1/release/<tag>/<filename>       -> Streams full Windows installer (.exe / .sha256)
 *
 * All binary payloads are streamed directly (zero full-body buffering) to stay safely
 * within Workers memory limits while following GitHub release redirects at the edge.
 */

const DEFAULT_OWNER = "tactfullotto";
const DEFAULT_REPO = "auto-gakumas";
const DEFAULT_DATA_TAG = "data-latest";
const DEFAULT_VERSION = "1.0.0";

const MAX_EDGE_CACHE_BYTES = 25 * 1024 * 1024; // 25 MiB cap for caches.default teeing
const RE_SAFE_REF = /^[A-Za-z0-9._-]{1,64}$/;
const RE_COMMIT_SHA = /^[0-9a-f]{40}$/i;
const RE_SAFE_PACK_FILE =
  /^(update_manifest\.json|gakumas_library(?:-[A-Za-z0-9._-]+)?\.db\.gz|assets_index(?:-[A-Za-z0-9._-]+)?\.json(?:\.gz)?|demo_bundle(?:-[A-Za-z0-9._-]+)?\.zip|gakumas_sim_rs-[A-Za-z0-9._-]+\.whl)$/;
const RE_SAFE_INSTALLER_FILE =
  /^AutoGakumas-Setup-[A-Za-z0-9._-]+-x64\.exe(?:\.sha256)?$/;
const RE_SAFE_ASSET_PATH =
  /^(manifest\.json|reference\/[A-Za-z0-9_./-]+\.json|(?:cards|p_items|drinks)\/[A-Za-z0-9_./-]+\.(?:png|webp|jpg|jpeg|json))$/;

const MIME_BY_EXT = {
  ".json": "application/json; charset=utf-8",
  ".gz": "application/gzip",
  ".zip": "application/zip",
  ".whl": "application/octet-stream",
  ".exe": "application/vnd.microsoft.portable-executable",
  ".sha256": "text/plain; charset=utf-8",
  ".png": "image/png",
  ".webp": "image/webp",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
};

function guessContentType(pathname, fallback) {
  const lower = String(pathname || "").toLowerCase();
  if (lower.endsWith(".json.gz")) return "application/gzip";
  if (lower.endsWith(".db.gz")) return "application/gzip";
  const dot = lower.lastIndexOf(".");
  if (dot >= 0) {
    const ext = lower.slice(dot);
    if (MIME_BY_EXT[ext]) return MIME_BY_EXT[ext];
  }
  return fallback || "application/octet-stream";
}

function hasPathTraversal(raw) {
  if (!raw || raw.includes("\0") || raw.includes("\\")) return true;
  if (raw.startsWith("/") || raw.includes("//")) return true;
  const parts = raw.split("/");
  return parts.some((seg) => !seg || seg === "." || seg === "..");
}

function corsHeaders(extra = {}) {
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, HEAD, OPTIONS",
    "Access-Control-Allow-Headers": "Range, If-None-Match, If-Modified-Since, Cache-Control",
    "Access-Control-Expose-Headers": "Content-Length, Content-Range, ETag, X-Cache, X-Upstream-Status, X-Worker-Service",
    "X-Content-Type-Options": "nosniff",
    "X-Worker-Service": "autogakumas-update",
    ...extra,
  };
}

function jsonResponse(data, status = 200, extraHeaders = {}) {
  return new Response(JSON.stringify(data, null, 2), {
    status,
    headers: corsHeaders({
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
      ...extraHeaders,
    }),
  });
}

function getRepoConfig(env) {
  return {
    owner: (env && env.GITHUB_OWNER) || DEFAULT_OWNER,
    repo: (env && env.GITHUB_REPO) || DEFAULT_REPO,
    defaultTag: (env && env.DEFAULT_DATA_TAG) || DEFAULT_DATA_TAG,
    version: (env && env.WORKER_VERSION) || DEFAULT_VERSION,
  };
}

async function proxyGitHubStream({
  request,
  ctx,
  upstreamUrl,
  cacheControl,
  contentTypeHint,
  allowEdgeCache,
  forceRefresh,
}) {
  const isHead = request.method === "HEAD";
  const hasRange = request.headers.has("Range");
  const cache = typeof caches !== "undefined" ? caches.default : null;

  // Normalize cache key to canonical GET URL without cache-busting query params
  let cacheKey = null;
  if (cache && allowEdgeCache && !hasRange) {
    const cleanUrl = new URL(request.url);
    cleanUrl.searchParams.delete("refresh");
    cleanUrl.searchParams.delete("_");
    cacheKey = new Request(cleanUrl.toString(), { method: "GET" });
  }

  if (cacheKey && !forceRefresh) {
    const cached = await cache.match(cacheKey);
    if (cached) {
      const hitHeaders = new Headers(cached.headers);
      hitHeaders.set("X-Cache", "HIT");
      hitHeaders.set("X-Worker-Service", "autogakumas-update");
      return new Response(isHead ? null : cached.body, {
        status: cached.status,
        headers: hitHeaders,
      });
    }
  }

  const upstreamHeaders = new Headers({
    "User-Agent": "AutoGakumas-Update-Worker/1.0 (+https://github.com/tactfullotto/auto-gakumas)",
    Accept: "*/*",
  });
  for (const h of ["Range", "If-None-Match", "If-Modified-Since"]) {
    const v = request.headers.get(h);
    if (v) upstreamHeaders.set(h, v);
  }

  const upstreamRes = await fetch(upstreamUrl, {
    method: isHead ? "HEAD" : "GET",
    headers: upstreamHeaders,
    redirect: "follow",
  });

  if (upstreamRes.status === 304) {
    return new Response(null, {
      status: 304,
      headers: corsHeaders({
        "Cache-Control": cacheControl,
        ...(upstreamRes.headers.get("ETag") ? { ETag: upstreamRes.headers.get("ETag") } : {}),
        "X-Cache": "REVALIDATED",
      }),
    });
  }

  if (!upstreamRes.ok && upstreamRes.status !== 206) {
    console.error(
      JSON.stringify({
        message: "upstream_fetch_failed",
        status: upstreamRes.status,
        upstreamUrl,
        path: new URL(request.url).pathname,
      }),
    );
    return jsonResponse(
      {
        ok: false,
        error: `Upstream returned HTTP ${upstreamRes.status}`,
        upstream_status: upstreamRes.status,
      },
      upstreamRes.status === 404 ? 404 : 502,
      { "X-Upstream-Status": String(upstreamRes.status) },
    );
  }

  const outHeaders = new Headers(
    corsHeaders({
      "Content-Type": guessContentType(contentTypeHint, upstreamRes.headers.get("Content-Type")),
      "Cache-Control": cacheControl,
      "X-Cache": forceRefresh ? "BYPASS" : "MISS",
      "X-Upstream-Status": String(upstreamRes.status),
    }),
  );

  for (const h of ["Content-Length", "Content-Range", "Accept-Ranges", "ETag", "Last-Modified"]) {
    const v = upstreamRes.headers.get(h);
    if (v) outHeaders.set(h, v);
  }

  const response = new Response(isHead ? null : upstreamRes.body, {
    status: upstreamRes.status,
    headers: outHeaders,
  });

  const contentLen = Number(upstreamRes.headers.get("Content-Length") || "0");
  const withinCacheCap = !Number.isFinite(contentLen) || contentLen <= MAX_EDGE_CACHE_BYTES;

  if (cacheKey && !isHead && upstreamRes.status === 200 && withinCacheCap) {
    const cacheable = response.clone();
    ctx.waitUntil(
      cache.put(cacheKey, cacheable).catch((err) => {
        console.error(
          JSON.stringify({
            message: "cache_put_failed",
            error: err instanceof Error ? err.message : String(err),
            path: new URL(request.url).pathname,
          }),
        );
      }),
    );
  }

  return response;
}

export default {
  async fetch(request, env, ctx) {
    try {
      const url = new URL(request.url);
      const pathname = url.pathname;
      const cfg = getRepoConfig(env);

      if (request.method === "OPTIONS") {
        return new Response(null, { status: 204, headers: corsHeaders({ "Cache-Control": "public, max-age=86400" }) });
      }

      if (request.method !== "GET" && request.method !== "HEAD") {
        return jsonResponse({ ok: false, error: "Method not allowed" }, 405, { Allow: "GET, HEAD, OPTIONS" });
      }

      if (pathname === "/" || pathname === "/v1/health" || pathname === "/health") {
        return jsonResponse({
          ok: true,
          service: "autogakumas-update",
          version: cfg.version,
          repo: `${cfg.owner}/${cfg.repo}`,
          default_tag: cfg.defaultTag,
          endpoints: {
            health: "/v1/health",
            manifest: "/v1/manifest.json",
            pack: "/v1/pack/<filename>",
            asset: "/v1/asset/<ref>/<relative_path>",
            release: "/v1/release/<tag>/<filename>",
          },
        });
      }

      const forceRefresh = url.searchParams.get("refresh") === "1";

      // 1) Manifest endpoint: /v1/manifest.json[?tag=data-latest]
      if (pathname === "/v1/manifest.json") {
        const tag = (url.searchParams.get("tag") || cfg.defaultTag).trim();
        if (!RE_SAFE_REF.test(tag)) {
          return jsonResponse({ ok: false, error: "Invalid release tag" }, 400);
        }
        const upstreamUrl = `https://github.com/${cfg.owner}/${cfg.repo}/releases/download/${encodeURIComponent(tag)}/update_manifest.json`;
        console.log(JSON.stringify({ message: "serve_manifest", tag, forceRefresh }));
        return await proxyGitHubStream({
          request,
          ctx,
          upstreamUrl,
          cacheControl: "public, max-age=60, s-maxage=120",
          contentTypeHint: "update_manifest.json",
          allowEdgeCache: true,
          forceRefresh,
        });
      }

      // 2) Pack endpoint: /v1/pack/<filename>[?tag=data-latest]
      if (pathname.startsWith("/v1/pack/")) {
        const rawFilename = pathname.slice("/v1/pack/".length);
        let filename = "";
        try {
          filename = decodeURIComponent(rawFilename);
        } catch {
          return jsonResponse({ ok: false, error: "Malformed filename encoding" }, 400);
        }
        if (hasPathTraversal(filename) || !RE_SAFE_PACK_FILE.test(filename)) {
          return jsonResponse({ ok: false, error: "Forbidden pack filename" }, 403);
        }
        const tag = (url.searchParams.get("tag") || cfg.defaultTag).trim();
        if (!RE_SAFE_REF.test(tag)) {
          return jsonResponse({ ok: false, error: "Invalid release tag" }, 400);
        }
        const upstreamUrl = `https://github.com/${cfg.owner}/${cfg.repo}/releases/download/${encodeURIComponent(tag)}/${encodeURIComponent(filename)}`;
        const isRolling = tag === cfg.defaultTag;
        const cacheControl = isRolling
          ? "public, max-age=300, s-maxage=600"
          : "public, max-age=86400, s-maxage=86400, immutable";
        console.log(JSON.stringify({ message: "serve_pack", tag, filename, forceRefresh }));
        return await proxyGitHubStream({
          request,
          ctx,
          upstreamUrl,
          cacheControl,
          contentTypeHint: filename,
          allowEdgeCache: true,
          forceRefresh,
        });
      }

      // 3) Incremental asset endpoint: /v1/asset/<ref>/<relative_path>
      if (pathname.startsWith("/v1/asset/")) {
        const rest = pathname.slice("/v1/asset/".length);
        const firstSlash = rest.indexOf("/");
        if (firstSlash <= 0) {
          return jsonResponse({ ok: false, error: "Expected /v1/asset/<ref>/<relative_path>" }, 400);
        }
        let ref = "";
        let relPath = "";
        try {
          ref = decodeURIComponent(rest.slice(0, firstSlash));
          relPath = decodeURIComponent(rest.slice(firstSlash + 1));
        } catch {
          return jsonResponse({ ok: false, error: "Malformed asset path encoding" }, 400);
        }
        if (!RE_SAFE_REF.test(ref)) {
          return jsonResponse({ ok: false, error: "Invalid git ref" }, 400);
        }
        if (hasPathTraversal(relPath) || !RE_SAFE_ASSET_PATH.test(relPath)) {
          return jsonResponse({ ok: false, error: "Forbidden asset path" }, 403);
        }
        const encodedRel = relPath
          .split("/")
          .map((seg) => encodeURIComponent(seg))
          .join("/");
        const upstreamUrl = `https://raw.githubusercontent.com/${cfg.owner}/${cfg.repo}/${encodeURIComponent(ref)}/${encodedRel}`;
        const immutableRef = RE_COMMIT_SHA.test(ref);
        const cacheControl = immutableRef
          ? "public, max-age=2592000, s-maxage=2592000, immutable"
          : "public, max-age=300, s-maxage=600";
        return await proxyGitHubStream({
          request,
          ctx,
          upstreamUrl,
          cacheControl,
          contentTypeHint: relPath,
          allowEdgeCache: true,
          forceRefresh,
        });
      }

      // 4) Full Windows installer stream accelerator: /v1/release/<tag>/<filename>
      if (pathname.startsWith("/v1/release/")) {
        const rest = pathname.slice("/v1/release/".length);
        const firstSlash = rest.indexOf("/");
        if (firstSlash <= 0) {
          return jsonResponse({ ok: false, error: "Expected /v1/release/<tag>/<filename>" }, 400);
        }
        let tag = "";
        let filename = "";
        try {
          tag = decodeURIComponent(rest.slice(0, firstSlash));
          filename = decodeURIComponent(rest.slice(firstSlash + 1));
        } catch {
          return jsonResponse({ ok: false, error: "Malformed release path encoding" }, 400);
        }
        if (!RE_SAFE_REF.test(tag)) {
          return jsonResponse({ ok: false, error: "Invalid release tag" }, 400);
        }
        if (hasPathTraversal(filename) || !RE_SAFE_INSTALLER_FILE.test(filename)) {
          return jsonResponse({ ok: false, error: "Forbidden release asset" }, 403);
        }
        const upstreamUrl = `https://github.com/${cfg.owner}/${cfg.repo}/releases/download/${encodeURIComponent(tag)}/${encodeURIComponent(filename)}`;
        console.log(JSON.stringify({ message: "serve_release", tag, filename }));
        return await proxyGitHubStream({
          request,
          ctx,
          upstreamUrl,
          cacheControl: "public, max-age=86400, s-maxage=86400",
          contentTypeHint: filename,
          allowEdgeCache: false, // Large >100MB binary: pure streaming without teeing
          forceRefresh: true,
        });
      }

      return jsonResponse({ ok: false, error: "Not found", path: pathname }, 404);
    } catch (error) {
      const msg = error instanceof Error ? error.message : String(error);
      console.error(JSON.stringify({ message: "unhandled_worker_error", error: msg }));
      return jsonResponse({ ok: false, error: "Internal worker error" }, 500);
    }
  },
};
