const DEFAULT_TARGET_URL = "https://chat-bot-dt-1.onrender.com/health";
const DEFAULT_TIMEOUT_MS = 45000;
const DEFAULT_MAX_RETRIES = 2;
const RETRY_DELAY_MS = 3000;
const CRON_SCHEDULE = "*/5 * * * *";

function getTargetUrl(env) {
  const value = env?.TARGET_URL;
  return typeof value === "string" && value.trim() ? value.trim() : DEFAULT_TARGET_URL;
}

function getTimeoutMs(env) {
  const parsed = Number.parseInt(env?.TIMEOUT_MS, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : DEFAULT_TIMEOUT_MS;
}

function getMaxRetries(env) {
  const parsed = Number.parseInt(env?.MAX_RETRIES, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : DEFAULT_MAX_RETRIES;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function jsonResponse(body, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "no-store",
    },
  });
}

async function pingTarget(env, trigger, cron = null) {
  const targetUrl = getTargetUrl(env);
  const timeoutMs = getTimeoutMs(env);
  const maxRetries = getMaxRetries(env);
  const totalAttempts = maxRetries + 1;
  const startedAt = Date.now();

  let ok = false;
  let status = null;
  let attempts = 0;
  let error = null;

  for (let attempt = 1; attempt <= totalAttempts; attempt += 1) {
    attempts = attempt;
    try {
      const res = await fetch(targetUrl, {
        method: "GET",
        headers: {
          "User-Agent": "cf-keepalive-worker/1.0",
          "Cache-Control": "no-cache",
        },
        signal: AbortSignal.timeout(timeoutMs),
      });

      status = res.status;
      try {
        await res.body?.cancel();
      } catch {
        // Ignore body cancellation errors so cleanup never masks HTTP status.
      }

      if (status >= 200 && status < 400) {
        ok = true;
        error = null;
        break;
      }

      ok = false;
      error = `HTTP ${status}`;
    } catch (err) {
      ok = false;
      status = null;
      error = err instanceof Error ? err.message : String(err);
    }

    if (attempt < totalAttempts) {
      await sleep(RETRY_DELAY_MS);
    }
  }

  const duration_ms = Date.now() - startedAt;
  const timestamp = new Date().toISOString();

  console.log(
    JSON.stringify({
      event: "keepalive_ping",
      trigger,
      cron,
      target_url: targetUrl,
      ok,
      status,
      attempts,
      duration_ms,
      error,
      timestamp,
    }),
  );

  return {
    ok,
    status,
    attempts,
    duration_ms,
    target_url: targetUrl,
    timestamp,
    error,
  };
}

export default {
  async scheduled(controller, env, ctx) {
    ctx.waitUntil(pingTarget(env, "cron", controller.cron));
  },

  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const { pathname } = url;
    const method = request.method.toUpperCase();

    if (pathname === "/" || pathname === "/status") {
      if (method !== "GET") {
        return jsonResponse({ error: "method_not_allowed" }, 405);
      }
      return jsonResponse({
        service: "chat-bot-dt-keepalive",
        target_url: getTargetUrl(env),
        schedule: CRON_SCHEDULE,
        endpoints: {
          status: "/status",
          ping: "/ping",
        },
      });
    }

    if (pathname === "/ping") {
      if (method !== "GET" && method !== "POST") {
        return jsonResponse({ error: "method_not_allowed" }, 405);
      }
      const result = await pingTarget(env, "http");
      return jsonResponse(result, result.ok ? 200 : 502);
    }

    return jsonResponse({ error: "not_found" }, 404);
  },
};
