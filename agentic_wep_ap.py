import json
import os
import shutil
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import httpx
import psycopg

app = FastAPI(title="Agentic AI Web App")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://agentic_user:ChangeMeStrongPass123!@127.0.0.1:5432/agentic_db",
)


def init_db() -> None:
    # Ensure connection works on startup without failing if DB isn't ready yet
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1;")
    except Exception as exc:
        print(f"DB startup check warning: {exc}")


def save_execution(prompt: str, tools_invoked: list, response: str) -> None:
    try:
        with psycopg.connect(DATABASE_URL, connect_timeout=5) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO agent_executions (prompt, tools_invoked, response)
                    VALUES (%s, %s::jsonb, %s)
                    """,
                    (prompt, json.dumps(tools_invoked), response),
                )
            conn.commit()
    except Exception as exc:
        print(f"Failed to save execution to DB: {exc}")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


def calculate_expression(expression: str) -> dict:
    allowed = set("0123456789+-*/(). ")
    expr = expression.strip()
    if not expr or not set(expr).issubset(allowed):
        return {"error": "Expression contains unsupported characters."}
    try:
        value = eval(expr, {"__builtins__": None}, {})
        return {"expression": expr, "result": value}
    except Exception as exc:
        return {"error": f"Could not evaluate expression: {exc}"}


def lookup_system_metric(metric: str) -> dict:
    metric = metric.strip().lower()
    if metric in ("disk", "disk_pct", "storage"):
        total, used, free = shutil.disk_usage("/")
        return {
            "metric": "disk_usage",
            "used_pct": round((used / total) * 100, 1),
            "free_gb": round(free / (1024**3), 2),
            "total_gb": round(total / (1024**3), 2),
        }
    if metric in ("load", "cpu_load", "load_1m"):
        load1, load5, load15 = os.getloadavg()
        return {
            "metric": "cpu_load",
            "load_1m": round(load1, 2),
            "load_5m": round(load5, 2),
            "load_15m": round(load15, 2),
        }
    return {"error": "Unknown metric. Use 'disk_pct' or 'load_1m'."}


async def run_agent(prompt: str) -> dict:
    tools_invoked = []
    lower = prompt.lower()

    if any(k in lower for k in ["disk", "storage", "space", "df"]):
        out = lookup_system_metric("disk_pct")
        tools_invoked.append({"tool": "lookup_system_metric", "input": "disk_pct", "output": out})

    if any(k in lower for k in ["load", "cpu", "uptime"]):
        out = lookup_system_metric("load_1m")
        tools_invoked.append({"tool": "lookup_system_metric", "input": "load_1m", "output": out})

    math_candidate = "".join(ch for ch in prompt if ch in "0123456789+-*/(). ")
    if any(k in lower for k in ["calculate", "calc", "math", "+", "-", "*", "/", "%"]):
        if "of" in lower and "%" in lower:
            parts = lower.replace("%", " ").split()
            nums = [p for p in parts if p.replace(".", "", 1).isdigit()]
            if len(nums) >= 2:
                expr = f"({nums[0]} / 100) * {nums[1]}"
                out = calculate_expression(expr)
                tools_invoked.append({"tool": "calculate_expression", "input": expr, "output": out})
        elif any(op in math_candidate for op in ["+", "-", "*", "/"]):
            out = calculate_expression(math_candidate)
            tools_invoked.append({"tool": "calculate_expression", "input": math_candidate, "output": out})

    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1/chat/completions")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    if api_key:
        system_msg = (
            "You are a helpful AI agent. Summarize the user request and the "
            "results from the tools that were executed clearly and concisely."
        )
        user_msg = f"User prompt: {prompt}\nTool outputs: {tools_invoked}"
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    base_url,
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_msg},
                            {"role": "user", "content": user_msg},
                        ],
                        "temperature": 0.2,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                reply = data["choices"][0]["message"]["content"]
                save_execution(prompt, tools_invoked, reply)
                return {"prompt": prompt, "tools_invoked": tools_invoked, "response": reply}
        except Exception as exc:
            fallback_note = f" (LLM call note: {exc})"
    else:
        fallback_note = ""

    if not tools_invoked:
        reply = (
            "I received your request. Try asking me to calculate an expression "
            "(e.g., 'Calculate 15% of 2400') or check VM metrics "
            "(e.g., 'What is my disk usage and CPU load?')."
            + fallback_note
        )
    else:
        lines = ["Here is what I found using my tools:"]
        for item in tools_invoked:
            lines.append(f"- **{item['tool']}** (`{item['input']}`): `{item['output']}`")
        if fallback_note:
            lines.append(fallback_note)
        reply = "\n".join(lines)

    save_execution(prompt, tools_invoked, reply)
    return {"prompt": prompt, "tools_invoked": tools_invoked, "response": reply}


class AgentRequest(BaseModel):
    prompt: str


@app.post("/api/run")
async def api_run(req: AgentRequest):
    return await run_agent(req.prompt)


@app.get("/api/history")
def api_history(limit: int = 10):
    with psycopg.connect(DATABASE_URL, connect_timeout=5) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, prompt, tools_invoked, response, created_at
                FROM agent_executions
                ORDER BY id DESC
                LIMIT %s
                """,
                (min(max(limit, 1), 50),),
            )
            rows = cur.fetchall()
    return [
        {
            "id": r[0],
            "prompt": r[1],
            "tools_invoked": r[2],
            "response": r[3],
            "created_at": r[4].isoformat(),
        }
        for r in rows
    ]


@app.get("/", response_class=HTMLResponse)
def web_ui():
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Agentic AI Console</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 780px; margin: 40px auto; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
    h1 { margin-bottom: 6px; color: #38bdf8; }
    p.sub { color: #94a3b8; margin-top: 0; }
    textarea { width: 100%; height: 90px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; padding: 12px; font-size: 15px; box-sizing: border-box; }
    button { margin-top: 10px; background: #0284c7; color: white; border: none; padding: 10px 18px; border-radius: 8px; font-size: 15px; cursor: pointer; }
    button:hover { background: #0369a1; }
    .card { margin-top: 20px; background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }
    pre { background: #0b1120; padding: 12px; border-radius: 8px; overflow-x: auto; color: #a5f3fc; font-size: 13px; }
    .reply { white-space: pre-wrap; line-height: 1.5; }
  </style>
</head>
<body>
  <h1>Agentic AI Web Interface</h1>
  <p class="sub">Tools enabled: <code>calculate_expression</code> &amp; <code>lookup_system_metric</code> (logged to PostgreSQL)</p>
  <textarea id="prompt" placeholder="Example: Calculate 15% of 2400 and check current disk usage and CPU load"></textarea>
  <br />
  <button onclick="sendPrompt()">Run Agent</button>

  <div class="card" id="resultCard" style="display:none;">
    <h3>Agent Response</h3>
    <div class="reply" id="replyText"></div>
    <h4>Tool Execution Trace</h4>
    <pre id="traceJson"></pre>
  </div>

  <script>
    async function sendPrompt() {
      const prompt = document.getElementById("prompt").value.trim();
      if (!prompt) return;
      const res = await fetch("/api/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt })
      });
      const data = await res.json();
      document.getElementById("resultCard").style.display = "block";
      document.getElementById("replyText").textContent = data.response;
      document.getElementById("traceJson").textContent = JSON.stringify(data.tools_invoked, null, 2);
    }
  </script>
</body>
</html>
"""
