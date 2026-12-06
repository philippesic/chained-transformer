from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SERVER = Path(__file__).resolve().parents[1] / "artifacts/llama-cuda/bin/llama-server"


def start_server(model: str, parallel: int, ctx: int, port: int, kv: str, log: Path) -> Any:
    srv = subprocess.Popen(
        [
            str(SERVER),
            "-m",
            model,
            "-ngl",
            "99",
            "-c",
            str(parallel * ctx),
            "-np",
            str(parallel),
            "-fa",
            "on",
            "--jinja",
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "-ctk",
            kv,
            "-ctv",
            kv,
            "--no-webui",
        ],
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(600):
        if srv.poll() is not None:
            sys.exit("server exited during startup")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    break
        except Exception:
            time.sleep(1)
    else:
        srv.kill()
        sys.exit("server did not start")
    pids = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.split()
    if str(srv.pid) not in pids:
        srv.kill()
        sys.exit("server did not start on the GPU")
    return srv


def request(url: str, job: dict[str, Any], k: int) -> dict[str, Any]:
    body = {
        "messages": job["messages"],
        "max_tokens": job["max_tokens"],
        "temperature": job["temperature"],
        "top_p": job["top_p"],
        "top_k": job["top_k"],
        "seed": 1000 * k + 7,
        "chat_template_kwargs": {"enable_thinking": job["think"]},
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            out = json.load(r)
    except urllib.error.HTTPError as e:
        return {
            "id": job["id"],
            "k": k,
            "content": "",
            "reasoning": "",
            "finish": "error",
            "error": e.read().decode()[:300],
            "tokens": 0,
        }
    choice = out["choices"][0]
    msg = choice["message"]
    return {
        "id": job["id"],
        "k": k,
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish": choice.get("finish_reason"),
        "tokens": out["usage"]["completion_tokens"],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--jobs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--ctx-per-slot", type=int, default=4096)
    ap.add_argument("--port", type=int, default=18431)
    ap.add_argument("--kv", default="f16")
    a = ap.parse_args()
    jobs = [json.loads(line) for line in a.jobs.open()]
    done: set[tuple[str, int]] = set()
    if a.out.exists():
        for line in a.out.open():
            r = json.loads(line)
            done.add((r["id"], r["k"]))
    work = [(j, k) for j in jobs for k in range(j.get("n", 1)) if (j["id"], k) not in done]
    srv = start_server(
        a.model, a.parallel, a.ctx_per_slot, a.port, a.kv, Path(str(a.out) + ".server.log")
    )
    url = f"http://127.0.0.1:{a.port}"
    lock = threading.Lock()
    count = [0, 0]
    t0 = time.time()
    with a.out.open("a") as out:

        def one(item: tuple[dict[str, Any], int]) -> None:
            rec = request(url, *item)
            with lock:
                out.write(json.dumps(rec) + "\n")
                out.flush()
                count[0] += 1
                count[1] += rec["tokens"]
                if count[0] % 50 == 0 or count[0] == len(work):
                    rate = count[1] / (time.time() - t0)
                    print(
                        f"done={count[0]}/{len(work)} tokens={count[1]} tps={rate:.0f}", flush=True
                    )

        try:
            with ThreadPoolExecutor(a.parallel) as ex:
                list(ex.map(one, work))
            print("generation complete", flush=True)
        finally:
            srv.terminate()
            srv.wait(30)


if __name__ == "__main__":
    main()
