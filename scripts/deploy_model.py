"""Deploy packaged weights to the engine through the verified executor (with rollback).

    .venv-agent/bin/python scripts/deploy_model.py <package_dir> <name>     # Docker engine harness
    .venv-agent/bin/python scripts/deploy_model.py --base                    # back to the stock base model

Weights are copied to <model repository>/finance-qwen/weights/<name>/ (Triton only treats numeric
directories as model versions) and model.json is pointed at them. The executor unloads, loads, verifies
with a real generate request, and restores the previous model.json (and with it the previous weights) if
anything fails. On the cluster the same happens through the agent with the model volume.
"""

import argparse
import asyncio
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "mcp_agent"))

from autonomic.config import EngineConfig, ModelJsonStore  # noqa: E402
from autonomic.executor import Executor, ExecutorSettings  # noqa: E402
from autonomic.triton import TritonClient  # noqa: E402

ENGINE = os.path.join(ROOT, ".engine")
REPO_IN_CONTAINER = "/model_repository/finance-qwen"
BASE_PATH = f"{REPO_IN_CONTAINER}/1"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package", nargs="?")
    ap.add_argument("name", nargs="?")
    ap.add_argument("--base", action="store_true", help="serve the stock base weights in version 1")
    args = ap.parse_args()
    keys = dict(line.strip().split("=", 1) for line in open(os.path.join(ENGINE, "secrets.env")) if "=" in line)
    client = TritonClient("http://localhost:18000", "finance-qwen", admin_key=keys["ADMIN_KEY"],
                          infer_key=keys["INFER_KEY"], metrics_url="http://localhost:18002/metrics")
    store = ModelJsonStore(os.path.join(ENGINE, "repo", "finance-qwen", "1", "model.json"))
    ex = Executor(client, store, ExecutorSettings(load_timeout_s=240))
    if args.base:
        target = BASE_PATH
    else:
        if not (args.package and args.name):
            ap.error("package and name are required (or --base)")
        dest = os.path.join(ENGINE, "repo", "finance-qwen", "weights", args.name)
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.copytree(args.package, dest)
        target = f"{REPO_IN_CONTAINER}/weights/{args.name}"
    current = EngineConfig.from_doc(store.read())
    res = await ex.apply(current, reason=f"deploy {target}", model=target)
    print({k: res.to_dict()[k] for k in ("success", "stage", "message", "rolled_back", "rollback_ok", "downtime_s")})
    print("serving:", store.read()["model"])
    sys.exit(0 if res.success else 1)


if __name__ == "__main__":
    asyncio.run(main())
