#!/usr/bin/env python3
"""Run the blind review council through the OpenClaw gateway model path."""
import argparse, json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "opus": "openrouter/z-ai/glm-5.3-flash",
    "fable": "openrouter/deepseek/deepseek-v4.1-flash-1214",
    "astra": "openrouter/openai/gpt-5-nano",
}
BASE = (
    "You are reviewing a web UI from screenshots (desktop and mobile). "
    "Score this UI out of 10, to one decimal place (x.x). For each point lost, name a specific, visible issue. "
    "Then list the 3 changes that would raise the score most, ranked by impact per effort. "
    "Judge only what is visible. Do not assume features that are not shown.\n\n"
    "Rubric (equal weight):\n"
    "1) information hierarchy;\n"
    "2) bus route legibility (status at a glance on the dashboard; lines, stops, and labels readable on the map; "
    "for other pages, the page's core content);\n"
    "3) visual consistency (spacing, type scale, color);\n"
    "4) responsiveness on mobile;\n"
    "5) accessibility (contrast, tap targets, labels, keyboard focus);\n"
    "6) loading, empty, and error states.\n\n"
    "Reply as plain text only, in three sections: SCORE (x.x), DEDUCTIONS (one visible issue per lost point), TOP 3 CHANGES (ranked).\n\n"
    "Page under review: {context}\n"
)


def run_one(model_id, files, prompt, out_path):
    cmd = [
        "openclaw", "infer", "model", "run", "--gateway", "--model", model_id,
        "--prompt", prompt, "--json",
    ]
    for f in files:
        cmd += ["--file", str(f)]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=ROOT)
    if p.returncode != 0:
        sys.stderr.write(p.stderr[-2000:] + "\n")
        raise SystemExit(f"model call failed: {model_id}: {p.stdout[-500:]}")
    raw = p.stdout
    start = raw.find("{")
    data = json.loads(raw[start:])
    out_path.write_text(json.dumps(data, indent=1))
    text = "\n".join(o.get("text", "") for o in data.get("outputs", []))
    cost = (data.get("usage") or {}).get("cost", {}).get("total", 0) or 0
    return text, float(cost)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("page")
    ap.add_argument("version")
    ap.add_argument("--context", required=True)
    ap.add_argument("--models", default="opus,fable,astra")
    ap.add_argument("--desktop", default=None)
    ap.add_argument("--mobile", default=None)
    args = ap.parse_args()
    d = ROOT / "screenshots" / args.page
    desktop = args.desktop or str(d / f"{args.version}-desktop.png")
    mobile = args.mobile or str(d / f"{args.version}-mobile.png")
    prompt = BASE.format(context=args.context)
    rdir = d / "reviews"
    rdir.mkdir(parents=True, exist_ok=True)
    total = 0.0
    for name in args.models.split(","):
        mid = MODELS[name]
        out = rdir / f"{args.version}-{name}.json"
        text, cost = run_one(mid, [desktop, mobile], prompt, out)
        total += cost
        print(f"===== {name} ({mid}) cost=${cost:.5f} =====")
        print(text.strip())
    print(f"\nTOTAL_COST ${total:.5f}")


if __name__ == "__main__":
    main()
