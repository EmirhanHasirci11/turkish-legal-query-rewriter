"""gemini-3.8-flash with a hard spending limit shared by every step that logs to the same usage file."""
import csv
import threading
import time
from pathlib import Path

MODEL = "gemini-3.8-flash"
PRICE_IN, PRICE_OUT = 0.75, 3.75     # USD per 1M tokens until 2026-12-31; thinking tokens are billed as output
RESERVE_USD = 0.03                   # held for every call in flight
FIELDS = ["date", "step", "item", "model", "input_tokens", "output_tokens", "cost_usd", "latency_s"]


class BudgetReached(RuntimeError):
    pass


class Gemini:
    def __init__(self, env: Path, usage: Path, max_usd: float):
        from dotenv import dotenv_values
        from google import genai
        key = dotenv_values(env).get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("GEMINI_API_KEY is missing in --env")
        self.client, self.usage, self.max_usd = genai.Client(api_key=key), usage, max_usd
        self.lock, self.in_flight = threading.Lock(), 0
        self.spent = 0.0
        if usage.exists():
            with open(usage, encoding="utf-8", newline="") as f:
                self.spent = sum(float(r["cost_usd"]) for r in csv.DictReader(f))

    def generate(self, step: str, item: str, prompt: str, system: str, schema: dict | None = None) -> dict:
        from google.genai import errors, types
        extra = {"response_mime_type": "application/json", "response_schema": schema} if schema else {}
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=0,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True), **extra)
        for attempt in range(6):
            with self.lock:
                if self.spent + RESERVE_USD * (self.in_flight + 1) > self.max_usd:
                    raise BudgetReached(f"stopped at ${self.spent:.4f} of ${self.max_usd:.2f}")
                self.in_flight += 1
            try:
                t0 = time.perf_counter()
                resp = self.client.models.generate_content(model=MODEL, contents=prompt, config=config)
                latency = time.perf_counter() - t0
            except errors.APIError as e:
                if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                    raise
                wait = 5 * 2 ** attempt
                print(f"{item}: API error {e.code}, again in {wait} s", flush=True)
                time.sleep(wait)
                continue
            finally:
                with self.lock:
                    self.in_flight -= 1
            u = resp.usage_metadata
            n_in = u.prompt_token_count or 0
            n_out = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
            cost = (n_in * PRICE_IN + n_out * PRICE_OUT) / 1e6
            with self.lock:
                self.spent += cost
                new = not self.usage.exists()
                with open(self.usage, "a", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, FIELDS, lineterminator="\n")
                    if new:
                        w.writeheader()
                    w.writerow({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "step": step, "item": item, "model": MODEL,
                                "input_tokens": n_in, "output_tokens": n_out, "cost_usd": f"{cost:.7f}",
                                "latency_s": round(latency, 2)})
            if resp.text and resp.text.strip():
                return {"text": resp.text, "input_tokens": n_in, "output_tokens": n_out, "cost_usd": round(cost, 7)}
            print(f"{item}: empty answer, asked again", flush=True)
        raise RuntimeError(f"{item}: no answer after 6 attempts")
