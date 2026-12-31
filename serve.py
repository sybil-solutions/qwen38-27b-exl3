#!/usr/bin/env python3
"""OpenAI-compatible server for Qwen/Qwen3.8-27B (EXL3 SCP_3.00bpw)
+ Official incoai/Qwen3.8-27B-DFlash2 (BLK=8, Non-Causal SWA-2048, W4A16/W8A16)
+ 262,144-token (256K) Paged Hadamard-32 Tensor-Core KV Cache (K4V3 / Q4 / K3V2 / Q8).

Works out of the box on BOTH:
  - Native Linux / Windows-WSL2 PCIe NVIDIA GPUs via libcuda.so.1 (zero PyTorch / zero tinygrad!)
  - Apple Silicon macOS + RTX 5060 Ti 16GB over Chestnut ASM2464 USB4 (zero NVIDIA macOS drivers!)
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import select
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))

import gpu_backend
import run_qwen38 as rq

START_TIME = time.time()

# ---------------------------------------------------------------------------
# Official Qwen/Qwen3.8-27B chat_template.jinja & XML tool-call parser
# ---------------------------------------------------------------------------
_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\n]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.S)

_TOOLS_SUFFIX = (
  "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
  "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
  "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n"
  "</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
  "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
  "- Required parameters MUST be specified\n"
  "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
  "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
  "</IMPORTANT>"
)

_REASONING_INST = {
  "xhigh": (
    "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, "
    "consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer."
  ),
  "medium": "",
  "low": (
    "Reasoning effort is set to low. Keep your thinking brief and focused, "
    "moving directly to the conclusion without unnecessary elaboration."
  ),
}


def _render_content(content) -> str:
  if content is None:
    return ""
  if isinstance(content, str):
    return content
  parts = []
  for p in content:
    if isinstance(p, dict) and p.get("type") in ("text", "input_text", "output_text"):
      parts.append(str(p.get("text", "")))
    elif isinstance(p, dict) and "text" in p:
      parts.append(str(p["text"]))
  return "".join(parts)


def _render_tool_calls(tool_calls) -> str:
  parts = []
  for idx, tc in enumerate(tool_calls):
    fn = tc.get("function", tc) if isinstance(tc, dict) else {}
    name = fn.get("name", "")
    args = fn.get("arguments")
    if isinstance(args, str):
      try:
        args = json.loads(args)
      except Exception:
        args = {}
    prefix = "" if idx == 0 else "\n"
    parts.append(f"{prefix}<tool_call>\n<function={name}>\n")
    if isinstance(args, dict):
      for k, v in args.items():
        vs = v if isinstance(v, str) else json.dumps(v)
        parts.append(f"<parameter={k}>\n{vs}\n</parameter>\n")
    parts.append("</function>\n</tool_call>")
  return "".join(parts)


def _parse_tool_calls(text: str) -> tuple[str, list]:
  calls = []

  def _sub(m):
    fname = m.group(1).strip()
    args = {}
    for pm in _PARAM_RE.finditer(m.group(2)):
      k, raw_v = pm.group(1).strip(), pm.group(2)
      v = raw_v
      if raw_v in ("true", "false", "null") or (raw_v and raw_v[0] in "{["):
        try:
          v = json.loads(raw_v)
        except Exception:
          v = raw_v
      args[k] = v
    calls.append({
      "id": f"call_{uuid.uuid4().hex[:12]}",
      "type": "function",
      "function": {"name": fname, "arguments": json.dumps(args)},
    })
    return ""

  clean = _TC_RE.sub(_sub, text).strip()
  return clean, calls


def format_qwen38_prompt(messages: list, tools=None, reasoning_effort=None,
                         enable_thinking=None, default_effort: str = "medium") -> tuple[str, bool]:
  """Exact match to official Qwen/Qwen3.8-27B chat_template.jinja."""
  eff = (reasoning_effort or "").lower() if isinstance(reasoning_effort, str) else None
  think = not (enable_thinking is False or eff in ("none", "off"))

  r_inst = ""
  if think:
    resolved = eff if eff in ("xhigh", "medium", "low") else default_effort
    r_inst = _REASONING_INST.get(resolved, "")

  has_sys = bool(messages and messages[0].get("role") in ("system", "developer"))
  sys_msg = _render_content(messages[0].get("content")).strip() if has_sys else ""
  loop_msgs = messages[1:] if has_sys else messages

  out = []
  if tools:
    out.append("<|im_start|>system\n")
    if r_inst:
      out.append(r_inst + "\n\n")
    out.append("# Tools\n\nYou have access to the following functions:\n\n<tools>")
    for t in tools:
      out.append("\n" + json.dumps(t))
    out.append(_TOOLS_SUFFIX)
    if sys_msg:
      out.append("\n\n" + sys_msg)
    out.append("<|im_end|>\n")
  else:
    if sys_msg:
      out.append("<|im_start|>system\n" + (r_inst + "\n\n" if r_inst else "") + sys_msg + "<|im_end|>\n")
    elif r_inst:
      out.append("<|im_start|>system\n" + r_inst + "<|im_end|>\n")

  n_msgs = len(loop_msgs)
  for idx, m in enumerate(loop_msgs):
    role = m.get("role", "user")
    if role == "developer":
      role = "system"
    content = _render_content(m.get("content")).strip()
    if role == "user":
      out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
    elif role == "assistant":
      rc = (m.get("reasoning_content") or m.get("reasoning") or "").strip()
      out.append("<|im_start|>assistant\n")
      out.append(f"<think>\n{rc}\n</think>\n\n{content}")
      tcs = m.get("tool_calls") or []
      if tcs:
        out.append(("\n\n" if content else "") + _render_tool_calls(tcs))
      out.append("<|im_end|>\n")
    elif role == "tool":
      prev_role = loop_msgs[idx - 1].get("role") if idx > 0 else None
      next_role = loop_msgs[idx + 1].get("role") if idx + 1 < n_msgs else None
      if prev_role != "tool":
        out.append("<|im_start|>user")
      out.append(f"\n<tool_response>\n{content}\n</tool_response>")
      if next_role != "tool":
        out.append("<|im_end|>\n")
    elif role != "system":
      out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")

  if think:
    out.append("<|im_start|>assistant\n<think>\n")
    return "".join(out), True
  out.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
  return "".join(out), False


def parse_qwen38_output(raw: str, started_in_think: bool = True):
  s = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "")
  reasoning = None
  body = s
  if started_in_think:
    if "</think>" in s:
      r_part, body = s.split("</think>", 1)
      reasoning = r_part.strip() or None
    else:
      return "", (s.strip() or None), []
  elif "<think>" in s and "</think>" in s:
    pre, rest = s.split("<think>", 1)
    r_part, post = rest.split("</think>", 1)
    reasoning = r_part.strip() or None
    body = pre + post
  clean_body, tool_calls = _parse_tool_calls(body)
  content = clean_body if (clean_body or not tool_calls) else None
  return content, reasoning, tool_calls


# ---------------------------------------------------------------------------
# Prometheus Metrics + Prefix-Cached Engine
# ---------------------------------------------------------------------------
class Metrics:
  def __init__(self):
    self._lock = threading.Lock()
    self.prompt_tokens = 0
    self.gen_tokens = 0
    self.requests = 0
    self.prefill_tokens = 0
    self.prefill_seconds = 0.0
    self.running = 0
    self.waiting = 0

  def enqueue(self):
    with self._lock:
      self.waiting += 1

  def cancel_waiting(self):
    with self._lock:
      self.waiting = max(0, self.waiting - 1)

  def start_req(self):
    with self._lock:
      self.waiting += 1

  def begin_gpu(self, was_queued: bool = True):
    with self._lock:
      if was_queued:
        self.waiting = max(0, self.waiting - 1)
      self.running += 1

  def add_prefill(self, total_prompt_toks: int, secs: float, computed_toks: int | None = None):
    if computed_toks is None:
      computed_toks = total_prompt_toks
    with self._lock:
      self.prompt_tokens += total_prompt_toks
      self.prefill_tokens += computed_toks
      self.prefill_seconds += max(0.0, secs)

  def add_gen(self, n_tok: int):
    with self._lock:
      self.gen_tokens += n_tok

  def finish_req(self, ok: bool = True):
    with self._lock:
      self.running = max(0, self.running - 1)
      if ok:
        self.requests += 1

  def render(self, model: str) -> str:
    with self._lock:
      return (
        f"process_start_time_seconds {START_TIME:.3f}\n"
        f'vllm:prompt_tokens_total{{model_name="{model}"}} {self.prompt_tokens}\n'
        f'vllm:generation_tokens_total{{model_name="{model}"}} {self.gen_tokens}\n'
        f'vllm:request_success_total{{model_name="{model}",finished_reason="stop"}} {self.requests}\n'
        f'vllm:engine_prefill_tokens_sum{{model_name="{model}"}} {self.prefill_tokens}\n'
        f'vllm:engine_prefill_seconds_sum{{model_name="{model}"}} {self.prefill_seconds:.6f}\n'
        f'vllm:num_requests_running{{model_name="{model}"}} {self.running}\n'
        f'vllm:num_requests_waiting{{model_name="{model}"}} {self.waiting}\n'
      )


class Qwen38Engine:
  def __init__(self, model_dir: Path, draft_dir: Path | None, kv_mode: str, max_ctx: int,
               served_name: str, spec: bool = True, df2_quant: str = "int4", tap_shift: int = 0,
               tau: float = 0.0, default_effort: str = "medium", prefix_slots: int = 1,
               embed_cache_n: int = -1, backend: str = "auto", device_id: int = 0):
    self.served_name = served_name
    self.max_ctx = max_ctx
    self.spec = spec and (draft_dir is not None and (Path(draft_dir) / "model.safetensors").exists())
    self.tau = float(tau)
    self.default_effort = default_effort
    self.lock = threading.Lock()
    self.metrics = Metrics()

    r = rq.Qwen38Runner(
      model_dir=model_dir,
      dflash_dir=draft_dir if self.spec else None,
      kv_mode=kv_mode,
      max_ctx=max_ctx,
      prefill_chunk=384,
      use_dflash=self.spec,
      df2_quant=df2_quant,
      tap_shift=tap_shift,
      dyn_tau=self.tau,
      use_gemv=True,
      embed_cache_n=embed_cache_n,
      backend=backend,
      device_id=device_id,
    )
    self.r = r

    # Bit-exact GPU-to-GPU VRAM prefix cache (aligned to 32-token KV pages!):
    # Snapshots 48x GDN conv+SSM state (150.0 MiB) + 5x DFlash-2 SWA-2048 rings (40.0 MiB) = 190.0 MiB/slot.
    self._df2_ring_bytes = rq.align256(r.DF2_SWA * r.DF2_NKV * r.DF2_HD * 2) if r.has_df2 else 0
    self._snap_bytes = r.state_zero_bytes + (r.DF2_NL * 2 * self._df2_ring_bytes if r.has_df2 else 0)
    self.prefix_slots = max(0, min(2, int(prefix_slots)))
    self.snap_last = {"buf": r.ctx.malloc(self._snap_bytes), "ids": []} if self.prefix_slots >= 1 else None
    self.snap_sys  = {"buf": r.ctx.malloc(self._snap_bytes), "ids": []} if self.prefix_slots >= 2 else None
    self.global_ids: list[int] = []

    # Pre-instantiate hot CUDA graphs before opening HTTP port
    r._get_graph("m1_base")
    r._get_graph("m1")
    for m in (384, 128, 64, 16, 1):
      r._get_graph(("pf", m, False, False))
      if self.spec:
        r._get_graph(("pf", m, True, False))
        r._get_graph(("pf", m, True, True))
    if self.spec:
      r._get_graph("commit_draft")
      if r.embed_cache_n > 0:
        r._get_graph("draft_only")
        r._get_graph(("fused_vcd", 8))
      else:
        r._get_graph(("verify", 8))

    w = self.handle_chat({"messages": [{"role": "user", "content": "Say OK."}], "enable_thinking": False, "max_tokens": 16})
    print(
      f"[Qwen3.8-27B] Warmup OK: {w['content']!r} ({w['decode_tps']:.1f} tok/s) | "
      f"prefix_cache={self.prefix_slots}x{self._snap_bytes/1048576:.1f} MiB",
      flush=True,
    )
    self.metrics = Metrics()
    if self.snap_last is not None:
      self.snap_last["ids"] = []
    if self.snap_sys is not None:
      self.snap_sys["ids"] = []
    self.global_ids = []

  def _snap_pairs(self, slot: dict, saving: bool) -> list[tuple[int, int, int]]:
    r = self.r
    buf = slot["buf"]
    pairs, off = [], 0

    def add(vram_va: int, nbytes: int):
      nonlocal off
      pairs.append((buf + off, vram_va, nbytes) if saving else (vram_va, buf + off, nbytes))
      off += nbytes

    add(r.d_kv_state, r.state_zero_bytes)
    if r.has_df2:
      for l in range(r.DF2_NL):
        dl = r.df2["layers"][l]
        add(dl["k_ring"], self._df2_ring_bytes)
        add(dl["v_ring"], self._df2_ring_bytes)
    return pairs

  def _save_snap(self, slot: dict, ids: list[int]):
    assert len(ids) >= 32 and len(ids) % 32 == 0
    gpu_backend.d2d_batch(self.r.ctx, self._snap_pairs(slot, saving=True))
    slot["ids"] = list(ids)

  def _restore_snap(self, slot: dict):
    gpu_backend.d2d_batch(self.r.ctx, self._snap_pairs(slot, saving=False))
    self.r.pos = len(slot["ids"])
    self.r.df2_ctx_len = self.r.pos

  def _prefill_cached(self, prompt_ids: list[int], cancel_ev=None, sys_snap_pos=None):
    r = self.r
    n = len(prompt_ids)
    t_pf0 = time.perf_counter()

    best_snap, best_len = None, 0
    for snap in (self.snap_last, self.snap_sys):
      if snap is None:
        continue
      s_ids = snap["ids"]
      L = len(s_ids)
      if L <= best_len or L >= n:
        continue
      if len(self.global_ids) >= L and self.global_ids[:L] == s_ids and prompt_ids[:L] == s_ids:
        best_snap, best_len = snap, L

    if best_snap is not None:
      self._restore_snap(best_snap)
      pos = best_len
      self.global_ids = self.global_ids[:pos]
    else:
      r.reset_state()
      pos = 0
      self.global_ids = []

    computed_pf = n - pos
    C = r.prefill_chunk
    df2_start = max(0, n - r.DF2_SWA)

    sys_target = ((sys_snap_pos // 32) * 32) if (self.snap_sys is not None and sys_snap_pos is not None and sys_snap_pos >= 64) else None
    need_sys = (
      sys_target is not None and pos < sys_target < n
      and not (len(self.snap_sys["ids"]) == sys_target and self.snap_sys["ids"] == prompt_ids[:sys_target]
               and len(self.global_ids) >= sys_target and self.global_ids[:sys_target] == self.snap_sys["ids"])
    )
    last_target = ((n - 1) // 32) * 32
    need_last = (self.snap_last is not None and last_target >= 32 and last_target > pos)

    while pos < n:
      if cancel_ev is not None and cancel_ev.is_set():
        return None
      next_stop = n
      if need_sys and pos < sys_target < next_stop:
        next_stop = sys_target
      if need_last and pos < last_target < next_stop:
        next_stop = last_target
      rem = next_stop - pos
      if rem >= C:
        m = C
      elif rem >= 128 and C > 128:
        m = 128
      elif rem >= 64 and C > 64:
        m = 64
      elif rem >= 16:
        m = 16
      else:
        m = 1
      is_last = (pos + m == n)
      do_df2 = self.spec and (
        (pos + m > df2_start)
        or (need_sys and pos < sys_target and pos + m > sys_target - r.DF2_SWA)
        or (need_last and pos < last_target and pos + m > last_target - r.DF2_SWA)
      )
      st_bytes = r._pack_state(pos, pos + m, 0, m, pos, pos + m)
      if m == 1 and is_last:
        g = r._get_graph("m1" if do_df2 else "m1_base")
      else:
        g = r._get_graph(("pf", m, do_df2, is_last))
      r._launch_sync(prompt_ids[pos:pos + m], m, st_bytes, g)
      self.global_ids.extend(prompt_ids[pos:pos + m])
      pos += m
      r.pos = pos
      if do_df2:
        r.df2_ctx_len = pos
      if need_sys and pos == sys_target:
        self._save_snap(self.snap_sys, prompt_ids[:sys_target])
        need_sys = False
      if need_last and pos == last_target:
        self._save_snap(self.snap_last, prompt_ids[:last_target])
        need_last = False

    anchor = int(r._read_out_ids(1)[0])
    t_pf = max(1e-6, time.perf_counter() - t_pf0)
    return anchor, best_len, computed_pf, t_pf

  def handle_chat(self, req: dict, send_chunk=None, cancel_ev=None, already_queued: bool = False):
    r = self.r
    messages = req.get("messages") or []
    tools = req.get("tools")
    effort = req.get("reasoning_effort")
    chat_kwargs = req.get("chat_template_kwargs") or {}
    enable_thinking = req.get("enable_thinking", chat_kwargs.get("enable_thinking", None))
    max_tok = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
    max_tok = max(1, min(max_tok, 65536))

    prompt, started_in_think = format_qwen38_prompt(
      messages, tools=tools, reasoning_effort=effort,
      enable_thinking=enable_thinking, default_effort=self.default_effort,
    )
    prompt_ids = r.tok.encode(prompt, add_special_tokens=False).ids
    if len(prompt_ids) + 16 > self.max_ctx:
      raise ValueError(f"Prompt length {len(prompt_ids)} exceeds max_ctx {self.max_ctx}")

    sys_snap_pos = None
    if self.snap_sys is not None:
      try:
        u_idx = prompt.find("<|im_start|>user\n")
        if u_idx > 0:
          sp_ids = r.tok.encode(prompt[:u_idx], add_special_tokens=False).ids
          if 64 <= len(sp_ids) < len(prompt_ids):
            sys_snap_pos = len(sp_ids)
      except Exception:
        pass

    if not already_queued:
      self.metrics.start_req()
    ok = False
    with self.lock:
      self.metrics.begin_gpu(was_queued=True)
      try:
        pf_res = self._prefill_cached(prompt_ids, cancel_ev=cancel_ev, sys_snap_pos=sys_snap_pos)
        if pf_res is None:
          return {"cancelled": True}
        anchor, cached_tok, computed_pf, t_pf = pf_res
        self.metrics.add_prefill(len(prompt_ids), t_pf, computed_toks=computed_pf)

        acc_ids: list[int] = []
        st = {"pos": 0, "in_think": started_in_think, "in_tool": False, "buf": "", "tool_buf": "", "tool_calls": []}

        def on_batch(new_ids):
          self.metrics.add_gen(len(new_ids))
          if send_chunk is None:
            return
          acc_ids.extend(new_ids)
          full = r.tok.decode(acc_ids, skip_special_tokens=False)
          cut = len(full)
          if full.endswith("\ufffd"):
            cut = full.rfind("\ufffd")
          lt = full.rfind("<", max(st["pos"], cut - 24), cut)
          if lt >= st["pos"] and ">" not in full[lt:cut]:
            cut = lt
          delta = full[st["pos"]:cut]
          if not delta:
            return
          st["pos"] = cut
          buf = st["buf"] + delta
          st["buf"] = ""
          while buf:
            if st["in_think"]:
              ti = buf.find("</think>")
              if ti < 0:
                send_chunk({"reasoning_content": buf})
                buf = ""
                break
              if ti > 0:
                send_chunk({"reasoning_content": buf[:ti]})
              st["in_think"] = False
              buf = buf[ti + len("</think>"):].lstrip("\n")
            elif st["in_tool"]:
              ei = buf.find("</tool_call>")
              if ei < 0:
                st["tool_buf"] += buf
                buf = ""
                break
              st["tool_buf"] += buf[:ei + len("</tool_call>")]
              _, calls = _parse_tool_calls(st["tool_buf"])
              st["tool_calls"].extend(calls)
              st["tool_buf"] = ""
              st["in_tool"] = False
              buf = buf[ei + len("</tool_call>"):]
            else:
              tci = buf.find("<tool_call>")
              if tci < 0:
                clean = buf.replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if clean:
                  send_chunk({"content": clean})
                buf = ""
                break
              if tci > 0:
                clean = buf[:tci].replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if clean:
                  send_chunk({"content": clean})
              st["in_tool"] = True
              st["tool_buf"] = "<tool_call>"
              buf = buf[tci + len("<tool_call>"):]

        if self.spec:
          gen, stats = r.generate_dflash2(
            prompt_ids, max_new_tokens=max_tok, tau=self.tau,
            on_batch=on_batch, cancel_ev=cancel_ev, already_prefilled_anchor=anchor, prefill_dt=t_pf,
          )
        else:
          gen, stats = r.generate_base(
            prompt_ids, max_new_tokens=max_tok,
            on_batch=on_batch, cancel_ev=cancel_ev, already_prefilled_anchor=anchor, prefill_dt=t_pf,
          )
        if stats.get("cancelled"):
          return {"cancelled": True}

        self.global_ids.extend(gen[:-1])
        t_dec = max(1e-6, stats.get("decode_s", 1e-6))

        if send_chunk is not None:
          if acc_ids:
            full = r.tok.decode(acc_ids, skip_special_tokens=False)
            tail = full[st["pos"]:]
            if tail:
              if st["in_think"]:
                send_chunk({"reasoning_content": tail})
              elif st["in_tool"]:
                st["tool_buf"] += tail
              else:
                clean = tail.replace("<|im_end|>", "").replace("<|endoftext|>", "")
                if clean:
                  send_chunk({"content": clean})
          if st["tool_buf"]:
            _, calls = _parse_tool_calls(st["tool_buf"])
            st["tool_calls"].extend(calls)
          if st["tool_calls"]:
            for ti, tc in enumerate(st["tool_calls"]):
              send_chunk({"tool_calls": [{"index": ti, **tc}]})
          finish = "tool_calls" if st["tool_calls"] else ("length" if len(gen) >= max_tok and gen[-1] not in r.STOP_IDS else "stop")
          ok = True
          pf_new = len(prompt_ids) - cached_tok
          sys.stderr.write(
            f"[qwen3.8-27b] prompt={len(prompt_ids)} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
            f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s, AL={stats.get('al', 1.0):.2f}) finish={finish}\n"
          )
          sys.stderr.flush()
          return {
            "finish_reason": finish,
            "prompt_tokens": len(prompt_ids),
            "cached_tokens": cached_tok,
            "completion_tokens": len(gen),
            "decode_tps": max(1, len(gen) - 1) / t_dec,
            "prefill_tps": pf_new / t_pf,
          }

        raw = r.tok.decode(gen, skip_special_tokens=False)
        content, reasoning, tool_calls = parse_qwen38_output(raw, started_in_think=started_in_think)
        finish = "tool_calls" if tool_calls else ("length" if len(gen) >= max_tok and gen[-1] not in r.STOP_IDS else "stop")
        ok = True
        pf_new = len(prompt_ids) - cached_tok
        sys.stderr.write(
          f"[qwen3.8-27b] prompt={len(prompt_ids)} cached={cached_tok} pf={pf_new} ({t_pf:.2f}s, {pf_new/t_pf:.0f} t/s) "
          f"gen={len(gen)} ({max(1, len(gen)-1)/t_dec:.1f} t/s, AL={stats.get('al', 1.0):.2f}) finish={finish}\n"
        )
        sys.stderr.flush()
        return {
          "content": content,
          "reasoning_content": reasoning,
          "tool_calls": tool_calls,
          "finish_reason": finish,
          "prompt_tokens": len(prompt_ids),
          "cached_tokens": cached_tok,
          "completion_tokens": len(gen),
          "decode_tps": max(1, len(gen) - 1) / t_dec,
          "prefill_tps": pf_new / t_pf,
        }
      finally:
        self.metrics.finish_req(ok=ok)


def main():
  ap = argparse.ArgumentParser(description="Qwen/Qwen3.8-27B EXL3 + DFlash-2 OpenAI server")
  ap.add_argument("--model-dir", type=Path, default=rq.default_model_dir())
  ap.add_argument("--draft-dir", type=Path, default=rq.default_dflash_dir())
  ap.add_argument("--served-name", default="qwen3.8-27b")
  ap.add_argument("--backend", default="auto", choices=["auto", "cuda", "usb"])
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--kv", default="k4v3", choices=list(rq.Qwen38Runner.KV_MODES.keys()))
  ap.add_argument("--max-ctx", type=int, default=262144)
  ap.add_argument("--df2-quant", default="int4", choices=["int4", "int8"])
  ap.add_argument("--tap-shift", type=int, default=0)
  ap.add_argument("--tau", type=float, default=0.0)
  ap.add_argument("--default-reasoning-effort", default="medium", choices=["xhigh", "medium", "low"])
  ap.add_argument("--prefix-slots", type=int, default=1)
  ap.add_argument("--embed-cache", type=int, default=-1, help="GPU BF16 embedding cache size (-1=auto: 65536 on 16GB, 248320 on >=20GB)")
  ap.add_argument("--no-spec", action="store_true")
  ap.add_argument("--host", default="0.0.0.0")
  ap.add_argument("--port", type=int, default=8080)
  args = ap.parse_args()

  served = args.served_name
  engine = Qwen38Engine(
    args.model_dir, args.draft_dir, args.kv, args.max_ctx, served,
    spec=not args.no_spec, df2_quant=args.df2_quant, tap_shift=args.tap_shift,
    tau=args.tau, default_effort=args.default_reasoning_effort, prefix_slots=args.prefix_slots,
    embed_cache_n=args.embed_cache, backend=args.backend, device_id=args.device,
  )

  job_q: queue.Queue = queue.Queue()
  stop_ev = threading.Event()

  def is_sock_closed(conn) -> bool:
    try:
      r, _, _ = select.select([conn], [], [], 0)
      if r and not conn.recv(1, socket.MSG_PEEK):
        return True
    except OSError:
      return True
    return False

  class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *a):
      sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {self.address_string()} {fmt % a}\n")
      sys.stderr.flush()

    def _cors(self):
      self.send_header("Access-Control-Allow-Origin", "*")
      self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
      self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send(self, code, obj):
      body = json.dumps(obj).encode()
      try:
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
          self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
      except (BrokenPipeError, ConnectionResetError, OSError):
        pass

    def _send_text(self, code, text, ctype="text/plain; version=0.0.4; charset=utf-8"):
      body = text.encode()
      try:
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
          self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
      except (BrokenPipeError, ConnectionResetError, OSError):
        pass

    def do_OPTIONS(self):
      self.close_connection = True
      self.send_response(204)
      self._cors()
      self.send_header("Content-Length", "0")
      self.send_header("Connection", "close")
      self.end_headers()

    def do_GET(self):
      self.close_connection = True
      path = self.path.split("?", 1)[0]
      if path in ("/health", "/v1/health"):
        return self._send(200, {"status": "ok", "model": served, "backend": engine.r.backend_name})
      if path == "/metrics":
        return self._send_text(200, engine.metrics.render(served))
      if path == "/v1/models":
        return self._send(200, {
          "object": "list",
          "data": [{
            "id": served,
            "object": "model",
            "created": int(START_TIME),
            "owned_by": "sybil-solutions",
            "max_model_len": args.max_ctx,
          }],
        })
      self._send(404, {"error": "not found"})

    def _read_body(self) -> bytes:
      te = (self.headers.get("Transfer-Encoding") or "").lower()
      if "chunked" in te:
        out = bytearray()
        while True:
          line = self.rfile.readline()
          if not line:
            break
          sz = int(line.split(b";", 1)[0].strip(), 16)
          if sz == 0:
            while True:
              tr = self.rfile.readline()
              if not tr or tr in (b"\r\n", b"\n"):
                break
            break
          out.extend(self.rfile.read(sz))
          self.rfile.read(2)
        return bytes(out)
      n = int(self.headers.get("Content-Length", "0"))
      return self.rfile.read(n) if n > 0 else b""

    def do_POST(self):
      self.close_connection = True
      path = self.path.split("?", 1)[0]
      raw_body = self._read_body()
      if path in ("/tokenize", "/v1/tokenize", "/v1/token/encode"):
        try:
          req = json.loads(raw_body.decode()) if raw_body else {}
        except Exception as e:
          return self._send(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
        text = req.get("text")
        if text is None:
          text = req.get("prompt")
        if text is None:
          text = req.get("content", "")
        if not isinstance(text, str):
          return self._send(400, {"error": {"message": "text/prompt/content must be a string", "type": "invalid_request_error"}})
        enc = engine.r.tok.encode(text, add_special_tokens=False)
        ids = enc.ids if hasattr(enc, "ids") else list(enc)
        return self._send(200, {"tokens": ids, "count": len(ids), "length": len(ids)})
      if path != "/v1/chat/completions":
        return self._send(404, {"error": "not found"})
      try:
        req = json.loads(raw_body.decode()) if raw_body else {}
      except Exception as e:
        return self._send(400, {"error": {"message": f"Invalid JSON: {e}", "type": "invalid_request_error"}})
      if not isinstance(req, dict) or not isinstance(req.get("messages"), list) or not req["messages"]:
        return self._send(400, {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}})

      cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
      now = int(time.time())
      cancel_ev = threading.Event()
      done = threading.Event()
      box: dict = {}

      try:
        if req.get("stream"):
          self.send_response(200)
          self._cors()
          self.send_header("Content-Type", "text/event-stream")
          self.send_header("Cache-Control", "no-cache")
          self.send_header("X-Accel-Buffering", "no")
          self.send_header("Connection", "close")
          self.end_headers()

          wlock = threading.Lock()
          st_sse = {"last_write": time.monotonic(), "last_data": time.monotonic(), "got_token": False}

          def write_sse(payload: bytes, is_data: bool = False) -> bool:
            if cancel_ev.is_set():
              return False
            with wlock:
              if cancel_ev.is_set():
                return False
              try:
                self.wfile.write(payload)
                self.wfile.flush()
                t_now = time.monotonic()
                st_sse["last_write"] = t_now
                if is_data:
                  st_sse["last_data"] = t_now
                return True
              except (BrokenPipeError, ConnectionResetError, OSError):
                cancel_ev.set()
                return False

          init_chunk = {
            "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
          }
          if not write_sse(f"data: {json.dumps(init_chunk)}\n\n".encode(), is_data=True):
            return

          def emit(delta: dict):
            st_sse["got_token"] = True
            chunk = {
              "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
              "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            write_sse(f"data: {json.dumps(chunk)}\n\n".encode(), is_data=True)

          engine.metrics.enqueue()
          job_q.put((req, emit, cancel_ev, done, box))

          while not done.wait(timeout=3.0):
            if cancel_ev.is_set() or is_sock_closed(self.connection):
              cancel_ev.set()
              break
            t_now = time.monotonic()
            if not st_sse["got_token"] and (t_now - st_sse["last_data"]) >= 12.0:
              hb = {
                "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
                "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
              }
              if not write_sse(f"data: {json.dumps(hb)}\n\n".encode(), is_data=True):
                break
            elif (t_now - st_sse["last_write"]) >= 5.0:
              if not write_sse(b": keepalive\n\n"):
                break

          if cancel_ev.is_set():
            return
          if "err" in box:
            err_chunk = {"error": {"message": str(box["err"]), "type": "server_error"}}
            write_sse(f"data: {json.dumps(err_chunk)}\n\n".encode(), is_data=True)
            write_sse(b"data: [DONE]\n\n")
            return
          res = box["res"]
          if res.get("cancelled"):
            return
          end_chunk = {
            "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
            "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
          }
          write_sse(f"data: {json.dumps(end_chunk)}\n\n".encode(), is_data=True)
          if (req.get("stream_options") or {}).get("include_usage"):
            u_chunk = {
              "id": cid, "object": "chat.completion.chunk", "created": now, "model": served,
              "choices": [],
              "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                "prompt_tokens_details": {"cached_tokens": res.get("cached_tokens", 0)},
              },
            }
            write_sse(f"data: {json.dumps(u_chunk)}\n\n".encode(), is_data=True)
          write_sse(b"data: [DONE]\n\n")
          return

        engine.metrics.enqueue()
        job_q.put((req, None, cancel_ev, done, box))
        while not done.wait(timeout=2.0):
          if is_sock_closed(self.connection):
            cancel_ev.set()
            break
        if cancel_ev.is_set():
          return
        if "err" in box:
          raise box["err"]
        res = box["res"]
        if res.get("cancelled"):
          return
        msg = {"role": "assistant", "content": res["content"]}
        if res.get("reasoning_content"):
          msg["reasoning_content"] = res["reasoning_content"]
        if res.get("tool_calls"):
          msg["tool_calls"] = res["tool_calls"]
        self._send(200, {
          "id": cid,
          "object": "chat.completion",
          "created": now,
          "model": served,
          "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
          "usage": {
            "prompt_tokens": res["prompt_tokens"],
            "completion_tokens": res["completion_tokens"],
            "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            "prompt_tokens_details": {"cached_tokens": res.get("cached_tokens", 0)},
            "decode_tps": round(res["decode_tps"], 2),
            "prefill_tps": round(res["prefill_tps"], 1),
          },
        })
      except (BrokenPipeError, ConnectionResetError):
        cancel_ev.set()
      except ValueError as e:
        self._send(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
      except Exception as e:
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        self._send(500, {"error": {"message": str(e), "type": "server_error"}})

  srv = ThreadingHTTPServer((args.host, args.port), Handler)
  srv.daemon_threads = True

  def _sig(*_):
    stop_ev.set()
    job_q.put(None)

  signal.signal(signal.SIGTERM, _sig)
  signal.signal(signal.SIGINT, _sig)

  http_thr = threading.Thread(target=srv.serve_forever, daemon=True)
  http_thr.start()
  print(
    f"[qwen38-27b-exl3] Serving {served} on http://{args.host}:{args.port}/v1 "
    f"(backend={engine.r.backend_name}, ctx={args.max_ctx}, kv={args.kv}, df2={args.df2_quant}, spec={engine.spec})",
    flush=True,
  )

  while not stop_ev.is_set():
    item = job_q.get()
    if item is None:
      break
    req, send_chunk, cancel_ev, done, box = item
    if cancel_ev.is_set():
      engine.metrics.cancel_waiting()
      done.set()
      continue
    try:
      box["res"] = engine.handle_chat(req, send_chunk=send_chunk, cancel_ev=cancel_ev, already_queued=True)
    except Exception as e:
      box["err"] = e
    finally:
      done.set()
  srv.shutdown()


if __name__ == "__main__":
  main()
