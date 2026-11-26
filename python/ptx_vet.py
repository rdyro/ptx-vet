"""Thin Python bridge to run ptx-vet on raw PTX or JAX Mosaic GPU (Pallas) kernels."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any, Callable, Sequence

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class PtxPerfError(RuntimeError):
  def __init__(self, report: dict[str, Any], message: str):
    super().__init__(message)
    self.report = report


def find_binary(build_if_missing: bool = False) -> pathlib.Path:
  if env_bin := os.environ.get("PTX_VET_BIN"):
    p = pathlib.Path(env_bin)
    if not p.is_file():
      raise FileNotFoundError(f"PTX_VET_BIN points to missing file: {env_bin}")
    return p
  target_dirs = [
    *([pathlib.Path(d)] if (d := os.environ.get("CARGO_TARGET_DIR")) else []),
    pathlib.Path.home() / ".cache" / "cargo-target" / "ptx-vet",
    _REPO_ROOT / "target",
  ]
  candidates = [td / prof / "ptx-vet" for td in target_dirs for prof in ("release", "debug")]
  for c in candidates:
    if c.is_file():
      return c
  if found := shutil.which("ptx-vet"):
    return pathlib.Path(found)
  if build_if_missing:
    subprocess.run(["cargo", "build", "--release"], cwd=_REPO_ROOT, check=True)
    for c in candidates:
      if c.is_file():
        return c
  raise FileNotFoundError("ptx-vet binary not found; build with `cargo build --release` or set PTX_VET_BIN")


def _format_error(report: dict[str, Any], module_name: str | None = None) -> str:
  prefix = f"[{module_name}] " if module_name else ""
  lines = [
    f"{prefix}ptx-vet rejected PTX (target={report['target']}, gen={report.get('gpu_gen', '?')}, "
    f"rejects={report['reject_count']}, warns={report['warn_count']}):"
  ]
  for f in report.get("findings", []):
    tag = f["severity"].upper()
    cnt = f" (x{f['count']})" if f["count"] > 1 else ""
    lines.append(
      f"  {tag}[{f['rule_id']}] {f['kernel']}:{f['line']}{cnt} (loop_depth={f['loop_depth']}): {f['instruction']}"
    )
    lines.append(f"    why: {f['why_slow']}")
    lines.append(f"    fix: {f['mgpu_fix']}")
  return "\n".join(lines)


def vet_ptx(
  ptx: str,
  *,
  arch: str | None = None,
  profile: str | None = None,
  rules_files: Sequence[str | os.PathLike[str]] = (),
  allow: Sequence[str] = (),
  enable: Sequence[str] = (),
  only: Sequence[str] = (),
  check_funcs: bool = False,
  deny_warnings: bool = False,
  raise_on_reject: bool = True,
  build_if_missing: bool = False,
) -> dict[str, Any]:
  cmd = [str(find_binary(build_if_missing=build_if_missing)), "--json"]
  if arch:
    cmd += ["--arch", arch]
  if profile:
    cmd += ["--profile", profile]
  for rf in rules_files:
    cmd += ["--rules", str(rf)]
  if allow:
    cmd += ["--allow", ",".join(allow)]
  if enable:
    cmd += ["--enable", ",".join(enable)]
  if only:
    cmd += ["--only", ",".join(only)]
  if check_funcs:
    cmd.append("--check-funcs")
  if deny_warnings:
    cmd.append("--deny-warnings")
  cmd.append("-")

  proc = subprocess.run(cmd, input=ptx, text=True, encoding="utf-8", capture_output=True)
  if proc.returncode not in (0, 1):
    raise RuntimeError(f"ptx-vet failed (exit {proc.returncode}): {proc.stderr.strip()}")
  try:
    report = json.loads(proc.stdout)
  except json.JSONDecodeError as err:
    raise RuntimeError(f"ptx-vet produced invalid JSON: {err}; stderr={proc.stderr.strip()!r}") from err
  if raise_on_reject and report["rejected"]:
    raise PtxPerfError(report, _format_error(report))
  return report


def vet_file(path: str | os.PathLike[str], **kwargs: Any) -> dict[str, Any]:
  return vet_ptx(pathlib.Path(path).read_text(encoding="utf-8", errors="replace"), **kwargs)


def dump_mgpu_ptx(fn: Callable[..., Any], *example_args: Any, **example_kwargs: Any) -> dict[str, str]:
  """Compile a JAX Mosaic GPU Pallas callable and capture all emitted .ptx files."""
  import jax

  with tempfile.TemporaryDirectory(prefix="ptx_vet_mgpu_") as tmpdir:
    prev_to, prev_ptx = os.environ.get("MOSAIC_GPU_DUMP_TO"), os.environ.get("MOSAIC_GPU_DUMP_PTX")
    os.environ["MOSAIC_GPU_DUMP_TO"] = tmpdir
    os.environ["MOSAIC_GPU_DUMP_PTX"] = "1"
    try:
      jax.jit(lambda *a, **kw: fn(*a, **kw)).lower(*example_args, **example_kwargs).compile()
    finally:
      if prev_to is None:
        os.environ.pop("MOSAIC_GPU_DUMP_TO", None)
      else:
        os.environ["MOSAIC_GPU_DUMP_TO"] = prev_to
      if prev_ptx is None:
        os.environ.pop("MOSAIC_GPU_DUMP_PTX", None)
      else:
        os.environ["MOSAIC_GPU_DUMP_PTX"] = prev_ptx
    root = pathlib.Path(tmpdir)
    return {
      str(p.relative_to(root)): p.read_text(encoding="utf-8", errors="replace")
      for p in sorted(root.rglob("*.ptx"))
    }


def vet_mgpu_kernel(
  fn: Callable[..., Any],
  *example_args: Any,
  arch: str | None = None,
  profile: str | None = None,
  rules_files: Sequence[str | os.PathLike[str]] = (),
  allow: Sequence[str] = (),
  enable: Sequence[str] = (),
  only: Sequence[str] = (),
  check_funcs: bool = False,
  deny_warnings: bool = False,
  raise_on_reject: bool = True,
  build_if_missing: bool = False,
  example_kwargs: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
  """Compile a JAX Mosaic GPU kernel, extract its PTX, and run ptx-vet on every module."""
  dumped = dump_mgpu_ptx(fn, *example_args, **(example_kwargs or {}))
  if not dumped:
    raise RuntimeError("No .ptx files were emitted by Mosaic GPU compilation")
  reports = {
    name: vet_ptx(
      src,
      arch=arch,
      profile=profile,
      rules_files=rules_files,
      allow=allow,
      enable=enable,
      only=only,
      check_funcs=check_funcs,
      deny_warnings=deny_warnings,
      raise_on_reject=False,
      build_if_missing=build_if_missing,
    )
    for name, src in dumped.items()
  }
  rejected = [(name, rep) for name, rep in reports.items() if rep["rejected"]]
  if raise_on_reject and rejected:
    msg = "\n".join(_format_error(rep, module_name=name) for name, rep in rejected)
    raise PtxPerfError(rejected[0][1], msg)
  return reports
