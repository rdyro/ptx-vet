"""Thin Python bridge to run ptx-vet on NVIDIA PTX or JAX Mosaic GPU (Pallas) kernels."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
from importlib import metadata as _metadata
from collections.abc import Callable, Sequence
from typing import Any

try:
  __version__ = _metadata.version("ptx-vet")
except _metadata.PackageNotFoundError:
  __version__ = "0.1.0"

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
_IS_CHECKOUT = (_REPO_ROOT / "Cargo.toml").is_file()
_EXE_NAME = "ptx-vet.exe" if os.name == "nt" else "ptx-vet"
_DUMP_LOCK = threading.Lock()


class PtxPerfError(RuntimeError):
  def __init__(
    self,
    report: dict[str, Any],
    message: str,
    reports: dict[str, dict[str, Any]] | None = None,
  ):
    super().__init__(message)
    self.report = report
    self.reports = reports or {}


def _as_str_tuple(val: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> tuple[str, ...]:
  if isinstance(val, (str, os.PathLike)):
    s = str(val).strip()
    return (s,) if s else ()
  return tuple(s for x in val if (s := str(x).strip()))


def _resolve_repo_path(raw: str) -> pathlib.Path:
  p = pathlib.Path(raw).expanduser()
  return p if p.is_absolute() else (_REPO_ROOT / p)


def _cargo_config_target_dir() -> pathlib.Path | None:
  cfg = _REPO_ROOT / ".cargo" / "config.toml"
  if not cfg.is_file():
    return None
  try:
    import tomllib

    data = tomllib.loads(cfg.read_text(encoding="utf-8"))
    td = data.get("build", {}).get("target-dir")
    return _resolve_repo_path(td) if isinstance(td, str) and td else None
  except Exception:
    m = re.search(r"""^\s*target-dir\s*=\s*["']([^"']+)["']""", cfg.read_text(encoding="utf-8"), re.MULTILINE)
    return _resolve_repo_path(m.group(1)) if m else None


def _scripts_candidates() -> list[pathlib.Path]:
  dirs: list[pathlib.Path] = []
  if scripts_dir := sysconfig.get_path("scripts"):
    dirs.append(pathlib.Path(scripts_dir))
  dirs.append(pathlib.Path(sys.executable).resolve().parent)
  return [d / _EXE_NAME for d in dirs]


def _checkout_candidates() -> list[pathlib.Path]:
  if not _IS_CHECKOUT:
    return []
  cfg_dir = _cargo_config_target_dir()
  env_td = [pathlib.Path(d).expanduser(), _resolve_repo_path(d)] if (d := os.environ.get("CARGO_TARGET_DIR")) else []
  target_dirs = [
    *env_td,
    *([cfg_dir] if cfg_dir is not None else []),
    pathlib.Path.home() / ".cache" / "cargo-target" / "ptx-vet",
    _REPO_ROOT / "target",
  ]
  return [td / prof / _EXE_NAME for td in target_dirs for prof in ("release", "debug")]


def find_binary(build_if_missing: bool = False) -> pathlib.Path:
  if env_bin := os.environ.get("PTX_VET_BIN"):
    p = pathlib.Path(env_bin).expanduser()
    if not p.is_file():
      raise FileNotFoundError(f"PTX_VET_BIN points to missing file: {env_bin}")
    return p
  checkout_cands = _checkout_candidates()
  for c in (*checkout_cands, *_scripts_candidates()):
    if c.is_file():
      return c
  if found := shutil.which("ptx-vet"):
    return pathlib.Path(found)
  if build_if_missing and _IS_CHECKOUT:
    subprocess.run(["cargo", "build", "--release"], cwd=_REPO_ROOT, check=True)
    for c in checkout_cands:
      if c.is_file():
        return c
  raise FileNotFoundError(
    "ptx-vet binary not found; install via `pip install ptx-vet`, build with `cargo build --release`, or set PTX_VET_BIN"
  )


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
  rules_files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] = (),
  allow: str | Sequence[str] = (),
  enable: str | Sequence[str] = (),
  only: str | Sequence[str] = (),
  check_funcs: bool = False,
  ptxas: bool = False,
  dyn_smem: int | None = None,
  deny_warnings: bool = False,
  raise_on_reject: bool = True,
  build_if_missing: bool = False,
  _binary: pathlib.Path | None = None,
) -> dict[str, Any]:
  binary = _binary if _binary is not None else find_binary(build_if_missing=build_if_missing)
  cmd = [str(binary), "--json"]
  if arch:
    cmd += ["--arch", arch]
  if profile:
    cmd += ["--profile", profile]
  for rf in _as_str_tuple(rules_files):
    cmd += ["--rules", rf]
  if allow_t := _as_str_tuple(allow):
    cmd += ["--allow", ",".join(allow_t)]
  if enable_t := _as_str_tuple(enable):
    cmd += ["--enable", ",".join(enable_t)]
  if only_t := _as_str_tuple(only):
    cmd += ["--only", ",".join(only_t)]
  if check_funcs:
    cmd.append("--check-funcs")
  if ptxas:
    cmd.append("--ptxas")
  if dyn_smem is not None:
    cmd += ["--dyn-smem", str(dyn_smem)]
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


def warp_report(
  ptx: str,
  *,
  warp: int = 0,
  check_funcs: bool = False,
  build_if_missing: bool = False,
  _binary: pathlib.Path | None = None,
) -> list[dict[str, Any]]:
  """Run 32-lane SMEM bank-conflict and alignment simulation on a PTX module."""
  binary = _binary if _binary is not None else find_binary(build_if_missing=build_if_missing)
  cmd = [str(binary), "--warp-report", "--warp", str(warp), "--json"]
  if check_funcs:
    cmd.append("--check-funcs")
  cmd.append("-")
  proc = subprocess.run(cmd, input=ptx, text=True, encoding="utf-8", capture_output=True)
  if proc.returncode != 0:
    raise RuntimeError(f"ptx-vet --warp-report failed (exit {proc.returncode}): {proc.stderr.strip()}")
  try:
    return json.loads(proc.stdout)
  except json.JSONDecodeError as err:
    raise RuntimeError(f"ptx-vet --warp-report produced invalid JSON: {err}; stderr={proc.stderr.strip()!r}") from err


def diff_layout(
  orig_ptx: str,
  edited_ptx: str,
  *,
  warp: int = 0,
  build_if_missing: bool = False,
  _binary: pathlib.Path | None = None,
) -> dict[str, Any]:
  """Compare 32-lane MMA input and SMEM store layouts between original and edited PTX."""
  binary = _binary if _binary is not None else find_binary(build_if_missing=build_if_missing)
  with tempfile.TemporaryDirectory(prefix="ptx_vet_diff_") as tmpdir:
    edited_path = pathlib.Path(tmpdir) / "edited.ptx"
    edited_path.write_text(edited_ptx, encoding="utf-8")
    proc = subprocess.run(
      [str(binary), "--diff-layout", str(edited_path), "--warp", str(warp), "--json", "-"],
      input=orig_ptx,
      text=True,
      encoding="utf-8",
      capture_output=True,
    )
  if proc.returncode not in (0, 1):
    raise RuntimeError(f"ptx-vet --diff-layout failed (exit {proc.returncode}): {proc.stderr.strip()}")
  try:
    return json.loads(proc.stdout)
  except json.JSONDecodeError as err:
    raise RuntimeError(f"ptx-vet --diff-layout produced invalid JSON: {err}; stderr={proc.stderr.strip()!r}") from err


def dump_mgpu_ptx(fn: Callable[..., Any], /, *example_args: Any, **example_kwargs: Any) -> dict[str, str]:
  """Compile a JAX Mosaic GPU Pallas callable and capture all emitted .ptx files."""
  import jax

  with _DUMP_LOCK, tempfile.TemporaryDirectory(prefix="ptx_vet_mgpu_") as tmpdir:
    prev_to, prev_ptx = os.environ.get("MOSAIC_GPU_DUMP_TO"), os.environ.get("MOSAIC_GPU_DUMP_PTX")
    prev_cache = getattr(jax.config, "jax_enable_compilation_cache", None)
    os.environ["MOSAIC_GPU_DUMP_TO"] = tmpdir
    os.environ["MOSAIC_GPU_DUMP_PTX"] = "1"
    if prev_cache is not None:
      jax.config.update("jax_enable_compilation_cache", False)
    try:
      jax.jit(lambda *a, **kw: fn(*a, **kw)).lower(*example_args, **example_kwargs).compile()
    finally:
      if prev_cache is not None:
        jax.config.update("jax_enable_compilation_cache", prev_cache)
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
  /,
  *example_args: Any,
  arch: str | None = None,
  profile: str | None = None,
  rules_files: str | os.PathLike[str] | Sequence[str | os.PathLike[str]] = (),
  allow: str | Sequence[str] = (),
  enable: str | Sequence[str] = (),
  only: str | Sequence[str] = (),
  check_funcs: bool = False,
  ptxas: bool = False,
  dyn_smem: int | None = None,
  deny_warnings: bool = False,
  raise_on_reject: bool = True,
  build_if_missing: bool = False,
  example_kwargs: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
  """Compile a JAX Mosaic GPU kernel, extract its PTX, and run ptx-vet on every module."""
  binary = find_binary(build_if_missing=build_if_missing)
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
      ptxas=ptxas,
      dyn_smem=dyn_smem,
      deny_warnings=deny_warnings,
      raise_on_reject=False,
      _binary=binary,
    )
    for name, src in dumped.items()
  }
  rejected = [(name, rep) for name, rep in reports.items() if rep["rejected"]]
  if raise_on_reject and rejected:
    msg = "\n".join(_format_error(rep, module_name=name) for name, rep in rejected)
    raise PtxPerfError(rejected[0][1], msg, reports=reports)
  return reports
