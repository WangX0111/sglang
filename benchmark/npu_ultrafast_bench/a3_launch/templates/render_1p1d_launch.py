"""Authoritative parser rendering 1P1D env vars and launch args directly from YAML.

Eliminates configuration drift between ``1p1d_a3_ascend_disagg.yaml`` and
``launch_1p1d_prefill_decode.sh``. Works with PyYAML when installed and falls
back to a minimal stdlib parser for the subset of YAML used in the template.
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(x) for x in inner.split(",")]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def _minimal_yaml_load(text: str) -> Dict[str, Any]:
    """Stdlib fallback parser for nested mappings/lists in 1p1d_a3_ascend_disagg.yaml."""
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Any]] = [(-1, root)]

    lines = text.splitlines()
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        container = stack[-1][1]

        if stripped.startswith("- "):
            if not isinstance(container, list):
                raise ValueError(f"YAML list item without list parent at line {idx + 1}")
            container.append(_parse_scalar(stripped[2:]))
            continue

        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        # Strip trailing inline comment only when outside quotes
        if rest and rest[0] not in ('"', "'") and " #" in rest:
            rest = rest.split(" #", 1)[0].strip()

        if rest == "":
            # Peek next non-empty, non-comment line to decide dict vs list
            next_is_list = False
            for nxt in lines[idx + 1 :]:
                ns = nxt.strip()
                if not ns or ns.startswith("#"):
                    continue
                next_is_list = ns.startswith("- ")
                break
            child: Any = [] if next_is_list else {}
            container[key] = child
            stack.append((indent, child))
        else:
            container[key] = _parse_scalar(rest)
    return root


def load_1p1d_yaml(yaml_path: str | Path) -> Dict[str, Any]:
    text = Path(yaml_path).read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped]

        data = yaml.safe_load(text)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return _minimal_yaml_load(text)


def build_1p1d_plan(
    config: Mapping[str, Any],
    *,
    role: str,
    model_path: str,
    prefill_node_ip: str = "127.0.0.1",
    transfer_protocol: str = "sdma",
    bootstrap_port: Optional[int] = None,
    port_override: Optional[int] = None,
    draft_model_path: Optional[str] = None,
    enable_dspark_spec: Optional[bool] = None,
) -> Dict[str, Any]:
    """Build exact env dict and CLI argv list for ``prefill`` or ``decode`` from YAML."""
    norm_role = role.strip().lower()
    if norm_role not in ("prefill", "decode"):
        raise ValueError(f"Unsupported role '{role}' (expected 'prefill' or 'decode')")

    disagg = config["disaggregation"]
    allowed_protocols = list(disagg.get("allowed_protocols", ["sdma", "device_rdma"]))
    if transfer_protocol not in allowed_protocols:
        raise ValueError(
            f"ASCEND_MF_TRANSFER_PROTOCOL must be one of {allowed_protocols}, got '{transfer_protocol}'"
        )

    model = config["model"]
    spec_cfg = config.get("speculative", {})
    node_cfg = config["prefill_node"] if norm_role == "prefill" else config["decode_node"]

    store_url = str(disagg["ascend_mf_store_url"]).replace(
        "${PREFILL_NODE_IP}", prefill_node_ip
    )
    bs_port = int(
        bootstrap_port if bootstrap_port is not None else disagg.get("bootstrap_port", 18998)
    )
    port = int(port_override if port_override is not None else node_cfg["port"])

    # Merge common_envs + role-specific envs + MemFabric transfer envs
    envs: Dict[str, str] = {
        str(k): str(v) for k, v in config.get("common_envs", {}).items()
    }
    for k, v in node_cfg.get("envs", {}).items():
        envs[str(k)] = str(v)
    envs["ASCEND_MF_STORE_URL"] = store_url
    envs["ASCEND_MF_TRANSFER_PROTOCOL"] = transfer_protocol
    if norm_role == "decode" and not node_cfg.get("static_kernel_compile", False):
        envs["SGLANG_NPU_ENABLE_STATIC_KERNEL"] = "0"

    cmd: List[str] = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        model_path,
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
        "--device",
        "npu",
        "--tp-size",
        str(node_cfg["tp_size"]),
        "--attn-dp-size",
        str(node_cfg["attn_dp_size"]),
        "--attention-backend",
        str(model["attention_backend"]),
        "--quantization",
        str(model["quantization"]),
        "--page-size",
        str(model["page_size"]),
        "--kv-cache-dtype",
        str(model["kv_cache_dtype"]),
        "--watchdog-timeout",
        str(model.get("watchdog_timeout", 9000)),
        "--disaggregation-mode",
        norm_role,
        "--disaggregation-transfer-backend",
        str(disagg["transfer_backend"]),
        "--disaggregation-bootstrap-port",
        str(bs_port),
        "--moe-a2a-backend",
        str(node_cfg["moe_a2a_backend"]),
        "--deepep-mode",
        str(node_cfg["deepep_mode"]),
        "--mem-fraction-static",
        str(node_cfg["mem_fraction_static"]),
        "--trust-remote-code",
    ]
    if model.get("enable_dp_lm_head", True):
        cmd.append("--enable-dp-lm-head")
    if model.get("json_model_override_args"):
        cmd.extend(["--json-model-override-args", str(model["json_model_override_args"])])

    if norm_role == "prefill":
        if node_cfg.get("enable_prefill_cp"):
            cmd.append("--enable-prefill-cp")
        if node_cfg.get("cp_strategy"):
            cmd.extend(["--cp-strategy", str(node_cfg["cp_strategy"])])
        if node_cfg.get("disable_decode_cuda_graph"):
            cmd.append("--disable-decode-cuda-graph")
        if node_cfg.get("disable_prefill_cuda_graph"):
            cmd.append("--disable-prefill-cuda-graph")
    else:
        if node_cfg.get("disable_radix_cache"):
            cmd.append("--disable-radix-cache")
        bs_list = node_cfg.get("cuda_graph_bs_decode", [1])
        if bs_list:
            cmd.append("--cuda-graph-bs-decode")
            cmd.extend(str(b) for b in bs_list)

    spec_on = (
        enable_dspark_spec
        if enable_dspark_spec is not None
        else bool(spec_cfg.get("enabled", False))
    )
    if spec_on:
        cmd.extend(
            [
                "--speculative-algorithm",
                str(spec_cfg.get("algorithm", "DSPARK")),
                "--speculative-draft-model-path",
                draft_model_path or model_path,
                "--speculative-draft-model-quantization",
                str(spec_cfg.get("draft_model_quantization", "modelslim")),
                "--speculative-draft-attention-backend",
                str(spec_cfg.get("draft_attention_backend", "ascend")),
                "--speculative-num-draft-tokens",
                str(spec_cfg.get("num_draft_tokens", 6)),
                "--speculative-dspark-block-size",
                str(spec_cfg.get("dspark_block_size", 5)),
            ]
        )

    return {
        "role": norm_role,
        "envs": envs,
        "cmd": cmd,
    }


def render_shell_snippet(plan: Mapping[str, Any]) -> str:
    lines: List[str] = []
    for k, v in plan["envs"].items():
        lines.append(f"export {k}={shlex.quote(str(v))}")
    quoted_cmd = " ".join(shlex.quote(str(a)) for a in plan["cmd"])
    lines.append(f"CMD=({quoted_cmd})")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render 1P1D prefill/decode launch env & command from 1p1d_a3_ascend_disagg.yaml."
    )
    parser.add_argument("--yaml", required=True, type=str)
    parser.add_argument("--role", required=True, choices=("prefill", "decode"))
    parser.add_argument("--model-path", required=True, type=str)
    parser.add_argument("--prefill-node-ip", default="127.0.0.1", type=str)
    parser.add_argument("--transfer-protocol", default="sdma", type=str)
    parser.add_argument("--bootstrap-port", default=None, type=int)
    parser.add_argument("--port", default=None, type=int)
    parser.add_argument("--draft-model-path", default=None, type=str)
    parser.add_argument("--format", choices=("shell", "json"), default="shell")
    args = parser.parse_args(argv)

    cfg = load_1p1d_yaml(args.yaml)
    plan = build_1p1d_plan(
        cfg,
        role=args.role,
        model_path=args.model_path,
        prefill_node_ip=args.prefill_node_ip,
        transfer_protocol=args.transfer_protocol,
        bootstrap_port=args.bootstrap_port,
        port_override=args.port,
        draft_model_path=args.draft_model_path,
    )
    if args.format == "json":
        print(json.dumps(plan, indent=2))
    else:
        print(render_shell_snippet(plan), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
