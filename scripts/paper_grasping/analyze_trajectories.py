"""CPU-only trajectory diagnosis; never starts Isaac Sim or changes original records."""

import argparse
from datetime import datetime
from pathlib import Path
import _bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="Evaluation run containing trajectories/manifest.json")
    source.add_argument("--inspect_checkpoint", help="CPU-only nominal reset/clipping inspection of a P checkpoint")
    parser.add_argument("--output", help="New analysis output directory")
    parser.add_argument("--action_tolerance", type=float, default=1e-4)
    parser.add_argument("--motion_threshold", type=float, default=.001, help="Lateral object motion proxy in meters")
    parser.add_argument("--near_distance", type=float, default=.06, help="TCP proximity proxy in meters; not contact")
    parser.add_argument("--sensitivity", action="store_true", help="P-only CPU Actor sensitivity to finger feedback")
    parser.add_argument("--compare_run", help="Complete paired evaluation, e.g. policy vs fixed sequence")
    parser.add_argument("--no_plots", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("threads must be positive")
    import torch
    torch.set_num_threads(args.threads)
    analysis = _bootstrap.offline_module("trajectory_analysis")
    if args.inspect_checkpoint:
        report = analysis.inspect_nominal_reset(args.inspect_checkpoint)
        output = Path(args.output) if args.output else Path(args.inspect_checkpoint).resolve().parent.parent / "diagnostics" / (
            "nominal_reset_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
        if output.exists():
            raise ValueError("Inspection output already exists")
        _bootstrap.offline_module("artifacts").write_json(output, report)
        print(f"[PAPER] 名义初态均值动作={report['raw_mean_actions']}")
        print(f"[PAPER] 裁剪后命令={report['normalized_commands']} 饱和通道={report['saturated_channels']}")
        print("[PAPER] 这是按配置构造的名义初态，不是实际仿真帧；实际情况请用--record_trajectories记录。")
        print(f"[PAPER] Inspection output: {output}")
        return
    output = Path(args.output) if args.output else Path(args.run) / ("trajectory_analysis_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    report = analysis.analyze_recording(args.run, output, action_tolerance=args.action_tolerance,
        motion_threshold=args.motion_threshold, near_distance=args.near_distance,
        sensitivity=args.sensitivity, compare_run=args.compare_run, plots=not args.no_plots)
    print(f"[PAPER] trajectories={report['trials']} frames={report['frames']} successes={report['successes']}")
    print(f"[PAPER] 全部试验共有前缀={report['shared_prefix_steps']}步；"
          f"相同原始动作前缀={report['identical_requested_action_prefix_steps']}步；"
          f"相同裁剪后命令前缀={report['identical_executed_command_prefix_steps']}步 "
          f"(最大通道跨度容限={args.action_tolerance})")
    print(f"[PAPER] 初始本体输入最大跨度={report['initial_proprio_max_span']:.6g}；"
          f"各动作通道饱和比例={report['saturation_fraction_by_channel_frame_weighted']}")
    if report['identical_executed_command_prefix_steps'] > report['identical_requested_action_prefix_steps']:
        print("[PAPER] 记录支持：裁剪将部分原始动作差异压成了相同控制命令；请结合TCP/关节轨迹判断影响。")
    if "finger_sensitivity" in report:
        result = report["finger_sensitivity"]
        print(f"[PAPER] 去除同一时刻指关节输入差异后的命令RMS变化="
              f"{result['normalized_executed_command_rms_change']:.6g}；这是离线敏感性，不是成功率消融。")
    if "paired_comparison" in report:
        print(f"[PAPER] 配对比较={report['paired_comparison']}")
    print("[PAPER] 相似轨迹不能单独证明开环；物体横向运动/接近距离不是实际接触测量。")
    print(f"[PAPER] Analysis output: {output.resolve()}")


if __name__ == "__main__":
    main()
