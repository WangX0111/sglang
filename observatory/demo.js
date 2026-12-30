function demoSnapshot(tr) {
  const runs = [
    ["Qwen3-235B-A22B", "A3 × 8", "BF16", 18320, 820, 1, 24],
    ["DeepSeek-V3.2", "A3 × 16", "W8A8", 21580, 1050, 1.16, 25],
    ["GLM-4.7", "A5 × 8", "BF16", 24760, 1170, 0.78, 14],
  ];
  const stages = tr(
    [
      "环境准备",
      "模型分析",
      "模型适配",
      "基线建立",
      "瓶颈诊断",
      "特性优化",
      "深度优化",
      "最终验收",
    ],
    [
      "Setup",
      "Analysis",
      "Adaptation",
      "Baseline",
      "Diagnosis",
      "Features",
      "Tuning",
      "Validation",
    ],
  );
  const desc = tr(
    [
      "检查容器、权重与依赖版本",
      "核对模型结构、精度与可用算子",
      "加载完整权重并验证首次真实回答",
      "建立 Prefill 与 Decode 独立基线",
      "分析计算、通信和调度耗时",
      "验证特性启用情况，按相同负载复测",
      "优化关键路径，搜索满足延迟约束的吞吐上限",
      "检查 G1–G4 和最终交付配置",
    ],
    [
      "Check the container, model weights and dependency versions.",
      "Review the architecture, precision and available operators.",
      "Load all weights and verify the first response.",
      "Establish separate prefill and decode baselines.",
      "Measure time spent on compute, communication and scheduling.",
      "Verify that each feature is active and retest at the same load.",
      "Optimize the critical path and find the highest throughput within the latency limit.",
      "Verify G1\u2013G4 and the final launch settings.",
    ],
  );
  const names = tr(
    [
      "建立性能基线",
      "调整张量并行策略",
      "优化 KV Cache 布局",
      "调整分块大小",
      "切换 Attention 后端",
      "启用图回放",
      "扩大捕获范围",
      "优化调度批次",
      "调整预填充分块",
      "开启推测解码",
      "调整草稿长度",
      "启用多流执行",
      "重叠通信与计算",
      "优化专家并行",
      "调整路由分组",
      "优化 AllReduce",
      "融合归一化算子",
      "合并访存操作",
      "优化 MoE 路由",
      "调整缓存分配",
      "融合旋转位置编码",
      "减少主机同步",
      "优化算子分发",
      "融合专家计算",
      "优化通信流水线",
    ],
    [
      "Establish the baseline",
      "Tune tensor parallelism",
      "Optimize the KV cache layout",
      "Adjust chunk size",
      "Switch attention backends",
      "Enable graph replay",
      "Expand graph capture coverage",
      "Tune scheduler batches",
      "Tune prefill chunk size",
      "Enable speculative decoding",
      "Adjust draft length",
      "Enable multiple streams",
      "Overlap communication and compute",
      "Tune expert parallelism",
      "Adjust routing groups",
      "Optimize AllReduce",
      "Fuse normalization operators",
      "Coalesce memory accesses",
      "Optimize MoE routing",
      "Tune cache allocation",
      "Fuse rotary position embeddings",
      "Reduce host synchronization",
      "Optimize operator dispatch",
      "Fuse expert computation",
      "Pipeline communication",
    ],
  );
  const gains = [
    0, 0.09, 0.13, -0.04, 0.24, 0.33, -0.06, 0.32, 0.42, 0.48, -0.03, 0.51,
    0.61, 0.67, -0.05, 0.75, 0.64, 0.71, 0.86, -0.02, 0.77, 0.93, 0.82, 0.99,
    1.14,
  ];

  const examples = runs.map(
    ([name, hardware, dtype, p, d, factor, count], index) => {
      const events = [];
      const emit = (stage, title, agent, detail, measurement = {}) =>
        events.push({
          stage,
          title,
          agent,
          detail,
          elapsed: events.length * 320,
          ...measurement,
        });
      for (let i = 0; i < 3; i++)
        emit(
          i,
          stages[i],
          ["Environment", "Architecture", "Service"][i],
          desc[i],
        );
      emit(3, names[0], "Benchmark", desc[3], {
        decision: "baseline",
        values: { prefill: p, decode: d },
      });
      emit(4, stages[4], "Profiler", desc[4]);
      let rates = [p, d];
      for (let j = 1; j <= Math.min(count, 24); j++) {
        const k = [1, 4, 7, 8, 11, 16, 17, 20, 22].includes(j) ? 0 : 1;
        const accepted = gains[j] > 0;
        const value = Math.round(
          accepted
            ? [p, d][k] * (1 + gains[j] * factor)
            : rates[k] * (1 + gains[j]),
        );
        if (accepted) rates[k] = value;
        emit(
          j < 16 ? 5 : 6,
          names[j],
          k ? "Decode" : "Prefill",
          accepted
            ? tr("同负载对照测试通过。", "Matched-load comparison passed.")
            : tr(
                "吞吐下降，保留之前的配置。",
                "Throughput dropped. Retained the previous configuration.",
              ),
          {
            decision: accepted ? "accepted" : "rejected",
            values: { [k ? "decode" : "prefill"]: value },
          },
        );
      }
      if (count === 25) emit(7, stages[7], "Verifier", desc[7]);
      return {
        id: `npu-${index + 1}`,
        name,
        context: `SGLang · Ascend ${hardware} · ${dtype}`,
        status: count === 25 ? "completed" : "running",
        stages,
        metrics: [
          { key: "prefill", label: "Prefill", unit: "tok/s", goal: "max" },
          { key: "decode", label: "Decode", unit: "tok/s", goal: "max" },
        ],
        events,
      };
    },
  );
  const build = {
    id: "build-42",
    name: tr("构建流水线", "Build pipeline"),
    context: "Linux · LLVM · 32 vCPU",
    status: "completed",
    stages: tr(
      ["基线", "缓存", "并行", "验证"],
      ["Baseline", "Caching", "Parallelism", "Verification"],
    ),
    metrics: [
      {
        key: "duration",
        label: tr("构建时间", "Build time"),
        unit: "s",
        goal: "min",
      },
      {
        key: "hits",
        label: tr("缓存命中率", "Cache hits"),
        unit: "%",
        goal: "max",
      },
    ],
    events: [
      [0, "baseline", tr("冷启动基线", "Initial build"), 900, 40],
      [1, "accepted", tr("缓存依赖", "Cache dependencies"), 770, 53],
      [1, "accepted", tr("复用编译产物", "Reuse compilation outputs"), 620, 69],
      [1, "rejected", tr("扩大缓存范围", "Expand cache scope"), 680, 70],
      [2, "accepted", tr("并行链接", "Parallel linking"), 541, 69],
      [2, "accepted", tr("拆分测试任务", "Shard tests"), 450, 72],
      [
        3,
        "accepted",
        tr("验证可复现构建", "Verify reproducible build"),
        448,
        72,
      ],
    ].map(([stage, decision, title, duration, hits], i) => ({
      stage,
      decision,
      title,
      elapsed: i * 960,
      agent: stage === 3 ? "Verifier" : "Builder",
      values: { duration, hits },
    })),
  };
  return { version: 1, simulated: true, runs: [build, ...examples] };
}
