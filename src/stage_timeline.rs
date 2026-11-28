//! Static SMEM stage-liveness timeline and multi-stage `cp.async` ring race verifier
//! (`--stage-report` and `smem-stage-race`).
//!
//! Models prologue `cp.async.commit_group` depth, per-loop `CP_ASYNC -> COMMIT -> WAIT(N) -> BAR -> CONSUME`
//! FIFO group lifecycles, and named vs full-CTA barrier coverage across loop iterations to print a readable
//! stage-liveness timeline and catch ring-synchronization bugs before touching hardware.

use std::collections::{BTreeSet, VecDeque};

use crate::ir::{Instruction, KernelIr, NaturalLoop, StateSpace};
use crate::report::json_escape;
use crate::rules::pipeline::is_mbarrier_spin_loop;
use crate::rules::{ArchContext, Finding, Rule, Severity};

#[derive(Debug, Clone)]
pub struct TimelineEvent {
  pub line: usize,
  pub kind: String,
  pub detail: String,
  pub in_flight_after: usize,
}

#[derive(Debug, Clone)]
pub struct StageHazard {
  pub severity: Severity,
  pub kind: String,
  pub line: usize,
  pub loop_depth: u32,
  pub instruction: String,
  pub detail: String,
  pub fix: String,
}

#[derive(Debug, Clone)]
pub struct LoopStageTimeline {
  pub header_label: String,
  pub header_line: usize,
  pub depth: u32,
  pub prologue_in_flight: usize,
  pub max_in_flight: usize,
  pub commits_per_iter: usize,
  pub waits_per_iter: usize,
  pub min_wait_group: Option<usize>,
  pub cta_bars_per_iter: usize,
  pub named_bars_per_iter: usize,
  pub events: Vec<TimelineEvent>,
}

#[derive(Debug, Clone, Default)]
pub struct StageTimelineReport {
  pub kernel: String,
  pub threads_per_cta: u32,
  pub loops: Vec<LoopStageTimeline>,
  pub hazards: Vec<StageHazard>,
}

fn is_commit_group(i: &Instruction<'_>) -> bool {
  i.opcode == "cp" && i.has_mod("async") && !i.has_mod("bulk") && i.has_mod("commit_group")
}

fn wait_group_n(i: &Instruction<'_>) -> Option<usize> {
  if i.opcode != "cp" || !i.has_mod("async") || i.has_mod("bulk") {
    return None;
  }
  if i.has_mod("wait_all") {
    return Some(0);
  }
  if i.has_mod("wait_group") {
    return i.operands.first().and_then(|o| o.as_i64()).and_then(|n| usize::try_from(n).ok());
  }
  None
}

fn classify_barrier(i: &Instruction<'_>, cta_threads: u32) -> Option<(String, bool)> {
  if !matches!(i.opcode, "bar" | "barrier") || !i.has_mod("sync") || i.has_exact_mod("warp") {
    return None;
  }
  let id_str = i.operands.first().map_or_else(
    || "0".to_string(),
    |o| {
      let mut s = String::new();
      o.format(&mut s);
      s
    },
  );
  if i.operands.len() <= 1 {
    return Some((format!("bar.sync({id_str})"), true));
  }
  let cnt = i.operands.get(1).and_then(|o| o.as_i64());
  let full_cta = cnt.is_some_and(|c| c == i64::from(cta_threads));
  let label = match cnt {
    Some(c) => format!("bar.sync({id_str},{c})"),
    None => format!("bar.sync({id_str},dyn)"),
  };
  Some((label, full_cta))
}

fn blocks_reaching_header_outside(
  kernel: &KernelIr<'_>,
  loop_body: &BTreeSet<usize>,
  header: usize,
) -> BTreeSet<usize> {
  let mut visited = BTreeSet::new();
  let mut q = VecDeque::new();
  for &p in &kernel.blocks[header].preds {
    if !loop_body.contains(&p) && visited.insert(p) {
      q.push_back(p);
    }
  }
  while let Some(u) = q.pop_front() {
    for &p in &kernel.blocks[u].preds {
      if !loop_body.contains(&p) && visited.insert(p) {
        q.push_back(p);
      }
    }
  }
  visited
}

/// Conservatively compute the maximum number of committed `cp.async` groups that can be in flight
/// when entering `lp.header` from outside `lp.body` (handles both straight-line prologues and
/// prologue prefetch loops).
fn estimate_prologue_in_flight(kernel: &KernelIr<'_>, lp: &NaturalLoop) -> (usize, bool) {
  let pre_blocks = blocks_reaching_header_outside(kernel, &lp.body, lp.header);
  if pre_blocks.is_empty() {
    return (0, false);
  }
  let mut order: Vec<usize> = kernel
    .rpo
    .iter()
    .copied()
    .filter(|b| pre_blocks.contains(b))
    .collect();
  if order.is_empty() {
    order.extend(pre_blocks.iter().copied());
  }

  // Track max in-flight committed groups leaving each prologue block in RPO order.
  let mut out_in_flight = vec![0usize; kernel.blocks.len()];
  let mut has_prologue_loop_commit = false;
  for &bid in &order {
    let mut cur = kernel.blocks[bid]
      .preds
      .iter()
      .filter(|p| pre_blocks.contains(p))
      .map(|&p| out_in_flight[p])
      .max()
      .unwrap_or(0);
    let in_pre_loop = kernel.blocks[bid].loop_depth > lp.depth.saturating_sub(1);
    for idx in kernel.blocks[bid].inst_range.clone() {
      let inst = &kernel.instructions[idx];
      if is_commit_group(inst) {
        cur = cur.saturating_add(1);
        if in_pre_loop {
          has_prologue_loop_commit = true;
        }
      } else if let Some(n) = wait_group_n(inst) {
        cur = cur.min(n);
      }
    }
    out_in_flight[bid] = cur;
  }

  let entering = kernel.blocks[lp.header]
    .preds
    .iter()
    .filter(|p| pre_blocks.contains(p))
    .map(|&p| out_in_flight[p])
    .max()
    .unwrap_or(0);
  (entering, has_prologue_loop_commit)
}

/// Analyze all `cp.async` loops in `kernel`, producing per-loop stage-liveness timelines and race hazards.
pub fn analyze_stage_timeline(kernel: &KernelIr<'_>) -> StageTimelineReport {
  let cta_threads = kernel.directives.threads_per_cta().unwrap_or(256);
  let mut rep = StageTimelineReport {
    kernel: kernel.name.to_string(),
    threads_per_cta: cta_threads,
    loops: Vec::new(),
    hazards: Vec::new(),
  };
  let is_full_kernel = kernel
    .instructions
    .iter()
    .any(|i| i.opcode == "ld" && i.state_space == StateSpace::Param);
  if !kernel.caps.has_cp_async || kernel.loops.is_empty() {
    return rep;
  }

  for lp in &kernel.loops {
    if is_mbarrier_spin_loop(kernel, lp) {
      continue;
    }
    // Check whether this loop directly owns `cp.async` ops (at `lp.depth`).
    let loop_blocks: Vec<usize> = kernel
      .rpo
      .iter()
      .copied()
      .filter(|b| lp.body.contains(b) && kernel.blocks[*b].loop_depth == lp.depth)
      .collect();
    let has_own_cp = loop_blocks.iter().any(|&bid| {
      kernel.instructions[kernel.blocks[bid].inst_range.clone()]
        .iter()
        .any(Instruction::is_cp_async)
    });
    if !has_own_cp {
      continue;
    }
    let has_smem_read = loop_blocks.iter().any(|&bid| {
      kernel.instructions[kernel.blocks[bid].inst_range.clone()]
        .iter()
        .any(|i| i.opcode == "ldmatrix" || (i.opcode == "ld" && i.state_space == StateSpace::Shared))
    });

    let hdr_blk = &kernel.blocks[lp.header];
    let header_label = hdr_blk.label.unwrap_or("<loop>").to_string();
    let header_line = hdr_blk
      .inst_range
      .clone()
      .next()
      .map_or(kernel.line, |i| kernel.instructions[i].line);

    let (prologue_in_flight, has_prologue_loop) = estimate_prologue_in_flight(kernel, lp);
    let mut in_flight = prologue_in_flight;
    let mut max_in_flight = prologue_in_flight;
    let mut commits_per_iter = 0usize;
    let mut waits_per_iter = 0usize;
    let mut min_wait_group: Option<usize> = None;
    let mut cta_bars_per_iter = 0usize;
    let mut named_bars_per_iter = 0usize;
    let mut events: Vec<TimelineEvent> = Vec::new();

    if prologue_in_flight > 0 {
      events.push(TimelineEvent {
        line: header_line,
        kind: "PROLOGUE".into(),
        detail: format!("+{prologue_in_flight} committed"),
        in_flight_after: prologue_in_flight,
      });
    }

    let mut uncommitted_cp_inst: Option<&Instruction<'_>> = None;
    let mut cp_batch_count = 0usize;
    let mut cp_batch_line = 0usize;
    let mut read_batch_count = 0usize;
    let mut read_batch_line = 0usize;
    let mut read_batch_kind = "";
    let mut waiting_for_bar_since_wait: Option<&Instruction<'_>> = None;
    let mut reported_wait_noop = false;
    let mut reported_uncommitted = false;

    let flush_cp = |events: &mut Vec<TimelineEvent>, cnt: &mut usize, line: usize, live: usize| {
      if *cnt > 0 {
        events.push(TimelineEvent {
          line,
          kind: "CP_ASYNC".into(),
          detail: format!("x{}", *cnt),
          in_flight_after: live,
        });
        *cnt = 0;
      }
    };
    let flush_read =
      |events: &mut Vec<TimelineEvent>, cnt: &mut usize, line: usize, kind: &str, live: usize| {
        if *cnt > 0 {
          events.push(TimelineEvent {
            line,
            kind: "CONSUME".into(),
            detail: format!("{kind} x{}", *cnt),
            in_flight_after: live,
          });
          *cnt = 0;
        }
      };

    // Walk blocks in RPO order inside the loop to build the ordered stage timeline and check invariants.
    // Note: if the loop has internal conditional branches around commits/waits, `in_flight` tracks
    // the upper bound so we never false-reject conditional prefetch paths.
    let has_internal_branch = loop_blocks.len() > 1;
    for &bid in &loop_blocks {
      for idx in kernel.blocks[bid].inst_range.clone() {
        let inst = &kernel.instructions[idx];
        if inst.is_cp_async() {
          flush_read(&mut events, &mut read_batch_count, read_batch_line, read_batch_kind, in_flight);
          if cp_batch_count == 0 {
            cp_batch_line = inst.line;
          }
          cp_batch_count += 1;
          if uncommitted_cp_inst.is_none() {
            uncommitted_cp_inst = Some(inst);
          }
        } else if is_commit_group(inst) {
          flush_read(&mut events, &mut read_batch_count, read_batch_line, read_batch_kind, in_flight);
          flush_cp(&mut events, &mut cp_batch_count, cp_batch_line, in_flight);
          in_flight = in_flight.saturating_add(1);
          max_in_flight = max_in_flight.max(in_flight);
          commits_per_iter += 1;
          uncommitted_cp_inst = None;
          events.push(TimelineEvent {
            line: inst.line,
            kind: "COMMIT".into(),
            detail: format!("live={in_flight}"),
            in_flight_after: in_flight,
          });
        } else if let Some(n) = wait_group_n(inst) {
          flush_read(&mut events, &mut read_batch_count, read_batch_line, read_batch_kind, in_flight);
          flush_cp(&mut events, &mut cp_batch_count, cp_batch_line, in_flight);
          // Hazard 1: `cp.async` issued before `wait_group N` (N > 0) without a `commit_group`!
          if let Some(ucp) = uncommitted_cp_inst {
            if n > 0 && !reported_uncommitted && !has_internal_branch {
              reported_uncommitted = true;
              rep.hazards.push(StageHazard {
                severity: Severity::Reject,
                kind: "uncommitted-cp-async".into(),
                line: inst.line,
                loop_depth: lp.depth,
                instruction: inst.format_short(),
                detail: format!(
                  "cp.async at line {} is followed by `cp.async.wait_group {n}` with no intervening `cp.async.commit_group`, so the new async batch is NOT tracked in the group FIFO.",
                  ucp.line
                ),
                fix: "Emit `cp.async.commit_group;` immediately after each stage's `cp.async` batch before `wait_group`.".into(),
              });
            }
          }
          // Hazard 2: `wait_group N` (N >= 1) when total committed in-flight groups <= N (no-op wait!)
          // inside a loop that consumes SMEM and either has an explicit prologue or waits before any loop commit.
          if n >= 1
            && has_smem_read
            && !has_prologue_loop
            && !has_internal_branch
            && (prologue_in_flight > 0 || commits_per_iter == 0)
            && in_flight <= n
            && !reported_wait_noop
          {
            reported_wait_noop = true;
            rep.hazards.push(StageHazard {
              severity: Severity::Reject,
              kind: "wait-group-exceeds-ring".into(),
              line: inst.line,
              loop_depth: lp.depth,
              instruction: inst.format_short(),
              detail: format!(
                "`cp.async.wait_group {n}` executes with only {in_flight} committed group(s) in flight (prologue={prologue_in_flight}), making the wait a NO-OP and risking an immediate SMEM RAW race."
              ),
              fix: format!(
                "Prefetch at least {} stage(s) in the prologue (or lower `wait_group` to < {in_flight}) so `wait_group {n}` actually retires the oldest stage.",
                n + 1
              ),
            });
          }
          let retired = in_flight.saturating_sub(n);
          in_flight = in_flight.min(n);
          waits_per_iter += 1;
          min_wait_group = Some(min_wait_group.map_or(n, |m| m.min(n)));
          waiting_for_bar_since_wait = Some(inst);
          events.push(TimelineEvent {
            line: inst.line,
            kind: format!("WAIT({n})"),
            detail: format!("retire {retired}, live={in_flight}"),
            in_flight_after: in_flight,
          });
        } else if let Some((bar_lbl, is_full_cta)) = classify_barrier(inst, cta_threads) {
          flush_read(&mut events, &mut read_batch_count, read_batch_line, read_batch_kind, in_flight);
          flush_cp(&mut events, &mut cp_batch_count, cp_batch_line, in_flight);
          if is_full_cta {
            cta_bars_per_iter += 1;
            waiting_for_bar_since_wait = None;
          } else {
            named_bars_per_iter += 1;
          }
          events.push(TimelineEvent {
            line: inst.line,
            kind: if is_full_cta { "CTA_BAR".into() } else { "NAMED_BAR".into() },
            detail: bar_lbl,
            in_flight_after: in_flight,
          });
        } else if inst.opcode == "mbarrier" && (inst.has_mod("try_wait") || inst.has_mod("test_wait")) {
          flush_read(&mut events, &mut read_batch_count, read_batch_line, read_batch_kind, in_flight);
          flush_cp(&mut events, &mut cp_batch_count, cp_batch_line, in_flight);
          waiting_for_bar_since_wait = None;
          events.push(TimelineEvent {
            line: inst.line,
            kind: "MBAR_WAIT".into(),
            detail: "mbarrier".into(),
            in_flight_after: in_flight,
          });
        } else if inst.opcode == "ldmatrix"
          || (inst.opcode == "ld" && inst.state_space == StateSpace::Shared)
        {
          flush_cp(&mut events, &mut cp_batch_count, cp_batch_line, in_flight);
          if let Some(w_inst) = waiting_for_bar_since_wait.take() {
            if is_full_kernel && cta_threads > 32 && !has_internal_branch {
              rep.hazards.push(StageHazard {
                severity: Severity::Warn,
                kind: "missing-bar-after-cp-wait".into(),
                line: inst.line,
                loop_depth: lp.depth,
                instruction: inst.format_short(),
                detail: format!(
                  "Shared-memory consumer read at line {} follows `{}` (line {}) on a {}-thread CTA with no intervening full-CTA `bar.sync` (unsafe unless every warp reads only its own private cp.async bytes).",
                  inst.line,
                  w_inst.format_short(),
                  w_inst.line,
                  cta_threads
                ),
                fix: "Insert `bar.sync 0;` after `cp.async.wait_group` before cross-warp SMEM reads.".into(),
              });
            }
          }
          let kind = if inst.opcode == "ldmatrix" { "ldmatrix" } else { "ld.shared" };
          if read_batch_count == 0 || read_batch_kind != kind {
            flush_read(&mut events, &mut read_batch_count, read_batch_line, read_batch_kind, in_flight);
            read_batch_line = inst.line;
            read_batch_kind = kind;
          }
          read_batch_count += 1;
        }
      }
    }

    flush_cp(&mut events, &mut cp_batch_count, cp_batch_line, in_flight);
    flush_read(&mut events, &mut read_batch_count, read_batch_line, read_batch_kind, in_flight);

    // Hazard 1b: `cp.async` left uncommitted at the loop backedge!
    if let Some(ucp) = uncommitted_cp_inst {
      if !reported_uncommitted && !has_internal_branch {
        rep.hazards.push(StageHazard {
          severity: Severity::Reject,
          kind: "uncommitted-cp-async".into(),
          line: ucp.line,
          loop_depth: lp.depth,
          instruction: ucp.format_short(),
          detail: format!(
            "Loop '{}' issues `cp.async` (line {}) that reaches the loop backedge without a matching `cp.async.commit_group`.",
            header_label, ucp.line
          ),
          fix: "Add `cp.async.commit_group;` after the loop's `cp.async` batch.".into(),
        });
      }
    }

    rep.loops.push(LoopStageTimeline {
      header_label,
      header_line,
      depth: lp.depth,
      prologue_in_flight,
      max_in_flight,
      commits_per_iter,
      waits_per_iter,
      min_wait_group,
      cta_bars_per_iter,
      named_bars_per_iter,
      events,
    });
  }

  rep
}

impl StageTimelineReport {
  pub fn format_pretty(&self) -> String {
    let mut out = format!(
      "stage-report [{}] threads={} | {} async loop(s) | {} hazard(s)\n",
      self.kernel,
      self.threads_per_cta,
      self.loops.len(),
      self.hazards.len()
    );
    for lp in &self.loops {
      let drain_tag = match lp.min_wait_group {
        Some(0) => "wait_group 0 (draining/ping-pong)".to_string(),
        Some(n) => format!("min_wait_group={n} (zero-drain ring)"),
        None => "no wait_group".to_string(),
      };
      out.push_str(&format!(
        "  loop {} (line {}, depth {}): prologue_in_flight={} | ring_depth={} | commits={} waits={} ({drain_tag}) | cta_bars={} named_bars={}\n",
        lp.header_label,
        lp.header_line,
        lp.depth,
        lp.prologue_in_flight,
        lp.max_in_flight,
        lp.commits_per_iter,
        lp.waits_per_iter,
        lp.cta_bars_per_iter,
        lp.named_bars_per_iter
      ));
      let steps: Vec<String> = lp
        .events
        .iter()
        .take(16)
        .map(|e| format!("{}({})", e.kind, e.detail))
        .collect();
      if !steps.is_empty() {
        let more = if lp.events.len() > 16 {
          format!(" ... (+{} more)", lp.events.len() - 16)
        } else {
          String::new()
        };
        out.push_str(&format!("    timeline: {}{more}\n", steps.join(" -> ")));
      }
    }
    for h in &self.hazards {
      out.push_str(&format!(
        "  {}[{}] L{}: {} ({})\n",
        h.severity.as_str().to_ascii_uppercase(),
        h.kind,
        h.line,
        h.detail,
        h.instruction
      ));
    }
    out
  }

  pub fn to_json(&self) -> String {
    let mut s = format!(
      "{{\"kernel\":{},\"threads_per_cta\":{},\"loops\":[",
      json_escape(&self.kernel),
      self.threads_per_cta
    );
    for (i, lp) in self.loops.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      let mwg = lp.min_wait_group.map_or_else(|| "null".into(), |v| v.to_string());
      s.push_str(&format!(
        "{{\"header_label\":{},\"header_line\":{},\"depth\":{},\"prologue_in_flight\":{},\"max_in_flight\":{},\"commits_per_iter\":{},\"waits_per_iter\":{},\"min_wait_group\":{mwg},\"cta_bars_per_iter\":{},\"named_bars_per_iter\":{},\"events\":[",
        json_escape(&lp.header_label),
        lp.header_line,
        lp.depth,
        lp.prologue_in_flight,
        lp.max_in_flight,
        lp.commits_per_iter,
        lp.waits_per_iter,
        lp.cta_bars_per_iter,
        lp.named_bars_per_iter
      ));
      for (j, e) in lp.events.iter().enumerate() {
        if j > 0 {
          s.push(',');
        }
        s.push_str(&format!(
          "{{\"line\":{},\"kind\":{},\"detail\":{},\"in_flight_after\":{}}}",
          e.line,
          json_escape(&e.kind),
          json_escape(&e.detail),
          e.in_flight_after
        ));
      }
      s.push_str("]}");
    }
    s.push_str("],\"hazards\":[");
    for (i, h) in self.hazards.iter().enumerate() {
      if i > 0 {
        s.push(',');
      }
      s.push_str(&format!(
        "{{\"severity\":{},\"kind\":{},\"line\":{},\"loop_depth\":{},\"instruction\":{},\"detail\":{},\"fix\":{}}}",
        json_escape(h.severity.as_str()),
        json_escape(&h.kind),
        h.line,
        h.loop_depth,
        json_escape(&h.instruction),
        json_escape(&h.detail),
        json_escape(&h.fix)
      ));
    }
    s.push_str("]}");
    s
  }
}

/// Built-in static SMEM async-stage ring race rule (`smem-stage-race`).
pub struct SmemStageRaceRule;

impl Rule for SmemStageRaceRule {
  fn id(&self) -> &str {
    "smem-stage-race"
  }
  fn summary(&self) -> &str {
    "Rejects uncommitted cp.async batches or no-op wait_group N exceeding in-flight ring stages; warns on missing bar.sync after wait"
  }
  fn default_severity(&self) -> Severity {
    Severity::Reject
  }
  fn min_sm(&self) -> u32 {
    80
  }
  fn is_memory_or_pipeline(&self) -> bool {
    true
  }

  fn check(&self, kernel: &KernelIr<'_>, _ctx: &ArchContext) -> Vec<Finding> {
    if !kernel.caps.has_cp_async || kernel.loops.is_empty() {
      return Vec::new();
    }
    let rep = analyze_stage_timeline(kernel);
    if rep.hazards.is_empty() {
      return Vec::new();
    }
    let worst = if rep.hazards.iter().any(|h| h.severity == Severity::Reject) {
      Severity::Reject
    } else {
      Severity::Warn
    };
    let first = rep
      .hazards
      .iter()
      .find(|h| h.severity == worst)
      .unwrap_or(&rep.hazards[0]);
    vec![Finding {
      rule_id: self.id().into(),
      severity: worst,
      kernel: kernel.name.to_string(),
      line: first.line,
      loop_depth: first.loop_depth,
      instruction: first.instruction.clone(),
      count: rep.hazards.len(),
      why_slow: first.detail.clone(),
      mgpu_fix: first.fix.clone(),
    }]
  }
}
