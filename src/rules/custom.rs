use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{DataType, GpuGen, Instruction, KernelIr, StateSpace};
use crate::rules::{ArchContext, Finding, Profile, Rule, RuleTier, Severity};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuleMode {
  Forbid,
  Require,
}

#[derive(Debug, Clone)]
pub struct CustomRuleSpec {
  pub id: String,
  pub summary: String,
  pub severity: Severity,
  pub tier: RuleTier,
  pub memory_or_pipeline: bool,
  pub mode: RuleMode,
  pub min_sm: Option<u32>,
  pub max_sm: Option<u32>,
  pub gens: Vec<GpuGen>,
  pub require_accelerated: Option<bool>,
  pub opcodes: Vec<String>,
  pub mods_all: Vec<String>,
  pub mods_any: Vec<String>,
  pub mods_none: Vec<String>,
  pub state_space: Option<StateSpace>,
  pub dtypes: Vec<DataType>,
  pub min_bits: Option<u32>,
  pub max_bits: Option<u32>,
  pub min_loop_depth: Option<u32>,
  pub max_loop_depth: Option<u32>,
  pub operand_contains: Option<String>,
  pub require_tensor_core: Option<bool>,
  pub require_tma: Option<bool>,
  pub min_live_regs: Option<u32>,
  pub min_threads: Option<u32>,
  pub min_count: usize,
  pub why: String,
  pub fix: String,
}

#[derive(Debug, Clone, Default)]
pub struct RuleFileOverrides {
  pub profile: Option<Profile>,
  pub allow: BTreeSet<String>,
  pub enable: BTreeSet<String>,
  pub severity_overrides: BTreeMap<String, Severity>,
}

#[derive(Debug, Clone, Default)]
pub struct LoadedRuleFile {
  pub overrides: RuleFileOverrides,
  pub rules: Vec<CustomRuleSpec>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleSchemaError {
  pub line: usize,
  pub message: String,
}

impl std::fmt::Display for RuleSchemaError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "rule schema error at line {}: {}", self.line, self.message)
  }
}

impl std::error::Error for RuleSchemaError {}

impl CustomRuleSpec {
  fn has_inst_filters(&self) -> bool {
    !self.opcodes.is_empty()
      || !self.mods_all.is_empty()
      || !self.mods_any.is_empty()
      || !self.mods_none.is_empty()
      || self.state_space.is_some()
      || !self.dtypes.is_empty()
      || self.min_bits.is_some()
      || self.max_bits.is_some()
      || self.min_loop_depth.is_some()
      || self.max_loop_depth.is_some()
      || self.operand_contains.is_some()
  }

  fn has_kernel_filters(&self) -> bool {
    self.require_tensor_core.is_some()
      || self.require_tma.is_some()
      || self.min_live_regs.is_some()
      || self.min_threads.is_some()
  }

  fn matches_inst(&self, inst: &Instruction<'_>) -> bool {
    if !self.opcodes.is_empty() && !self.opcodes.iter().any(|op| op == inst.opcode) {
      return false;
    }
    if self.mods_all.iter().any(|m| !inst.has_mod(m)) {
      return false;
    }
    if !self.mods_any.is_empty() && !self.mods_any.iter().any(|m| inst.has_mod(m)) {
      return false;
    }
    if self.mods_none.iter().any(|m| inst.has_mod(m)) {
      return false;
    }
    if let Some(ss) = self.state_space {
      if inst.state_space != ss {
        return false;
      }
    }
    if !self.dtypes.is_empty() && !self.dtypes.iter().any(|&dt| inst.has_dtype(dt)) {
      return false;
    }
    if let Some(min_b) = self.min_bits {
      if inst.transfer_bits() < min_b {
        return false;
      }
    }
    if let Some(max_b) = self.max_bits {
      if inst.transfer_bits() > max_b {
        return false;
      }
    }
    if let Some(min_d) = self.min_loop_depth {
      if inst.loop_depth < min_d {
        return false;
      }
    }
    if let Some(max_d) = self.max_loop_depth {
      if inst.loop_depth > max_d {
        return false;
      }
    }
    if let Some(sub) = &self.operand_contains {
      if !inst.format_operands().contains(sub.as_str()) {
        return false;
      }
    }
    true
  }
}

impl Rule for CustomRuleSpec {
  fn id(&self) -> &str {
    &self.id
  }

  fn summary(&self) -> &str {
    &self.summary
  }

  fn default_severity(&self) -> Severity {
    self.severity
  }

  fn tier(&self) -> RuleTier {
    self.tier
  }

  fn min_sm(&self) -> u32 {
    self.effective_min_sm()
  }

  fn is_memory_or_pipeline(&self) -> bool {
    self.memory_or_pipeline
  }

  fn check(&self, kernel: &KernelIr<'_>, ctx: &ArchContext) -> Vec<Finding> {
    if let Some(min_sm) = self.min_sm {
      if ctx.arch.sm < min_sm {
        return Vec::new();
      }
    }
    if let Some(max_sm) = self.max_sm {
      if ctx.arch.sm > max_sm {
        return Vec::new();
      }
    }
    if !self.gens.is_empty() && !self.gens.contains(&ctx.arch.gen()) {
      return Vec::new();
    }
    if let Some(req_acc) = self.require_accelerated {
      if ctx.arch.is_accelerated() != req_acc {
        return Vec::new();
      }
    }
    if let Some(req_tc) = self.require_tensor_core {
      if kernel.caps.has_any_tensor_core() != req_tc {
        return Vec::new();
      }
    }
    if let Some(req_tma) = self.require_tma {
      if kernel.caps.has_tma != req_tma {
        return Vec::new();
      }
    }
    if let Some(min_live) = self.min_live_regs {
      if kernel.max_live_32bit_regs < min_live {
        return Vec::new();
      }
    }
    if let Some(min_thr) = self.min_threads {
      if kernel.directives.threads_per_cta().unwrap_or(0) < min_thr {
        return Vec::new();
      }
    }

    let kind_tag = if kernel.is_entry { ".entry" } else { ".func" };

    if !self.has_inst_filters() {
      if kernel.instructions.is_empty() {
        return Vec::new();
      }
      let mut details = Vec::new();
      if self.min_live_regs.is_some() {
        details.push(format!("live_regs={}", kernel.max_live_32bit_regs));
      }
      if self.min_threads.is_some() {
        details.push(format!("threads={}", kernel.directives.threads_per_cta().unwrap_or(0)));
      }
      if details.is_empty() {
        details.push(format!("live_regs={}", kernel.max_live_32bit_regs));
      }
      return match self.mode {
        RuleMode::Forbid => vec![Finding {
          rule_id: self.id.clone(),
          severity: self.severity,
          kernel: kernel.name.to_string(),
          line: kernel.line,
          loop_depth: 0,
          instruction: format!("{kind_tag} {} ({})", kernel.name, details.join(", ")),
          count: 1,
          why_slow: self.why.clone(),
          mgpu_fix: self.fix.clone(),
        }],
        RuleMode::Require => Vec::new(),
      };
    }

    let matches: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| self.matches_inst(i)).collect();
    let threshold = self.min_count.max(1);

    match self.mode {
      RuleMode::Forbid => {
        if matches.len() < threshold {
          return Vec::new();
        }
        let Some(&first) = matches.first() else {
          return Vec::new();
        };
        vec![Finding {
          rule_id: self.id.clone(),
          severity: self.severity,
          kernel: kernel.name.to_string(),
          line: first.line,
          loop_depth: first.loop_depth,
          instruction: first.format_short(),
          count: matches.len(),
          why_slow: self.why.clone(),
          mgpu_fix: self.fix.clone(),
        }]
      }
      RuleMode::Require => {
        if kernel.instructions.is_empty() || matches.len() >= threshold {
          return Vec::new();
        }
        vec![Finding {
          rule_id: self.id.clone(),
          severity: self.severity,
          kernel: kernel.name.to_string(),
          line: kernel.line,
          loop_depth: 0,
          instruction: format!(
            "{kind_tag} {} (matched {} < required {})",
            kernel.name,
            matches.len(),
            threshold
          ),
          count: 1,
          why_slow: self.why.clone(),
          mgpu_fix: self.fix.clone(),
        }]
      }
    }
  }
}

impl CustomRuleSpec {
  pub fn effective_min_sm(&self) -> u32 {
    if let Some(sm) = self.min_sm {
      return sm;
    }
    self
      .gens
      .iter()
      .map(|g| match g {
        GpuGen::Turing => 75,
        GpuGen::Ampere => 80,
        GpuGen::Ada => 89,
        GpuGen::Hopper => 90,
        GpuGen::BlackwellDc => 100,
        GpuGen::BlackwellConsumer => 120,
        GpuGen::Rubin => 130,
      })
      .min()
      .unwrap_or(0)
  }
}

#[derive(Debug, Clone)]
enum TomlValue {
  Scalar(String, bool), // (value, was_quoted)
  Array(Vec<String>),
}

impl TomlValue {
  fn into_scalar(self, line: usize, key: &str) -> Result<String, RuleSchemaError> {
    match self {
      TomlValue::Scalar(s, _) => Ok(s),
      TomlValue::Array(_) => Err(RuleSchemaError {
        line,
        message: format!("field '{key}' expects a single value, got an array"),
      }),
    }
  }

  fn into_unquoted_scalar(self, line: usize, key: &str) -> Result<String, RuleSchemaError> {
    match self {
      TomlValue::Scalar(s, false) => Ok(s),
      TomlValue::Scalar(s, true) => Err(RuleSchemaError {
        line,
        message: format!("field '{key}' expects an unquoted literal, got quoted string \"{s}\""),
      }),
      TomlValue::Array(_) => Err(RuleSchemaError {
        line,
        message: format!("field '{key}' expects a single value, got an array"),
      }),
    }
  }

  fn into_list(self, line: usize, key: &str, allow_empty: bool) -> Result<Vec<String>, RuleSchemaError> {
    let items: Vec<String> = match self {
      TomlValue::Array(v) => v.into_iter().map(|x| x.trim().to_string()).collect(),
      TomlValue::Scalar(s, _) => {
        if allow_empty && s.trim().is_empty() {
          Vec::new()
        } else {
          s.split(',').map(|x| x.trim().to_string()).collect()
        }
      }
    };
    if !allow_empty && items.is_empty() {
      return Err(RuleSchemaError {
        line,
        message: format!("field '{key}' must not be an empty array"),
      });
    }
    if items.iter().any(|x| x.is_empty()) {
      return Err(RuleSchemaError {
        line,
        message: format!("field '{key}' contains an empty item"),
      });
    }
    Ok(items)
  }

  fn into_non_empty_list(self, line: usize, key: &str) -> Result<Vec<String>, RuleSchemaError> {
    self.into_list(line, key, false)
  }
}

#[derive(Default)]
struct RawRule {
  start_line: usize,
  fields: BTreeMap<String, (usize, TomlValue)>,
}

/// Joins multi-line `[...]` array statements into logical lines, preserving starting line numbers.
fn collect_logical_lines(src: &str) -> Result<Vec<(usize, String)>, RuleSchemaError> {
  let src = src.strip_prefix('\u{FEFF}').unwrap_or(src);
  let mut out = Vec::new();
  let mut pending_line = 0usize;
  let mut buf = String::new();
  let mut bracket_depth = 0i32;

  for (idx, raw_line) in src.lines().enumerate() {
    let line_no = idx + 1;
    let stripped = strip_comment(raw_line).trim();
    if stripped.is_empty() {
      continue;
    }
    if bracket_depth == 0 {
      pending_line = line_no;
      buf.clear();
      buf.push_str(stripped);
    } else {
      buf.push(' ');
      buf.push_str(stripped);
    }
    if buf.contains('=') {
      bracket_depth += net_bracket_delta(stripped, line_no)?;
    }
    if bracket_depth <= 0 {
      bracket_depth = 0;
      out.push((pending_line, std::mem::take(&mut buf)));
    }
  }
  if bracket_depth > 0 {
    return Err(RuleSchemaError {
      line: pending_line,
      message: "unterminated array literal (missing ']')".into(),
    });
  }
  Ok(out)
}

fn net_bracket_delta(line: &str, line_no: usize) -> Result<i32, RuleSchemaError> {
  let mut delta = 0i32;
  let mut in_double = false;
  let mut in_single = false;
  let mut escape = false;
  for ch in line.chars() {
    if escape {
      escape = false;
      continue;
    }
    match ch {
      '\\' if in_double => escape = true,
      '"' if !in_single => in_double = !in_double,
      '\'' if !in_double => in_single = !in_single,
      '[' if !in_double && !in_single => delta += 1,
      ']' if !in_double && !in_single => delta -= 1,
      _ => {}
    }
  }
  if in_double {
    return Err(RuleSchemaError { line: line_no, message: "unterminated double-quoted string".into() });
  }
  if in_single {
    return Err(RuleSchemaError { line: line_no, message: "unterminated single-quoted string".into() });
  }
  Ok(delta)
}

/// Parses a zero-dependency TOML-subset rule file (`[config]` + `[[rule]]` tables).
pub fn parse_rule_file(src: &str) -> Result<LoadedRuleFile, RuleSchemaError> {
  enum Section {
    None,
    Config,
    Rule,
  }

  let mut section = Section::None;
  let mut overrides = RuleFileOverrides::default();
  let mut raw_rules: Vec<RawRule> = Vec::new();

  for (line_no, line) in collect_logical_lines(src)? {
    if let Some(inner) = line.strip_prefix("[[").and_then(|s| s.strip_suffix("]]")) {
      if inner.trim() == "rule" {
        section = Section::Rule;
        raw_rules.push(RawRule { start_line: line_no, fields: BTreeMap::new() });
        continue;
      }
      return Err(RuleSchemaError {
        line: line_no,
        message: format!("unknown section header '{line}' (expected [config] or [[rule]])"),
      });
    }
    if let Some(inner) = line.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
      if inner.trim() == "config" {
        section = Section::Config;
        continue;
      }
      return Err(RuleSchemaError {
        line: line_no,
        message: format!("unknown section header '{line}' (expected [config] or [[rule]])"),
      });
    }
    if line.starts_with('[') {
      return Err(RuleSchemaError {
        line: line_no,
        message: format!("unknown section header '{line}' (expected [config] or [[rule]])"),
      });
    }

    let Some((k, v)) = line.split_once('=') else {
      return Err(RuleSchemaError { line: line_no, message: format!("expected key = value, got '{line}'") });
    };
    let key = k.trim();
    let val = parse_toml_value(v.trim(), line_no)?;

    match section {
      Section::None => {
        return Err(RuleSchemaError {
          line: line_no,
          message: "key-value pair outside [config] or [[rule]] section".into(),
        });
      }
      Section::Config => match key {
        "profile" => {
          let s = val.into_scalar(line_no, key)?;
          overrides.profile = Some(Profile::parse(&s).ok_or_else(|| RuleSchemaError {
            line: line_no,
            message: format!("invalid profile '{s}' (expected default, scientific, memory, strict)"),
          })?);
        }
        "allow" => {
          for id in val.into_list(line_no, key, true)? {
            overrides.enable.remove(&id);
            overrides.allow.insert(id);
          }
        }
        "enable" => {
          for id in val.into_list(line_no, key, true)? {
            overrides.allow.remove(&id);
            overrides.enable.insert(id);
          }
        }
        "reject" => {
          for id in val.into_list(line_no, key, true)? {
            overrides.severity_overrides.insert(id, Severity::Reject);
          }
        }
        "warn" => {
          for id in val.into_list(line_no, key, true)? {
            overrides.severity_overrides.insert(id, Severity::Warn);
          }
        }
        other => {
          return Err(RuleSchemaError {
            line: line_no,
            message: format!("unknown [config] key '{other}'"),
          });
        }
      },
      Section::Rule => {
        if let Some(cur) = raw_rules.last_mut() {
          if cur.fields.contains_key(key) {
            return Err(RuleSchemaError {
              line: line_no,
              message: format!("duplicate key '{key}' inside [[rule]]"),
            });
          }
          cur.fields.insert(key.to_string(), (line_no, val));
        }
      }
    }
  }

  let mut rules = Vec::with_capacity(raw_rules.len());
  let mut seen_ids = BTreeSet::new();
  for raw in raw_rules {
    let start_line = raw.start_line;
    let built = build_custom_rule(raw)?;
    if !seen_ids.insert(built.id.clone()) {
      return Err(RuleSchemaError {
        line: start_line,
        message: format!("duplicate rule id '{}' in rule file", built.id),
      });
    }
    rules.push(built);
  }
  Ok(LoadedRuleFile { overrides, rules })
}

fn build_custom_rule(raw: RawRule) -> Result<CustomRuleSpec, RuleSchemaError> {
  const ALLOWED: &[&str] = &[
    "id",
    "summary",
    "severity",
    "tier",
    "memory_or_pipeline",
    "mode",
    "min_sm",
    "max_sm",
    "gen",
    "require_accelerated",
    "opcode",
    "mods_all",
    "mods_any",
    "mods_none",
    "state_space",
    "dtype",
    "min_bits",
    "max_bits",
    "min_loop_depth",
    "max_loop_depth",
    "operand_contains",
    "require_tensor_core",
    "require_tma",
    "min_live_regs",
    "min_threads",
    "min_count",
    "why",
    "fix",
  ];
  for (k, (l, _)) in &raw.fields {
    if !ALLOWED.contains(&k.as_str()) {
      return Err(RuleSchemaError { line: *l, message: format!("unknown [[rule]] key '{k}'") });
    }
  }

  let get_scalar = |k: &str| -> Result<Option<(usize, String)>, RuleSchemaError> {
    match raw.fields.get(k) {
      None => Ok(None),
      Some((l, v)) => Ok(Some((*l, v.clone().into_scalar(*l, k)?))),
    }
  };
  let req_non_empty = |k: &str| -> Result<String, RuleSchemaError> {
    match get_scalar(k)? {
      Some((_, s)) if !s.trim().is_empty() => Ok(s),
      Some((l, _)) => Err(RuleSchemaError { line: l, message: format!("field '{k}' must not be empty") }),
      None => Err(RuleSchemaError {
        line: raw.start_line,
        message: format!("[[rule]] missing required field '{k}'"),
      }),
    }
  };
  let get_list = |k: &str| -> Result<Option<(usize, Vec<String>)>, RuleSchemaError> {
    match raw.fields.get(k) {
      None => Ok(None),
      Some((l, v)) => Ok(Some((*l, v.clone().into_non_empty_list(*l, k)?))),
    }
  };

  let id_raw = req_non_empty("id")?;
  let id_line = raw.fields.get("id").map_or(raw.start_line, |(l, _)| *l);
  let id = id_raw.trim().to_string();
  if id.chars().any(|c| c.is_whitespace() || c == ',') {
    return Err(RuleSchemaError {
      line: id_line,
      message: format!("rule id '{id}' must not contain whitespace or commas"),
    });
  }
  let why = req_non_empty("why")?;
  let fix = get_scalar("fix")?
    .map_or_else(|| "Inspect PTX and adjust Mosaic GPU lowering.".into(), |(_, v)| v);
  let summary = get_scalar("summary")?.map_or_else(|| why.clone(), |(_, v)| v);

  let severity = match get_scalar("severity")? {
    None => Severity::Reject,
    Some((l, v)) => Severity::parse(&v).ok_or_else(|| RuleSchemaError {
      line: l,
      message: format!("invalid severity '{v}' (expected reject or warn)"),
    })?,
  };
  let tier = match get_scalar("tier")? {
    None => RuleTier::Core,
    Some((l, v)) => RuleTier::parse(&v).ok_or_else(|| RuleSchemaError {
      line: l,
      message: format!("invalid tier '{v}' (expected core, ml, or strict)"),
    })?,
  };
  let mode = match get_scalar("mode")? {
    None => RuleMode::Forbid,
    Some((l, v)) => match v.trim().to_ascii_lowercase().as_str() {
      "forbid" => RuleMode::Forbid,
      "require" => RuleMode::Require,
      _ => {
        return Err(RuleSchemaError {
          line: l,
          message: format!("invalid mode '{v}' (expected forbid or require)"),
        });
      }
    },
  };

  let parse_u32_opt = |k: &str| -> Result<Option<(usize, u32)>, RuleSchemaError> {
    match raw.fields.get(k) {
      None => Ok(None),
      Some((l, val)) => {
        let s = val.clone().into_unquoted_scalar(*l, k)?;
        s.parse::<u32>()
          .map(|v| Some((*l, v)))
          .map_err(|_| RuleSchemaError { line: *l, message: format!("expected integer for '{k}', got '{s}'") })
      }
    }
  };
  let parse_bool_opt = |k: &str| -> Result<Option<bool>, RuleSchemaError> {
    match raw.fields.get(k) {
      None => Ok(None),
      Some((l, val)) => {
        let s = val.clone().into_unquoted_scalar(*l, k)?;
        match s.as_str() {
          "true" => Ok(Some(true)),
          "false" => Ok(Some(false)),
          _ => Err(RuleSchemaError { line: *l, message: format!("expected true/false for '{k}', got '{s}'") }),
        }
      }
    }
  };

  let min_sm_opt = parse_u32_opt("min_sm")?;
  let max_sm_opt = parse_u32_opt("max_sm")?;
  if let (Some((_, lo)), Some((hi_l, hi))) = (min_sm_opt, max_sm_opt) {
    if lo > hi {
      return Err(RuleSchemaError {
        line: hi_l,
        message: format!("min_sm ({lo}) cannot exceed max_sm ({hi})"),
      });
    }
  }
  let min_bits_opt = parse_u32_opt("min_bits")?;
  let max_bits_opt = parse_u32_opt("max_bits")?;
  if let (Some((_, lo)), Some((hi_l, hi))) = (min_bits_opt, max_bits_opt) {
    if lo > hi {
      return Err(RuleSchemaError {
        line: hi_l,
        message: format!("min_bits ({lo}) cannot exceed max_bits ({hi})"),
      });
    }
  }
  let min_ld_opt = parse_u32_opt("min_loop_depth")?;
  let max_ld_opt = parse_u32_opt("max_loop_depth")?;
  if let (Some((_, lo)), Some((hi_l, hi))) = (min_ld_opt, max_ld_opt) {
    if lo > hi {
      return Err(RuleSchemaError {
        line: hi_l,
        message: format!("min_loop_depth ({lo}) cannot exceed max_loop_depth ({hi})"),
      });
    }
  }

  let has_min_count = raw.fields.contains_key("min_count");
  let min_count = match parse_u32_opt("min_count")? {
    None => 1,
    Some((l, 0)) => {
      return Err(RuleSchemaError {
        line: l,
        message: "min_count must be >= 1".into(),
      });
    }
    Some((_, v)) => v as usize,
  };

  let mut gens = Vec::new();
  if let Some((l, items)) = get_list("gen")? {
    for g in items {
      gens.push(GpuGen::parse(&g).ok_or_else(|| RuleSchemaError {
        line: l,
        message: format!("unknown GPU generation '{g}'"),
      })?);
    }
  }

  let state_space = match get_scalar("state_space")? {
    None => None,
    Some((l, v)) => Some(StateSpace::parse(&v).ok_or_else(|| RuleSchemaError {
      line: l,
      message: format!("unknown state_space '{v}'"),
    })?),
  };

  let mut dtypes = Vec::new();
  if let Some((l, items)) = get_list("dtype")? {
    for d in items {
      dtypes.push(DataType::parse(&d).ok_or_else(|| RuleSchemaError {
        line: l,
        message: format!("unknown dtype '{d}'"),
      })?);
    }
  }

  let opcodes = match get_list("opcode")? {
    None => Vec::new(),
    Some((l, items)) => {
      for op in &items {
        if op.contains('.') {
          return Err(RuleSchemaError {
            line: l,
            message: format!("opcode '{op}' must not contain '.'; move dot-qualifiers into mods_all"),
          });
        }
      }
      items
    }
  };
  let validate_mods = |key: &str| -> Result<Vec<String>, RuleSchemaError> {
    match get_list(key)? {
      None => Ok(Vec::new()),
      Some((l, items)) => {
        for m in &items {
          if m.contains('.') {
            return Err(RuleSchemaError {
              line: l,
              message: format!(
                "modifier '{m}' in '{key}' must not contain '.' (split dot-separated modifiers into separate list entries)"
              ),
            });
          }
        }
        Ok(items)
      }
    }
  };
  let mods_all = validate_mods("mods_all")?;
  let mods_any = validate_mods("mods_any")?;
  let mods_none = validate_mods("mods_none")?;

  let operand_contains = match get_scalar("operand_contains")? {
    None => None,
    Some((l, v)) if v.is_empty() => {
      return Err(RuleSchemaError {
        line: l,
        message: "field 'operand_contains' must not be empty".into(),
      });
    }
    Some((_, v)) => Some(v),
  };

  let spec = CustomRuleSpec {
    id,
    summary,
    severity,
    tier,
    memory_or_pipeline: parse_bool_opt("memory_or_pipeline")?.unwrap_or(true),
    mode,
    min_sm: min_sm_opt.map(|(_, v)| v),
    max_sm: max_sm_opt.map(|(_, v)| v),
    gens,
    require_accelerated: parse_bool_opt("require_accelerated")?,
    opcodes,
    mods_all,
    mods_any,
    mods_none,
    state_space,
    dtypes,
    min_bits: min_bits_opt.map(|(_, v)| v),
    max_bits: max_bits_opt.map(|(_, v)| v),
    min_loop_depth: min_ld_opt.map(|(_, v)| v),
    max_loop_depth: max_ld_opt.map(|(_, v)| v),
    operand_contains,
    require_tensor_core: parse_bool_opt("require_tensor_core")?,
    require_tma: parse_bool_opt("require_tma")?,
    min_live_regs: parse_u32_opt("min_live_regs")?.map(|(_, v)| v),
    min_threads: parse_u32_opt("min_threads")?.map(|(_, v)| v),
    min_count,
    why,
    fix,
  };

  if !spec.has_inst_filters() && !spec.has_kernel_filters() {
    return Err(RuleSchemaError {
      line: raw.start_line,
      message: format!("[[rule]] '{}' must specify at least one instruction or kernel filter", spec.id),
    });
  }
  if spec.mode == RuleMode::Require && !spec.has_inst_filters() {
    return Err(RuleSchemaError {
      line: raw.start_line,
      message: format!("[[rule]] '{}' with mode = \"require\" must specify at least one instruction filter", spec.id),
    });
  }
  if has_min_count && !spec.has_inst_filters() {
    return Err(RuleSchemaError {
      line: raw.start_line,
      message: format!("[[rule]] '{}' sets min_count without any instruction filter", spec.id),
    });
  }
  Ok(spec)
}

fn strip_comment(line: &str) -> &str {
  let mut in_double = false;
  let mut in_single = false;
  let mut escape = false;
  for (i, ch) in line.char_indices() {
    if escape {
      escape = false;
      continue;
    }
    match ch {
      '\\' if in_double => escape = true,
      '"' if !in_single => in_double = !in_double,
      '\'' if !in_double => in_single = !in_single,
      '#' if !in_double && !in_single => return &line[..i],
      _ => {}
    }
  }
  line
}

fn parse_toml_value(raw: &str, line: usize) -> Result<TomlValue, RuleSchemaError> {
  if raw.is_empty() {
    return Err(RuleSchemaError { line, message: "missing value after '='".into() });
  }
  let bytes = raw.as_bytes();
  if bytes[0] == b'[' {
    let mut i = 1usize;
    let mut items = Vec::new();
    loop {
      while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
      }
      if i >= bytes.len() {
        return Err(RuleSchemaError { line, message: "unterminated array literal (missing ']')".into() });
      }
      if bytes[i] == b']' {
        i += 1;
        if !raw[i..].trim().is_empty() {
          return Err(RuleSchemaError { line, message: "unexpected trailing tokens after array".into() });
        }
        return Ok(TomlValue::Array(items));
      }
      let (elem, _quoted, next_i) = parse_string_or_bare(raw, i, line, true)?;
      items.push(elem);
      i = next_i;
      while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
      }
      if i >= bytes.len() {
        return Err(RuleSchemaError { line, message: "unterminated array literal (missing ']')".into() });
      }
      if bytes[i] == b',' {
        i += 1;
      } else if bytes[i] != b']' {
        return Err(RuleSchemaError { line, message: "expected ',' or ']' inside array literal".into() });
      }
    }
  }

  let (val, quoted, next_i) = parse_string_or_bare(raw, 0, line, false)?;
  if !raw[next_i..].trim().is_empty() {
    return Err(RuleSchemaError { line, message: "unexpected trailing tokens after value".into() });
  }
  Ok(TomlValue::Scalar(val, quoted))
}

fn parse_string_or_bare(
  raw: &str,
  start: usize,
  line: usize,
  in_array: bool,
) -> Result<(String, bool, usize), RuleSchemaError> {
  let bytes = raw.as_bytes();
  if bytes[start] == b'"' {
    let mut out = String::new();
    let mut chars = raw[start + 1..].char_indices();
    while let Some((off, ch)) = chars.next() {
      match ch {
        '\\' => match chars.next() {
          Some((_, '"')) => out.push('"'),
          Some((_, '\\')) => out.push('\\'),
          Some((_, 'n')) => out.push('\n'),
          Some((_, 'r')) => out.push('\r'),
          Some((_, 't')) => out.push('\t'),
          Some((_, other)) => {
            return Err(RuleSchemaError {
              line,
              message: format!("unsupported escape sequence '\\{other}' in string"),
            });
          }
          None => return Err(RuleSchemaError { line, message: "unterminated escape in string".into() }),
        },
        '"' => return Ok((out, true, start + 1 + off + 1)),
        c => out.push(c),
      }
    }
    return Err(RuleSchemaError { line, message: "unterminated double-quoted string".into() });
  }
  if bytes[start] == b'\'' {
    let rest = &raw[start + 1..];
    let Some(end) = rest.find('\'') else {
      return Err(RuleSchemaError { line, message: "unterminated single-quoted string".into() });
    };
    return Ok((rest[..end].to_string(), true, start + 1 + end + 1));
  }
  let mut end = start;
  while end < bytes.len() {
    let b = bytes[end];
    if in_array && matches!(b, b',' | b']') {
      break;
    }
    if b.is_ascii_whitespace() {
      break;
    }
    if matches!(b, b'"' | b'\'' | b'[') {
      return Err(RuleSchemaError {
        line,
        message: format!("unexpected '{}' inside bare token (quote strings explicitly)", b as char),
      });
    }
    end += 1;
  }
  if end == start {
    return Err(RuleSchemaError { line, message: "expected value before ',' or ']'".into() });
  }
  Ok((raw[start..end].to_string(), false, end))
}
