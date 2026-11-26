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
  pub mode: RuleMode,
  pub min_sm: Option<u32>,
  pub max_sm: Option<u32>,
  pub gens: Vec<GpuGen>,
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
    if !self.dtypes.is_empty() {
      let Some(dt) = inst.dtype else { return false };
      if !self.dtypes.contains(&dt) {
        return false;
      }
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
      let formatted = inst.format_short();
      if !formatted.contains(sub.as_str()) {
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
    self.min_sm.unwrap_or(0)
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

    let matches: Vec<&Instruction<'_>> =
      kernel.instructions.iter().filter(|i| self.matches_inst(i)).collect();

    match self.mode {
      RuleMode::Forbid => {
        if matches.len() < self.min_count {
          return Vec::new();
        }
        let first = matches[0];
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
        if matches.len() >= self.min_count {
          return Vec::new();
        }
        vec![Finding {
          rule_id: self.id.clone(),
          severity: self.severity,
          kernel: kernel.name.to_string(),
          line: kernel.line,
          loop_depth: 0,
          instruction: format!(
            ".entry {} (matched {} < required {})",
            kernel.name,
            matches.len(),
            self.min_count
          ),
          count: 1,
          why_slow: self.why.clone(),
          mgpu_fix: self.fix.clone(),
        }]
      }
    }
  }
}

#[derive(Default)]
struct RawRule {
  start_line: usize,
  fields: BTreeMap<String, (usize, String)>,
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

  for (idx, raw_line) in src.lines().enumerate() {
    let line_no = idx + 1;
    let line = strip_comment(raw_line).trim();
    if line.is_empty() {
      continue;
    }
    if line == "[config]" {
      section = Section::Config;
      continue;
    }
    if line == "[[rule]]" {
      section = Section::Rule;
      raw_rules.push(RawRule { start_line: line_no, fields: BTreeMap::new() });
      continue;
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
    let val = unquote(v.trim(), line_no)?;

    match section {
      Section::None => {
        return Err(RuleSchemaError {
          line: line_no,
          message: "key-value pair outside [config] or [[rule]] section".into(),
        });
      }
      Section::Config => match key {
        "profile" => {
          overrides.profile = Some(Profile::parse(&val).ok_or_else(|| RuleSchemaError {
            line: line_no,
            message: format!("invalid profile '{val}' (expected default, scientific, memory, strict)"),
          })?);
        }
        "allow" => {
          for id in split_csv(&val) {
            overrides.allow.insert(id);
          }
        }
        "enable" => {
          for id in split_csv(&val) {
            overrides.enable.insert(id);
          }
        }
        "reject" => {
          for id in split_csv(&val) {
            overrides.severity_overrides.insert(id, Severity::Reject);
          }
        }
        "warn" => {
          for id in split_csv(&val) {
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
          cur.fields.insert(key.to_string(), (line_no, val));
        }
      }
    }
  }

  let mut rules = Vec::with_capacity(raw_rules.len());
  for raw in raw_rules {
    rules.push(build_custom_rule(raw)?);
  }
  Ok(LoadedRuleFile { overrides, rules })
}

fn build_custom_rule(raw: RawRule) -> Result<CustomRuleSpec, RuleSchemaError> {
  let req = |k: &str| -> Result<String, RuleSchemaError> {
    raw
      .fields
      .get(k)
      .map(|(_, v)| v.clone())
      .ok_or_else(|| RuleSchemaError {
        line: raw.start_line,
        message: format!("[[rule]] missing required field '{k}'"),
      })
  };
  let opt = |k: &str| -> Option<(usize, &str)> { raw.fields.get(k).map(|(l, v)| (*l, v.as_str())) };

  // Reject unknown keys early so typos never silently vanish.
  const ALLOWED: &[&str] = &[
    "id",
    "summary",
    "severity",
    "tier",
    "mode",
    "min_sm",
    "max_sm",
    "gen",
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

  let id = req("id")?;
  let why = req("why")?;
  let fix = opt("fix").map_or_else(|| "Inspect PTX and adjust Mosaic GPU lowering.".into(), |(_, v)| v.to_string());
  let summary = opt("summary").map_or_else(|| why.clone(), |(_, v)| v.to_string());

  let severity = match opt("severity") {
    None => Severity::Reject,
    Some((l, v)) => Severity::parse(v).ok_or_else(|| RuleSchemaError {
      line: l,
      message: format!("invalid severity '{v}' (expected reject or warn)"),
    })?,
  };
  let tier = match opt("tier") {
    None => RuleTier::Core,
    Some((l, v)) => RuleTier::parse(v).ok_or_else(|| RuleSchemaError {
      line: l,
      message: format!("invalid tier '{v}' (expected core, ml, or strict)"),
    })?,
  };
  let mode = match opt("mode") {
    None => RuleMode::Forbid,
    Some((_, "forbid")) => RuleMode::Forbid,
    Some((_, "require")) => RuleMode::Require,
    Some((l, v)) => {
      return Err(RuleSchemaError {
        line: l,
        message: format!("invalid mode '{v}' (expected forbid or require)"),
      });
    }
  };

  let parse_u32_opt = |k: &str| -> Result<Option<u32>, RuleSchemaError> {
    match opt(k) {
      None => Ok(None),
      Some((l, v)) => v
        .parse::<u32>()
        .map(Some)
        .map_err(|_| RuleSchemaError { line: l, message: format!("expected integer for '{k}', got '{v}'") }),
    }
  };
  let parse_bool_opt = |k: &str| -> Result<Option<bool>, RuleSchemaError> {
    match opt(k) {
      None => Ok(None),
      Some((_, "true")) => Ok(Some(true)),
      Some((_, "false")) => Ok(Some(false)),
      Some((l, v)) => Err(RuleSchemaError { line: l, message: format!("expected true/false for '{k}', got '{v}'") }),
    }
  };

  let mut gens = Vec::new();
  if let Some((l, v)) = opt("gen") {
    for g in split_csv(v) {
      gens.push(GpuGen::parse(&g).ok_or_else(|| RuleSchemaError {
        line: l,
        message: format!("unknown GPU generation '{g}'"),
      })?);
    }
  }

  let state_space = match opt("state_space") {
    None => None,
    Some((l, v)) => Some(StateSpace::parse(v).ok_or_else(|| RuleSchemaError {
      line: l,
      message: format!("unknown state_space '{v}'"),
    })?),
  };

  let mut dtypes = Vec::new();
  if let Some((l, v)) = opt("dtype") {
    for d in split_csv(v) {
      dtypes.push(DataType::parse(&d).ok_or_else(|| RuleSchemaError {
        line: l,
        message: format!("unknown dtype '{d}'"),
      })?);
    }
  }

  let min_count = parse_u32_opt("min_count")?.map_or(1, |v| (v as usize).max(1));

  Ok(CustomRuleSpec {
    id,
    summary,
    severity,
    tier,
    mode,
    min_sm: parse_u32_opt("min_sm")?,
    max_sm: parse_u32_opt("max_sm")?,
    gens,
    opcodes: opt("opcode").map_or_else(Vec::new, |(_, v)| split_csv(v)),
    mods_all: opt("mods_all").map_or_else(Vec::new, |(_, v)| split_csv(v)),
    mods_any: opt("mods_any").map_or_else(Vec::new, |(_, v)| split_csv(v)),
    mods_none: opt("mods_none").map_or_else(Vec::new, |(_, v)| split_csv(v)),
    state_space,
    dtypes,
    min_bits: parse_u32_opt("min_bits")?,
    max_bits: parse_u32_opt("max_bits")?,
    min_loop_depth: parse_u32_opt("min_loop_depth")?,
    max_loop_depth: parse_u32_opt("max_loop_depth")?,
    operand_contains: opt("operand_contains").map(|(_, v)| v.to_string()),
    require_tensor_core: parse_bool_opt("require_tensor_core")?,
    require_tma: parse_bool_opt("require_tma")?,
    min_live_regs: parse_u32_opt("min_live_regs")?,
    min_threads: parse_u32_opt("min_threads")?,
    min_count,
    why,
    fix,
  })
}

fn strip_comment(line: &str) -> &str {
  let mut in_quotes = false;
  let mut escape = false;
  for (i, ch) in line.char_indices() {
    if escape {
      escape = false;
      continue;
    }
    match ch {
      '\\' if in_quotes => escape = true,
      '"' => in_quotes = !in_quotes,
      '#' if !in_quotes => return &line[..i],
      _ => {}
    }
  }
  line
}

fn unquote(raw: &str, line: usize) -> Result<String, RuleSchemaError> {
  if raw.starts_with('[') && raw.ends_with(']') {
    // Support TOML string arrays like `["a", "b"]` by joining elements with commas.
    let inner = &raw[1..raw.len() - 1];
    let mut parts = Vec::new();
    for item in inner.split(',') {
      let t = item.trim();
      if t.is_empty() {
        continue;
      }
      parts.push(unquote(t, line)?);
    }
    return Ok(parts.join(","));
  }
  if raw.starts_with('"') {
    if !raw.ends_with('"') || raw.len() < 2 {
      return Err(RuleSchemaError { line, message: "unterminated string literal".into() });
    }
    let inner = &raw[1..raw.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
      if c == '\\' {
        match chars.next() {
          Some('"') => out.push('"'),
          Some('\\') => out.push('\\'),
          Some('n') => out.push('\n'),
          Some('t') => out.push('\t'),
          Some(other) => {
            out.push('\\');
            out.push(other);
          }
          None => break,
        }
      } else {
        out.push(c);
      }
    }
    Ok(out)
  } else {
    Ok(raw.to_string())
  }
}

fn split_csv(s: &str) -> Vec<String> {
  s.split(',').map(str::trim).filter(|x| !x.is_empty()).map(ToString::to_string).collect()
}
