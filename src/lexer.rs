#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenKind<'a> {
  Ident(&'a str),
  Number(&'a str),
  Str(&'a str),
  LBrace,
  RBrace,
  LParen,
  RParen,
  LBracket,
  RBracket,
  LAngle,
  RAngle,
  Comma,
  Semi,
  Colon,
  At,
  Bang,
  Pipe,
  Plus,
  Minus,
  Star,
  Slash,
  LShift,
  RShift,
  Amp,
  Caret,
  Tilde,
  Equals,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token<'a> {
  pub kind: TokenKind<'a>,
  pub line: u32,
  pub start: u32,
}

impl Token<'_> {
  #[inline]
  pub fn end(&self) -> usize {
    let s = self.start as usize;
    match self.kind {
      TokenKind::Ident(x) | TokenKind::Number(x) | TokenKind::Str(x) => s + x.len(),
      TokenKind::LShift | TokenKind::RShift => s + 2,
      _ => s + 1,
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
  pub line: usize,
  pub message: String,
}

impl std::fmt::Display for LexError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "lex error at line {}: {}", self.line, self.message)
  }
}

impl std::error::Error for LexError {}

const IDENT_START: [bool; 256] = {
  let mut t = [false; 256];
  let mut i = 0;
  while i < 256 {
    let b = i as u8;
    t[i] = b.is_ascii_alphabetic() || matches!(b, b'_' | b'.' | b'$' | b'%');
    i += 1;
  }
  t
};

const IDENT_CONT: [bool; 256] = {
  let mut t = [false; 256];
  let mut i = 0;
  while i < 256 {
    let b = i as u8;
    t[i] = b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'$' | b'%');
    i += 1;
  }
  t
};

pub fn tokenize(src: &str) -> Result<Vec<Token<'_>>, LexError> {
  if src.len() > u32::MAX as usize {
    return Err(LexError { line: 0, message: "input exceeds 4 GiB limit".into() });
  }
  let bytes = src.as_bytes();
  let len = bytes.len();
  let mut i = 0usize;
  let mut line = 1u32;
  let mut tokens = Vec::with_capacity(len / 5);

  while i < len {
    let b = bytes[i];
    if b == b'\n' {
      line += 1;
      i += 1;
      continue;
    }
    if b.is_ascii_whitespace() {
      i += 1;
      continue;
    }
    if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
      i += 2;
      while i < len && bytes[i] != b'\n' {
        i += 1;
      }
      continue;
    }
    if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
      let start_line = line;
      i += 2;
      let mut closed = false;
      while i + 1 < len {
        if bytes[i] == b'\n' {
          line += 1;
        }
        if bytes[i] == b'*' && bytes[i + 1] == b'/' {
          i += 2;
          closed = true;
          break;
        }
        i += 1;
      }
      if !closed {
        return Err(LexError { line: start_line as usize, message: "unterminated block comment".into() });
      }
      continue;
    }
    if b == b'"' {
      let start_line = line;
      let start = i;
      i += 1;
      let mut closed = false;
      while i < len {
        match bytes[i] {
          b'\\' if i + 1 < len => {
            if bytes[i + 1] == b'\n' {
              line += 1;
            }
            i += 2;
          }
          b'"' => {
            i += 1;
            closed = true;
            break;
          }
          b'\n' => {
            line += 1;
            i += 1;
          }
          _ => i += 1,
        }
      }
      if !closed {
        return Err(LexError { line: start_line as usize, message: "unterminated string literal".into() });
      }
      tokens.push(Token { kind: TokenKind::Str(&src[start..i]), line: start_line, start: start as u32 });
      continue;
    }
    if b.is_ascii_digit() {
      let start = i;
      let is_prefixed = b == b'0'
        && i + 1 < len
        && matches!(bytes[i + 1], b'x' | b'X' | b'f' | b'F' | b'd' | b'D' | b'b' | b'B');
      let is_hex = b == b'0' && i + 1 < len && matches!(bytes[i + 1], b'x' | b'X');
      i += 1;
      while i < len && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'.' | b'_')) {
        let is_exp = (!is_prefixed && matches!(bytes[i], b'e' | b'E'))
          || (is_hex && matches!(bytes[i], b'p' | b'P'));
        if is_exp && i + 1 < len && matches!(bytes[i + 1], b'+' | b'-') {
          i += 2;
          continue;
        }
        i += 1;
      }
      tokens.push(Token { kind: TokenKind::Number(&src[start..i]), line, start: start as u32 });
      continue;
    }
    if IDENT_START[b as usize] {
      let start = i;
      i += 1;
      while i < len {
        if IDENT_CONT[bytes[i] as usize] {
          i += 1;
        } else if bytes[i] == b':' && i + 1 < len && bytes[i + 1] == b':' {
          // Keep PTX scope/qualifier pairs like `ld.param::entry.b64` or `shared::cta` as one token.
          i += 2;
        } else {
          break;
        }
      }
      tokens.push(Token { kind: TokenKind::Ident(&src[start..i]), line, start: start as u32 });
      continue;
    }
    if b == b'<' && i + 1 < len && bytes[i + 1] == b'<' {
      tokens.push(Token { kind: TokenKind::LShift, line, start: i as u32 });
      i += 2;
      continue;
    }
    if b == b'>' && i + 1 < len && bytes[i + 1] == b'>' {
      tokens.push(Token { kind: TokenKind::RShift, line, start: i as u32 });
      i += 2;
      continue;
    }
    let kind = match b {
      b'{' => TokenKind::LBrace,
      b'}' => TokenKind::RBrace,
      b'(' => TokenKind::LParen,
      b')' => TokenKind::RParen,
      b'[' => TokenKind::LBracket,
      b']' => TokenKind::RBracket,
      b'<' => TokenKind::LAngle,
      b'>' => TokenKind::RAngle,
      b',' => TokenKind::Comma,
      b';' => TokenKind::Semi,
      b':' => TokenKind::Colon,
      b'@' => TokenKind::At,
      b'!' => TokenKind::Bang,
      b'|' => TokenKind::Pipe,
      b'&' => TokenKind::Amp,
      b'^' => TokenKind::Caret,
      b'~' => TokenKind::Tilde,
      b'+' => TokenKind::Plus,
      b'-' => TokenKind::Minus,
      b'*' => TokenKind::Star,
      b'/' => TokenKind::Slash,
      b'=' => TokenKind::Equals,
      other => {
        // Ignore stray preprocessor or unknown punctuation gracefully only if non-critical;
        // otherwise keep advancing without crashing on exotic debug metadata.
        if other == b'#' {
          while i < len && bytes[i] != b'\n' {
            i += 1;
          }
          continue;
        }
        i += 1;
        continue;
      }
    };
    tokens.push(Token { kind, line, start: i as u32 });
    i += 1;
  }
  Ok(tokens)
}
