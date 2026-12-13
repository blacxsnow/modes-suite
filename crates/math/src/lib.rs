//! Backend-independent mathematical core: lexer, Pratt parser, AST, SSA IR and
//! an f64 reference evaluator. No graphics dependencies.

use std::fmt;

/// Number of independent spatial variables supported by the math core.
/// `x, y, z, w, q, r` map to slots 0..5. Additional dimensions can be added
/// here without changing the renderer-facing `Vars` layout.
pub const MAX_VARS: usize = 6;
/// `t` is a curve parameter, not a spatial dimension, so it gets its own slot.
pub const TIME_SLOT: usize = MAX_VARS;
pub const VAR_SLOTS: usize = MAX_VARS + 1;
/// Evaluation point: six spatial coordinates followed by the curve time.
pub type Vars = [f64; VAR_SLOTS];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Var {
    X,
    Y,
    Z,
    W,
    Q,
    R,
    T,
    A,
    B,
    C,
    D,
    K,
    M,
    N,
    P,
}

impl Var {
    pub fn name(self) -> &'static str {
        match self {
            Var::X => "x",
            Var::Y => "y",
            Var::Z => "z",
            Var::W => "w",
            Var::Q => "q",
            Var::R => "r",
            Var::T => "t",
            Var::A => "a",
            Var::B => "b",
            Var::C => "c",
            Var::D => "d",
            Var::K => "k",
            Var::M => "m",
            Var::N => "n",
            Var::P => "p",
        }
    }

    /// Index into the spatial part of `Vars`, if this is a spatial dimension.
    pub fn spatial_index(self) -> Option<usize> {
        match self {
            Var::X => Some(0),
            Var::Y => Some(1),
            Var::Z => Some(2),
            Var::W => Some(3),
            Var::Q => Some(4),
            Var::R => Some(5),
            _ => None,
        }
    }

    pub fn is_spatial(self) -> bool {
        self.spatial_index().is_some()
    }

    pub fn param_index(self) -> Option<usize> {
        match self {
            Var::A => Some(0),
            Var::B => Some(1),
            Var::C => Some(2),
            Var::D => Some(3),
            Var::K => Some(4),
            Var::M => Some(5),
            Var::N => Some(6),
            Var::P => Some(7),
            _ => None,
        }
    }
}

pub const SPATIAL_VARS: [Var; MAX_VARS] =
    [Var::X, Var::Y, Var::Z, Var::W, Var::Q, Var::R];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Func {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Tanh,
    Sqrt,
    Abs,
    Exp,
    Ln,
    Log10,
    Floor,
    Ceil,
    Sign,
    Min,
    Max,
    Mod,
}

impl Func {
    pub fn name(self) -> &'static str {
        match self {
            Func::Sin => "sin",
            Func::Cos => "cos",
            Func::Tan => "tan",
            Func::Asin => "asin",
            Func::Acos => "acos",
            Func::Atan => "atan",
            Func::Sinh => "sinh",
            Func::Cosh => "cosh",
            Func::Tanh => "tanh",
            Func::Sqrt => "sqrt",
            Func::Abs => "abs",
            Func::Exp => "exp",
            Func::Ln => "ln",
            Func::Log10 => "log",
            Func::Floor => "floor",
            Func::Ceil => "ceil",
            Func::Sign => "sign",
            Func::Min => "min",
            Func::Max => "max",
            Func::Mod => "mod",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Rem,
}

#[derive(Clone, Debug)]
pub enum Ast {
    Num(f64),
    Var(Var),
    Neg(Box<Ast>),
    Bin(BinOp, Box<Ast>, Box<Ast>),
    Call(Func, Vec<Ast>),
}

#[derive(Clone, Debug)]
pub enum Op {
    Const(f64),
    Var(Var),
    Neg(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Pow(usize, usize),
    Rem(usize, usize),
    Call(Func, Vec<usize>),
}

#[derive(Clone, Debug)]
pub struct Program {
    pub ops: Vec<Op>,
    pub result: usize,
    /// Spatial dimensions 0..MAX_VARS, then `t` at `TIME_SLOT`.
    pub uses: [bool; VAR_SLOTS],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceKind {
    ExplicitZ,
    ExplicitY,
    ExplicitX,
    Implicit,
}

impl SurfaceKind {
    pub fn as_str(self) -> &'static str {
        match self {
            SurfaceKind::ExplicitZ => "z",
            SurfaceKind::ExplicitY => "y",
            SurfaceKind::ExplicitX => "x",
            SurfaceKind::Implicit => "implicit",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Compiled {
    pub kind: SurfaceKind,
    pub program: Program,
    pub param: Option<(char, f64)>,
    pub uses: [bool; VAR_SLOTS],
}

// ---------------------------------------------------------------------------
// LaTeX normalisation
// ---------------------------------------------------------------------------

pub fn normalize(input: &str) -> String {
    let mut s = input.trim().to_string();

    // Unicode maths symbols.
    for (from, to) in [
        ("−", "-"),
        ("–", "-"),
        ("×", "*"),
        ("·", "*"),
        ("÷", "/"),
        ("π", "pi"),
        ("τ", "t"),
        ("∞", "inf"),
        ("√", "sqrt"),
        ("≤", "<="),
        ("≥", ">="),
    ] {
        s = s.replace(from, to);
    }

    // TeX spacing / sizing commands.
    for cmd in [
        "\\left", "\\right", "\\big", "\\Big", "\\bigg", "\\Bigg", "\\!", "\\,", "\\;",
        "\\:", "\\ ", "\\quad", "\\qquad", "\\displaystyle", "\\textstyle", "\\limits",
    ] {
        s = s.replace(cmd, "");
    }
    for cmd in ["\\cdot", "\\times", "\\ast"] {
        s = s.replace(cmd, "*");
    }
    // Display/inline math delimiters are not grouping brackets in the
    // expression grammar; strip them rather than turning them into '( ... )'.
    for cmd in ["\\[", "\\]", "\\(", "\\)"] {
        s = s.replace(cmd, "");
    }
    s = s.replace("\\div", "/");
    s = s.replace("\\pi", "pi");
    s = s.replace("\\infty", "inf");

    s = expand_tex(s.trim());

    // Remaining brace groups become parentheses.
    s = s.replace('{', "(").replace('}', ")");
    // Subscripts are dropped (x_1 -> x1 is not supported; use distinct names).
    s = s.replace('_', "");
    rewrite_axis_function_lhs(&s)
}

/// Treat `Y(x) = ...`, `Z(x,y) = ...` as definitions of the corresponding
/// axis rather than as the product `y * (x) = ...`.
///
/// Only a single axis letter followed by a comma-separated list of axis
/// variables is rewritten, so ordinary products such as `x(y+1)` are left
/// untouched.
fn rewrite_axis_function_lhs(s: &str) -> String {
    let Some(eq) = s.find('=') else {
        return s.to_string();
    };
    let lhs = s[..eq].trim();
    let rhs = s[eq + 1..].trim_start();
    let mut chars = lhs.chars();
    let Some(name) = chars.next() else {
        return s.to_string();
    };
    let Some(axis) = is_var_letter(name).filter(|v| v.is_spatial()) else {
        return s.to_string();
    };
    let rest = chars.as_str().trim_start();
    if !rest.starts_with('(') {
        return s.to_string();
    }
    let Some(close) = matching_paren(rest, 0) else {
        return s.to_string();
    };
    if !rest[close + 1..].trim().is_empty() {
        return s.to_string();
    }
    let args = split_top_bytes(&rest[1..close], ",");
    if args.is_empty()
        || !args.iter().all(|arg| {
            let arg = arg.trim();
            let mut it = arg.chars();
            matches!(
                (it.next(), it.next()),
                (Some(c), None)
                    if is_var_letter(c)
                        .map(|v| v.is_spatial())
                        .unwrap_or(false)
            )
        })
    {
        return s.to_string();
    }
    format!("{} = {}", axis.name(), rhs)
}

/// Normalise LaTeX-like input, rejecting malformed commands and braces.
///
/// `normalize` remains lenient for display previews; the parser uses this
/// checked variant so an unknown command cannot silently become a variable.
pub fn normalize_checked(input: &str) -> Result<String, String> {
    validate_tex(input)?;
    Ok(normalize(input))
}

fn validate_tex(input: &str) -> Result<(), String> {
    const KNOWN: &[&str] = &[
        "left", "right", "big", "Big", "bigg", "Bigg", "quad", "qquad", "displaystyle",
        "textstyle", "limits", "cdot", "times", "ast", "div", "pi", "infty", "frac", "dfrac",
        "tfrac", "sqrt", "operatorname", "sin", "cos", "tan", "asin", "acos", "atan", "sinh",
        "cosh", "tanh", "ln", "log", "exp", "abs", "min", "max", "tau",
    ];
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    let mut depth = 0i32;
    while i < chars.len() {
        match chars[i] {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth < 0 {
                    return Err(format!("unmatched '}}' at character {i}"));
                }
            }
            '\\' => {
                let start = i;
                i += 1;
                let mut name = String::new();
                while i < chars.len() && chars[i].is_ascii_alphabetic() {
                    name.push(chars[i]);
                    i += 1;
                }
                if name.is_empty() {
                    // Control symbol such as `\,` or `\{`; leave it to
                    // normalisation to strip or translate.
                    if i < chars.len() {
                        i += 1;
                    }
                    continue;
                }
                if !KNOWN.contains(&name.as_str()) {
                    return Err(format!("unknown LaTeX command '\\{name}' at character {start}"));
                }
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    if depth != 0 {
        return Err("unclosed '{' in expression".into());
    }
    Ok(())
}

fn read_group(chars: &[char], i: &mut usize) -> String {
    // i points at '{'; returns the contents.
    if *i < chars.len() && chars[*i] == '{' {
        let mut depth = 0usize;
        let start = *i + 1;
        let mut j = *i;
        while j < chars.len() {
            match chars[j] {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        *i = j + 1;
                        return chars[start..j].iter().collect();
                    }
                }
                _ => {}
            }
            j += 1;
        }
        *i = chars.len();
        return chars[start..].iter().collect();
    }
    // Single token fallback.
    if *i < chars.len() {
        let c = chars[*i];
        *i += 1;
        return c.to_string();
    }
    String::new()
}

fn expand_tex(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' {
            let start = i;
            i += 1;
            let mut name = String::new();
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                name.push(chars[i]);
                i += 1;
            }
            match name.as_str() {
                "frac" | "dfrac" | "tfrac" => {
                    let a = read_group(&chars, &mut i);
                    let b = read_group(&chars, &mut i);
                    out.push_str(&format!("(({})/({}))", expand_tex(&a), expand_tex(&b)));
                }
                "sqrt" => {
                    let mut index = None;
                    if i < chars.len() && chars[i] == '[' {
                        let mut depth = 0;
                        let st = i + 1;
                        let mut j = i;
                        while j < chars.len() {
                            if chars[j] == '[' {
                                depth += 1;
                            } else if chars[j] == ']' {
                                depth -= 1;
                                if depth == 0 {
                                    index = Some(chars[st..j].iter().collect::<String>());
                                    i = j + 1;
                                    break;
                                }
                            }
                            j += 1;
                        }
                    }
                    let a = read_group(&chars, &mut i);
                    match index {
                        Some(n) => out.push_str(&format!(
                            "(({})^(1/({})))",
                            expand_tex(&a),
                            expand_tex(&n)
                        )),
                        None => out.push_str(&format!("sqrt({})", expand_tex(&a))),
                    }
                }
                "operatorname" => {
                    let a = read_group(&chars, &mut i);
                    out.push_str(&a);
                }
                "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh"
                | "ln" | "log" | "exp" | "abs" | "min" | "max" => {
                    out.push_str(&name);
                }
                "pi" => out.push_str("pi"),
                "tau" => out.push_str("t"),
                "infty" => out.push_str("inf"),
                "_" | "" => {
                    let _ = start;
                }
                other => out.push_str(other),
            }
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Num(f64),
    Var(Var),
    Const(f64), // pi, e
    Func(Func),
    Op(char),
    LParen,
    RParen,
    Comma,
    Eq,
    End,
}

fn is_var_letter(c: char) -> Option<Var> {
    match c.to_ascii_lowercase() {
        'x' => Some(Var::X),
        'y' => Some(Var::Y),
        'z' => Some(Var::Z),
        'w' => Some(Var::W),
        'q' => Some(Var::Q),
        'r' => Some(Var::R),
        't' => Some(Var::T),
        'a' => Some(Var::A),
        'b' => Some(Var::B),
        'c' => Some(Var::C),
        'd' => Some(Var::D),
        'k' => Some(Var::K),
        'm' => Some(Var::M),
        'n' => Some(Var::N),
        'p' => Some(Var::P),
        _ => None,
    }
}

fn keyword_at(s: &[char], i: usize) -> Option<(Token, usize)> {
    const FUNCS: [(&str, Func); 20] = [
        ("asin", Func::Asin),
        ("acos", Func::Acos),
        ("atan", Func::Atan),
        ("sinh", Func::Sinh),
        ("cosh", Func::Cosh),
        ("tanh", Func::Tanh),
        ("sqrt", Func::Sqrt),
        ("floor", Func::Floor),
        ("ceil", Func::Ceil),
        ("sign", Func::Sign),
        ("sin", Func::Sin),
        ("cos", Func::Cos),
        ("tan", Func::Tan),
        ("abs", Func::Abs),
        ("exp", Func::Exp),
        ("log", Func::Log10),
        ("min", Func::Min),
        ("max", Func::Max),
        ("mod", Func::Mod),
        ("ln", Func::Ln),
    ];
    let lower: String = s[i..].iter().take(6).collect::<String>().to_ascii_lowercase();
    for (name, f) in FUNCS {
        if lower.starts_with(name) {
            return Some((Token::Func(f), i + name.len()));
        }
    }
    for (name, v) in [("pi", 3.141592653589793), ("e", 2.718281828459045)] {
        if lower.starts_with(name) {
            // 'e' must not be followed by another letter that would form a var run.
            return Some((Token::Const(v), i + name.len()));
        }
    }
    if let Some(v) = is_var_letter(s[i]) {
        return Some((Token::Var(v), i + 1));
    }
    None
}

fn lex(src: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || c == '.' {
            let st = i;
            let mut dot = false;
            while i < chars.len() && (chars[i].is_ascii_digit() || (chars[i] == '.' && !dot)) {
                if chars[i] == '.' {
                    dot = true;
                }
                i += 1;
            }
            if i < chars.len() && (chars[i] == 'e' || chars[i] == 'E') {
                let save = i;
                i += 1;
                if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                    i += 1;
                }
                let st2 = i;
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if st2 == i {
                    i = save;
                }
            }
            let text: String = chars[st..i].iter().collect();
            let n = text
                .parse::<f64>()
                .map_err(|_| format!("invalid number '{text}'"))?;
            out.push(Token::Num(n));
            continue;
        }
        if c.is_ascii_alphabetic() {
            let mut matched = false;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                match keyword_at(&chars, i) {
                    Some((tok, next)) => {
                        out.push(tok);
                        i = next;
                        matched = true;
                    }
                    None => return Err(format!("unknown name near '{}'", chars[i])),
                }
                // Break out of letter run as soon as the next char is not a letter.
                if i >= chars.len() || !chars[i].is_ascii_alphabetic() {
                    break;
                }
            }
            if !matched {
                return Err("invalid identifier".into());
            }
            continue;
        }
        match c {
            '(' | '[' => out.push(Token::LParen),
            ')' | ']' => out.push(Token::RParen),
            ',' => out.push(Token::Comma),
            '=' => out.push(Token::Eq),
            '+' | '-' | '*' | '/' | '^' => out.push(Token::Op(c)),
            '%' => out.push(Token::Op('%')),
            '|' => out.push(Token::Op('|')),
            _ => return Err(format!("unexpected character '{c}'")),
        }
        i += 1;
    }
    out.push(Token::End);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Parser (Pratt)
// ---------------------------------------------------------------------------

struct Parser {
    toks: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.toks[self.pos]
    }
    fn next(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        self.pos += 1;
        t
    }

    fn starts_primary(t: &Token) -> bool {
        matches!(
            t,
            Token::Num(_) | Token::Var(_) | Token::Const(_) | Token::Func(_) | Token::LParen
        )
    }

    fn parse_expr(&mut self, min_bp: u8) -> Result<Ast, String> {
        let mut lhs = self.parse_prefix()?;

        loop {
            // Binary operator.
            let (op, lbp, rbp) = match self.peek() {
                Token::Op('+') => (BinOp::Add, 10, 11),
                Token::Op('-') => (BinOp::Sub, 10, 11),
                Token::Op('*') => (BinOp::Mul, 20, 21),
                Token::Op('/') => (BinOp::Div, 20, 21),
                Token::Op('%') => (BinOp::Rem, 20, 21),
                Token::Op('^') => (BinOp::Pow, 30, 30),
                _ => {
                    // Implicit multiplication: 2x, x(y+1), sin(x)cos(y)
                    if Self::starts_primary(self.peek()) {
                        if 20 < min_bp {
                            break;
                        }
                        let rhs = self.parse_expr(21)?;
                        lhs = Ast::Bin(BinOp::Mul, Box::new(lhs), Box::new(rhs));
                        continue;
                    }
                    break;
                }
            };
            if lbp < min_bp {
                break;
            }
            self.next();
            let rhs = self.parse_expr(rbp)?;
            lhs = Ast::Bin(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_prefix(&mut self) -> Result<Ast, String> {
        match self.next() {
            Token::Num(n) => Ok(Ast::Num(n)),
            Token::Var(v) => Ok(Ast::Var(v)),
            Token::Const(n) => Ok(Ast::Num(n)),
            Token::Op('-') => {
                let e = self.parse_expr(25)?;
                Ok(Ast::Neg(Box::new(e)))
            }
            Token::Op('+') => self.parse_expr(25),
            Token::LParen => {
                let e = self.parse_expr(0)?;
                match self.next() {
                    Token::RParen => Ok(e),
                    other => Err(format!("expected ')', found {other:?}")),
                }
            }
            Token::Func(f) => {
                // Standard notation: sin^2(x) means (sin(x))^2.
                if self.peek() == &Token::Op('^') {
                    self.next();
                    let exponent = self.parse_expr(30)?;
                    let argument = self.parse_prefix()?;
                    return Ok(Ast::Bin(
                        BinOp::Pow,
                        Box::new(Ast::Call(f, vec![argument])),
                        Box::new(exponent),
                    ));
                }
                if self.peek() == &Token::LParen {
                    self.next();
                    let mut args = Vec::new();
                    if self.peek() != &Token::RParen {
                        loop {
                            args.push(self.parse_expr(0)?);
                            if self.peek() == &Token::Comma {
                                self.next();
                                continue;
                            }
                            break;
                        }
                    }
                    match self.next() {
                        Token::RParen => Ok(Ast::Call(f, args)),
                        other => {
                            Err(format!("expected ')' after function arguments, found {other:?}"))
                        }
                    }
                } else {
                    // sin x
                    let e = self.parse_expr(25)?;
                    Ok(Ast::Call(f, vec![e]))
                }
            }
            t => Err(format!("unexpected token {t:?}")),
        }
    }
}

// ---------------------------------------------------------------------------
// AST -> SSA IR
// ---------------------------------------------------------------------------

struct Builder {
    ops: Vec<Op>,
    uses: [bool; VAR_SLOTS],
}

impl Builder {
    fn emit(&mut self, ast: &Ast) -> usize {
        match ast {
            Ast::Num(n) => {
                self.ops.push(Op::Const(*n));
                self.ops.len() - 1
            }
            Ast::Var(v) => {
                if let Some(i) = v.spatial_index() {
                    self.uses[i] = true;
                } else if *v == Var::T {
                    self.uses[TIME_SLOT] = true;
                }
                self.ops.push(Op::Var(*v));
                self.ops.len() - 1
            }
            Ast::Neg(e) => {
                let a = self.emit(e);
                self.ops.push(Op::Neg(a));
                self.ops.len() - 1
            }
            Ast::Bin(op, a, b) => {
                let a = self.emit(a);
                let b = self.emit(b);
                self.ops.push(match op {
                    BinOp::Add => Op::Add(a, b),
                    BinOp::Sub => Op::Sub(a, b),
                    BinOp::Mul => Op::Mul(a, b),
                    BinOp::Div => Op::Div(a, b),
                    BinOp::Pow => Op::Pow(a, b),
                    BinOp::Rem => Op::Rem(a, b),
                });
                self.ops.len() - 1
            }
            Ast::Call(f, args) => {
                let args: Vec<usize> = args.iter().map(|a| self.emit(a)).collect();
                self.ops.push(Op::Call(*f, args));
                self.ops.len() - 1
            }
        }
    }
}

fn compile_ast(ast: &Ast) -> Program {
    let mut b = Builder {
        ops: Vec::new(),
        uses: [false; VAR_SLOTS],
    };
    let result = b.emit(ast);
    Program {
        ops: b.ops,
        result,
        uses: b.uses,
    }
}

fn ast_contains(ast: &Ast, v: Var) -> bool {
    match ast {
        Ast::Num(_) => false,
        Ast::Var(x) => *x == v,
        Ast::Neg(e) => ast_contains(e, v),
        Ast::Bin(_, a, b) => ast_contains(a, v) || ast_contains(b, v),
        Ast::Call(_, args) => args.iter().any(|a| ast_contains(a, v)),
    }
}

// ---------------------------------------------------------------------------
// Public compile API
// ---------------------------------------------------------------------------

pub fn parse_expression(src: &str) -> Result<Ast, String> {
    let norm = normalize_checked(src)?;
    if norm.trim().is_empty() {
        return Err("empty expression".into());
    }
    let toks = lex(&norm)?;
    let mut p = Parser { toks, pos: 0 };
    let lhs = p.parse_expr(0)?;
    if p.peek() == &Token::Eq {
        p.next();
        let rhs = p.parse_expr(0)?;
        if p.peek() != &Token::End {
            return Err(format!("unexpected token {:?}", p.peek()));
        }
        Ok(Ast::Bin(BinOp::Sub, Box::new(lhs), Box::new(rhs)))
    } else {
        if p.peek() != &Token::End {
            return Err(format!("unexpected token {:?}", p.peek()));
        }
        Ok(lhs)
    }
}

pub fn parse_equation(src: &str) -> Result<(Ast, Option<Ast>), String> {
    let norm = normalize_checked(src)?;
    if norm.trim().is_empty() {
        return Err("empty expression".into());
    }
    let toks = lex(&norm)?;
    let mut p = Parser { toks, pos: 0 };
    let lhs = p.parse_expr(0)?;
    if p.peek() == &Token::Eq {
        p.next();
        let rhs = p.parse_expr(0)?;
        if p.peek() != &Token::End {
            return Err(format!("unexpected token {:?}", p.peek()));
        }
        Ok((lhs, Some(rhs)))
    } else {
        if p.peek() != &Token::End {
            return Err(format!("unexpected token {:?}", p.peek()));
        }
        Ok((lhs, None))
    }
}

pub fn compile(src: &str) -> Result<Compiled, String> {
    let (lhs, rhs) = parse_equation(src)?;

    // Parameter assignment: a = 1.5
    if let (Ast::Var(v), Some(r)) = (&lhs, &rhs) {
        if v.param_index().is_some()
            && !SPATIAL_VARS.iter().any(|axis| ast_contains(r, *axis))
            && !ast_contains(r, Var::T)
        {
            let program = compile_ast(r);
            let val = eval_program(&program, [0.0; 4], &[0.0; 8]);
            if val.is_finite() {
                return Ok(Compiled {
                    kind: SurfaceKind::Implicit,
                    program,
                    param: Some((v.name().chars().next().unwrap(), val)),
                    uses: [false; VAR_SLOTS],
                });
            }
        }
    }

    match rhs {
        Some(r) => {
            // Explicit surface if one side is a single axis variable and the
            // other side does not use that axis.
            let mut kind = SurfaceKind::Implicit;
            let mut body = Ast::Bin(BinOp::Sub, Box::new(lhs.clone()), Box::new(r.clone()));
            if let Ast::Var(v) = &lhs {
                let axis_used = match v {
                    Var::Z => ast_contains(&r, Var::Z),
                    Var::Y => ast_contains(&r, Var::Y),
                    Var::X => ast_contains(&r, Var::X),
                    _ => true,
                };
                if !axis_used {
                    kind = match v {
                        Var::Z => SurfaceKind::ExplicitZ,
                        Var::Y => SurfaceKind::ExplicitY,
                        Var::X => SurfaceKind::ExplicitX,
                        _ => SurfaceKind::Implicit,
                    };
                    // z = f(x,y) is rendered as a heightfield; y = f(x,z) and
                    // x = f(y,z) are rendered as implicit surfaces (axis - f).
                    body = if matches!(v, Var::Z) {
                        r
                    } else {
                        Ast::Bin(BinOp::Sub, Box::new(lhs.clone()), Box::new(r))
                    };
                }
            }
            let program = compile_ast(&body);
            let uses = program.uses;
            Ok(Compiled {
                kind,
                program,
                param: None,
                uses,
            })
        }
        None => {
            // Lone expression: z = expr when x/y only, otherwise implicit = 0.
            let uses_z = ast_contains(&lhs, Var::Z);
            if !uses_z && (ast_contains(&lhs, Var::X) || ast_contains(&lhs, Var::Y)) {
                let program = compile_ast(&lhs);
                let uses = program.uses;
                Ok(Compiled {
                    kind: SurfaceKind::ExplicitZ,
                    program,
                    param: None,
                    uses,
                })
            } else {
                let program = compile_ast(&lhs);
                let uses = program.uses;
                Ok(Compiled {
                    kind: SurfaceKind::Implicit,
                    program,
                    param: None,
                    uses,
                })
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurveKind {
    ExplicitY,
    ExplicitX,
    Implicit,
}

pub struct Compiled2D {
    pub kind: CurveKind,
    pub program: Program,
}

pub fn compile_2d(src: &str) -> Result<Compiled2D, String> {
    let (lhs, rhs) = parse_equation(src)?;
    if let (Ast::Var(v), Some(r)) = (&lhs, &rhs) {
        if *v == Var::Y && !ast_contains(r, Var::Y) {
            return Ok(Compiled2D {
                kind: CurveKind::ExplicitY,
                program: compile_ast(r),
            });
        }
        if *v == Var::X && !ast_contains(r, Var::X) {
            return Ok(Compiled2D {
                kind: CurveKind::ExplicitX,
                program: compile_ast(r),
            });
        }
    }
    let program = match rhs {
        Some(r) => compile_ast(&Ast::Bin(BinOp::Sub, Box::new(lhs), Box::new(r))),
        None => compile_ast(&lhs),
    };
    Ok(Compiled2D {
        kind: CurveKind::Implicit,
        program,
    })
}

// ---------------------------------------------------------------------------
// Reference evaluator
// ---------------------------------------------------------------------------

/// Evaluate using the full N-D variable set. `vars[0..MAX_VARS]` are spatial
/// coordinates and `vars[TIME_SLOT]` is the curve time.
pub fn eval_program_nd(p: &Program, vars: &Vars, params: &[f64; 8]) -> f64 {
    let mut regs: Vec<f64> = Vec::with_capacity(p.ops.len());
    for op in &p.ops {
        let v = match op {
            Op::Const(n) => *n,
            Op::Var(v) => {
                if let Some(i) = v.spatial_index() {
                    vars[i]
                } else if *v == Var::T {
                    vars[TIME_SLOT]
                } else {
                    v.param_index()
                        .map(|i| params[i])
                        .unwrap_or(f64::NAN)
                }
            }
            Op::Neg(a) => -regs[*a],
            Op::Add(a, b) => regs[*a] + regs[*b],
            Op::Sub(a, b) => regs[*a] - regs[*b],
            Op::Mul(a, b) => regs[*a] * regs[*b],
            Op::Div(a, b) => regs[*a] / regs[*b],
            Op::Pow(a, b) => regs[*a].powf(regs[*b]),
            Op::Rem(a, b) => regs[*a] % regs[*b],
            Op::Call(f, args) => {
                let a = |i: usize| regs[args[i]];
                match f {
                    Func::Sin => a(0).sin(),
                    Func::Cos => a(0).cos(),
                    Func::Tan => a(0).tan(),
                    Func::Asin => a(0).asin(),
                    Func::Acos => a(0).acos(),
                    Func::Atan => a(0).atan(),
                    Func::Sinh => a(0).sinh(),
                    Func::Cosh => a(0).cosh(),
                    Func::Tanh => a(0).tanh(),
                    Func::Sqrt => a(0).sqrt(),
                    Func::Abs => a(0).abs(),
                    Func::Exp => a(0).exp(),
                    Func::Ln => a(0).ln(),
                    Func::Log10 => a(0).log10(),
                    Func::Floor => a(0).floor(),
                    Func::Ceil => a(0).ceil(),
                    Func::Sign => a(0).signum(),
                    Func::Min => a(0).min(a(1)),
                    Func::Max => a(0).max(a(1)),
                    Func::Mod => a(0) % a(1),
                }
            }
        };
        regs.push(v);
    }
    regs[p.result]
}

/// Backwards-compatible evaluator for the original `x, y, z, t` signature.
/// Hidden dimensions default to zero.
pub fn eval_program(p: &Program, xyz_t: [f64; 4], params: &[f64; 8]) -> f64 {
    let vars: Vars = [
        xyz_t[0], xyz_t[1], xyz_t[2], 0.0, 0.0, 0.0, xyz_t[3],
    ];
    eval_program_nd(p, &vars, params)
}

/// Build a full evaluation point from the familiar 3D arguments plus slices.
pub fn vars_at(
    x: f64,
    y: f64,
    z: f64,
    w: f64,
    q: f64,
    r: f64,
    t: f64,
) -> Vars {
    [x, y, z, w, q, r, t]
}

/// Rotate a 4D point in the XW, YW and ZW planes, in that order.
pub fn rotate4(x: f64, y: f64, z: f64, w: f64, angles: [f64; 3]) -> [f64; 4] {
    let (ca, sa) = (angles[0].cos(), angles[0].sin());
    let (x1, w1) = (x * ca - w * sa, x * sa + w * ca);
    let (cb, sb) = (angles[1].cos(), angles[1].sin());
    let (y1, w2) = (y * cb - w1 * sb, y * sb + w1 * cb);
    let (cc, sc) = (angles[2].cos(), angles[2].sin());
    let (z1, w3) = (z * cc - w2 * sc, z * sc + w2 * cc);
    [x1, y1, z1, w3]
}

/// Project a rotated 4D point into 3D with a simple perspective divide.
pub fn project4(x: f64, y: f64, z: f64, w: f64, angles: [f64; 3], depth: f64) -> [f64; 3] {
    let [rx, ry, rz, rw] = rotate4(x, y, z, w, angles);
    let denom = (depth - rw).max(depth * 0.15);
    let scale = depth / denom;
    [rx * scale, ry * scale, rz * scale]
}

pub fn param_names(c: &Compiled) -> Vec<char> {
    let mut out = Vec::new();
    for op in &c.program.ops {
        if let Op::Var(v) = op {
            if v.param_index().is_some() {
                let ch = v.name().chars().next().unwrap();
                if !out.contains(&ch) {
                    out.push(ch);
                }
            }
        }
    }
    out
}

pub fn eval_at(c: &Compiled, x: f64, y: f64, z: f64, t: f64, params: &[f64; 8]) -> f64 {
    eval_program(&c.program, [x, y, z, t], params)
}

/// Evaluate a compiled expression at a full N-D point.
pub fn eval_at_nd(c: &Compiled, vars: &Vars, params: &[f64; 8]) -> f64 {
    eval_program_nd(&c.program, vars, params)
}

impl fmt::Display for Compiled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?} ({} ops)", self.kind, self.program.ops.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(src: &str, x: f64, y: f64, z: f64) -> f64 {
        let c = compile(src).unwrap();
        eval_at(&c, x, y, z, 0.0, &[0.0; 8])
    }

    #[test]
    fn arithmetic_and_implicit_mul() {
        assert!((ev("z=2x+3", 2.0, 0.0, 0.0) - 7.0).abs() < 1e-12);
        assert!((ev("z=x^2", 3.0, 0.0, 0.0) - 9.0).abs() < 1e-12);
        assert!((ev("z=2x^2", 3.0, 0.0, 0.0) - 18.0).abs() < 1e-12);
    }

    #[test]
    fn functions() {
        let v = ev("z=sin(x)cos(y)", std::f64::consts::FRAC_PI_2, 0.0, 0.0);
        assert!((v - 1.0).abs() < 1e-12);
        assert!((ev("z=sqrt(16)", 0.0, 0.0, 0.0) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn latex() {
        let c = compile(r"z=\sin\left(x\right)\cos\left(y\right)+\frac{1}{2}").unwrap();
        let v = eval_at(&c, std::f64::consts::FRAC_PI_2, 0.0, 0.0, 0.0, &[0.0; 8]);
        assert!((v - 1.5).abs() < 1e-12);
        let c = compile(r"z=\sqrt{9}").unwrap();
        assert!((eval_at(&c, 0.0, 0.0, 0.0, 0.0, &[0.0; 8]) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn rewrites_axis_function_lhs() {
        let c = compile("Y(x) = exp(-x^2)").unwrap();
        assert_eq!(c.kind, SurfaceKind::ExplicitY);
        let curve = compile_2d("Y(x) = exp(-x^2)").unwrap();
        assert_eq!(curve.kind, CurveKind::ExplicitY);
        let x: f64 = 2.0;
        let y = (-x * x).exp();
        assert!(eval_at(&c, x, y, 0.0, 0.0, &[0.0; 8]).abs() < 1e-12);

        let c = compile("Z(x,y) = x^2 + y^2").unwrap();
        assert_eq!(c.kind, SurfaceKind::ExplicitZ);
        assert!((eval_at(&c, 3.0, 4.0, 25.0, 0.0, &[0.0; 8]) - 25.0).abs() < 1e-12);

        // A product that merely starts with an axis letter is not a definition.
        let c = compile("x(y+1) = 5").unwrap();
        assert_eq!(c.kind, SurfaceKind::Implicit);
    }

    #[test]
    fn strips_display_math_delimiters() {
        let c = compile(r"\[ z = x \]").unwrap();
        assert!((eval_at(&c, 2.0, 0.0, 0.0, 0.0, &[0.0; 8]) - 2.0).abs() < 1e-12);
        let c = compile(r"y = \(x^2\)").unwrap();
        assert_eq!(c.kind, SurfaceKind::ExplicitY);
    }

    #[test]
    fn kinds() {
        assert_eq!(compile("z=x+y").unwrap().kind, SurfaceKind::ExplicitZ);
        assert_eq!(
            compile("x^2+y^2+z^2=1").unwrap().kind,
            SurfaceKind::Implicit
        );
        assert_eq!(compile("y=x+z").unwrap().kind, SurfaceKind::ExplicitY);
        assert!(compile("a=2").unwrap().param.is_some());
    }

    #[test]
    fn params() {
        let c = compile("z=a*x").unwrap();
        assert!((eval_at(&c, 2.0, 0.0, 0.0, 0.0, &[3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) - 6.0).abs() < 1e-12);
    }

    #[test]
    fn unary_minus_and_power_precedence() {
        assert!((ev("z=-2^2", 0.0, 0.0, 0.0) + 4.0).abs() < 1e-12);
        assert!((ev("z=(-2)^2", 0.0, 0.0, 0.0) - 4.0).abs() < 1e-12);
        assert!((ev("z=2^3^2", 0.0, 0.0, 0.0) - 512.0).abs() < 1e-12);
        assert!((ev("z=2^-2", 0.0, 0.0, 0.0) - 0.25).abs() < 1e-12);
        assert!((ev("z=-x^2", 2.0, 0.0, 0.0) + 4.0).abs() < 1e-12);
    }

    #[test]
    fn implicit_multiplication_and_identifiers() {
        assert!((ev("z=xy", 2.0, 3.0, 0.0) - 6.0).abs() < 1e-12);
        assert!((ev("z=sinx", std::f64::consts::FRAC_PI_2, 0.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((ev("z=2e-3", 0.0, 0.0, 0.0) - 0.002).abs() < 1e-15);
        assert!((ev("z=e^x", 0.0, 0.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((ev("z=exp(x)", 0.0, 0.0, 0.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn squared_function_notation() {
        let v = ev("z=sin^2(x)", std::f64::consts::FRAC_PI_2, 0.0, 0.0);
        assert!((v - 1.0).abs() < 1e-12);
        let v = ev("z=sin(x)^2", std::f64::consts::FRAC_PI_2, 0.0, 0.0);
        assert!((v - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rejects_missing_closing_delimiters() {
        let err = compile("z=(x+1").unwrap_err();
        assert!(err.contains("')'"), "error was {err}");
        let err = compile("z=sin(x").unwrap_err();
        assert!(err.contains("')'"), "error was {err}");
        assert!(compile("z=(x+1))").is_err());
    }

    #[test]
    fn rejects_unknown_or_unclosed_latex() {
        let err = compile(r"z=\unknown{x}").unwrap_err();
        assert!(err.contains("unknown LaTeX command"), "error was {err}");
        let err = compile(r"z=\frac{1}{2").unwrap_err();
        assert!(err.contains("unclosed"), "error was {err}");
        assert!(compile(r"z=\frac{1}{2}").is_ok());
        assert!(compile(r"z=\sin\left(x\right)").is_ok());
    }
}

// ---------------------------------------------------------------------------
// Restrictions, parametric surfaces and vector fields
// ---------------------------------------------------------------------------

/// Split a trailing restriction block `\{ ... \}` from an expression.
pub fn split_restriction(src: &str) -> (String, Option<String>) {
    let trimmed = src.trim_end();
    if !trimmed.ends_with('}') {
        return (trimmed.to_string(), None);
    }
    // The restriction marker is `\{`; TeX fractions use `{` directly.
    if let Some(pos) = trimmed.rfind("\\{") {
        let mut inner = trimmed[pos + 2..trimmed.len() - 1].trim();
        if let Some(stripped) = inner.strip_suffix('\\') {
            inner = stripped.trim_end();
        }
        let main = trimmed[..pos].trim().to_string();
        if !main.is_empty() && !inner.is_empty() {
            return (main, Some(inner.to_string()));
        }
    }
    (trimmed.to_string(), None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
}

#[derive(Clone, Debug)]
pub struct Comparison {
    pub left: Program,
    pub op: Cmp,
    pub right: Program,
}

#[derive(Clone, Debug, Default)]
pub struct Condition {
    pub comparisons: Vec<Comparison>,
}

fn compile_side(src: &str) -> Result<Program, String> {
    let c = compile(src.trim())?;
    Ok(c.program)
}

/// Split `src` on `sep` at parenthesis depth zero.
pub fn split_top_level(src: &str, sep: &str) -> Vec<String> {
    split_top_bytes(src, sep)
}

fn split_top_bytes(src: &str, sep: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut start = 0usize;
    let b = src.as_bytes();
    let s = sep.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        match b[i] {
            b'(' | b'{' | b'[' => depth += 1,
            b')' | b'}' | b']' => depth -= 1,
            _ => {}
        }
        if depth == 0 && i + s.len() <= b.len() && &b[i..i + s.len()] == s {
            out.push(src[start..i].to_string());
            i += s.len();
            start = i;
            continue;
        }
        i += 1;
    }
    out.push(src[start..].to_string());
    out
}

fn find_comparisons(clause: &str) -> Result<Vec<(String, Cmp, String)>, String> {
    let b = clause.as_bytes();
    let mut depth = 0i32;
    let mut parts: Vec<String> = Vec::new();
    let mut ops: Vec<Cmp> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c == b'(' || c == b'{' || c == b'[' {
            depth += 1;
        } else if c == b')' || c == b'}' || c == b']' {
            depth -= 1;
        } else if depth == 0 {
            let op = if i + 1 < b.len() && b[i + 1] == b'=' {
                match c {
                    b'<' => Some(Cmp::Le),
                    b'>' => Some(Cmp::Ge),
                    b'=' => Some(Cmp::Eq),
                    _ => None,
                }
            } else {
                match c {
                    b'<' => Some(Cmp::Lt),
                    b'>' => Some(Cmp::Gt),
                    _ => None,
                }
            };
            if let Some(op) = op {
                parts.push(clause[start..i].to_string());
                ops.push(op);
                i += if (c == b'<' || c == b'>') && i + 1 < b.len() && b[i + 1] == b'=' {
                    2
                } else if c == b'=' && i + 1 < b.len() && b[i + 1] == b'=' {
                    2
                } else {
                    1
                };
                start = i;
                continue;
            }
        }
        i += 1;
    }
    if ops.is_empty() {
        return Err("restriction has no comparison".into());
    }
    parts.push(clause[start..].to_string());
    if parts.len() != ops.len() + 1 {
        return Err("malformed restriction".into());
    }
    let mut out = Vec::new();
    for k in 0..ops.len() {
        let a = parts[k].trim();
        let b = parts[k + 1].trim();
        if a.is_empty() || b.is_empty() {
            return Err("malformed restriction".into());
        }
        out.push((a.to_string(), ops[k], b.to_string()));
    }
    Ok(out)
}

/// Compile a restriction such as `-2 < x < 2` or
/// `x^2 + y^2 < 4` (clauses joined by `&&` / `\land`).
pub fn compile_condition(src: &str) -> Result<Condition, String> {
    let mut cond = Condition::default();
    let clauses = split_top_bytes(src, "&&");
    let clauses = clauses
        .into_iter()
        .flat_map(|c| split_top_bytes(&c, "\\land"))
        .collect::<Vec<_>>();
    for clause in clauses {
        for (a, op, b) in find_comparisons(clause.trim())? {
            cond.comparisons.push(Comparison {
                left: compile_side(&a)?,
                op,
                right: compile_side(&b)?,
            });
        }
    }
    if cond.comparisons.is_empty() {
        return Err("empty restriction".into());
    }
    Ok(cond)
}

/// Replace the parametric variables u/v by x/y (whole identifiers only) so the
/// normal parser can be reused.
fn map_uv(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            match word.as_str() {
                "u" => out.push('x'),
                "v" => out.push('y'),
                _ => out.push_str(&word),
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

fn compile_uv(src: &str) -> Result<Program, String> {
    let mapped = map_uv(src);
    let c = compile(&mapped)?;
    Ok(c.program)
}

#[derive(Clone, Debug)]
pub struct Parametric {
    pub x: Program,
    pub y: Program,
    pub z: Program,
    /// Optional coordinates 4..6 for an N-D parametric surface.
    pub w: Option<Program>,
    pub q: Option<Program>,
    pub r: Option<Program>,
}

/// Parse `(x, y, z[, w]) = (f(u,v), g(u,v), h(u,v)[, k(u,v)])`.
/// The lhs tuple is optional.
pub fn compile_parametric(src: &str) -> Result<Parametric, String> {
    let mut s = src.trim();
    // Strip an optional `(x,y,z) =` prefix.
    if s.starts_with('(') {
        if let Some(close) = matching_paren(s, 0) {
            let rest = s[close + 1..].trim_start();
            if let Some(rhs) = rest.strip_prefix('=') {
                s = rhs.trim();
            }
        }
    }
    if !(s.starts_with('(') && s.ends_with(')')) {
        return Err("parametric surface needs 3 to 6 components".into());
    }
    let inner = &s[1..s.len() - 1];
    let parts = split_top_bytes(inner, ",");
    if !(3..=6).contains(&parts.len()) {
        return Err(format!(
            "parametric surface needs 3 to 6 components, got {}",
            parts.len()
        ));
    }
    Ok(Parametric {
        x: compile_uv(&parts[0])?,
        y: compile_uv(&parts[1])?,
        z: compile_uv(&parts[2])?,
        w: parts.get(3).map(|s| compile_uv(s)).transpose()?,
        q: parts.get(4).map(|s| compile_uv(s)).transpose()?,
        r: parts.get(5).map(|s| compile_uv(s)).transpose()?,
    })
}

pub fn matching_paren(s: &str, start: usize) -> Option<usize> {
    let b = s.as_bytes();
    let mut depth = 0i32;
    for (i, c) in b.iter().enumerate().skip(start) {
        match c {
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
    }
    None
}

#[derive(Clone, Debug)]
pub struct VectorField {
    pub x: Program,
    pub y: Program,
    pub z: Program,
}

/// Parse `field = (Fx, Fy, Fz)`.
pub fn compile_vector(src: &str) -> Result<VectorField, String> {
    let s = src.trim();
    let lower = s.to_ascii_lowercase();
    let rhs = if lower.starts_with("field") {
        let rest = &s[5..];
        let rest = rest.trim_start();
        rest.strip_prefix('=').unwrap_or(rest).trim()
    } else {
        return Err("vector field needs the form field = (Fx, Fy, Fz)".into());
    };
    if !(rhs.starts_with('(') && rhs.ends_with(')')) {
        return Err("vector field needs a 3-component tuple".into());
    }
    let inner = &rhs[1..rhs.len() - 1];
    let parts = split_top_bytes(inner, ",");
    if parts.len() != 3 {
        return Err(format!(
            "vector field needs 3 components, got {}",
            parts.len()
        ));
    }
    Ok(VectorField {
        x: compile_side(&parts[0])?,
        y: compile_side(&parts[1])?,
        z: compile_side(&parts[2])?,
    })
}

#[cfg(test)]
mod advanced_tests {
    use super::*;

    #[test]
    fn restriction_split() {
        let (main, cond) = split_restriction("z=\\sin(x)\\{-2<x<2\\}");
        assert_eq!(main, "z=\\sin(x)");
        assert_eq!(cond.as_deref(), Some("-2<x<2"));
        let (main, cond) = split_restriction("z=\\frac{1}{2}");
        assert_eq!(main, "z=\\frac{1}{2}");
        assert!(cond.is_none());
    }

    #[test]
    fn condition_compiles() {
        let c = compile_condition("-2 < x < 2").expect("chain");
        assert_eq!(c.comparisons.len(), 2);
        let c = compile_condition("x^2+y^2 < 4 && z > 0").expect("and");
        assert_eq!(c.comparisons.len(), 2);
    }

    #[test]
    fn fourth_dimension_slices() {
        let c = compile("x^2+y^2+z^2+w^2=1").expect("hypersphere");
        assert!(c.uses[3], "w must be reported as used");
        assert!(!c.uses[TIME_SLOT], "t must not be reported as used");
        let at_unit = eval_at_nd(
            &c,
            &vars_at(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            &[0.0; 8],
        );
        assert!(at_unit.abs() < 1e-12, "on-sphere value {at_unit}");
        let sliced = eval_at_nd(
            &c,
            &vars_at(0.0, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0),
            &[0.0; 8],
        );
        assert!((sliced + 0.64).abs() < 1e-12, "w slice value {sliced}");
    }

    #[test]
    fn parametric_compiles() {
        let p = compile_parametric("(x,y,z) = (u*cos(v), u*sin(v), v)").expect("parametric");
        let u = 2.0;
        let v = 1.0;
        let x = eval_program(&p.x, [u, v, 0.0, 0.0], &[0.0; 8]);
        let y = eval_program(&p.y, [u, v, 0.0, 0.0], &[0.0; 8]);
        let z = eval_program(&p.z, [u, v, 0.0, 0.0], &[0.0; 8]);
        assert!((x - 2.0 * v.cos()).abs() < 1e-9, "x={x}");
        assert!((y - 2.0 * v.sin()).abs() < 1e-9, "y={y}");
        assert!((z - 1.0).abs() < 1e-9, "z={z}");
    }

    #[test]
    fn vector_compiles() {
        let f = compile_vector("field = (-y, x, 0)").expect("field");
        let x = eval_program(&f.x, [1.0, 2.0, 3.0, 0.0], &[0.0; 8]);
        let y = eval_program(&f.y, [1.0, 2.0, 3.0, 0.0], &[0.0; 8]);
        let z = eval_program(&f.z, [1.0, 2.0, 3.0, 0.0], &[0.0; 8]);
        assert_eq!((x, y, z), (-2.0, 1.0, 0.0));
    }
}

/// Which parameters a program reads.
pub fn program_param_mask(prog: &Program) -> [bool; 8] {
    let mut mask = [false; 8];
    for op in &prog.ops {
        if let Op::Var(v) = op {
            if let Some(i) = v.param_index() {
                mask[i] = true;
            }
        }
    }
    mask
}

// ---------------------------------------------------------------------------
// 2D parametric and polar curves
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve2D {
    Parametric,
    Polar,
}

pub fn compile_value(src: &str) -> Result<Program, String> {
    Ok(compile(src.trim())?.program)
}

/// Detect `(x(t), y(t))` and `r = f(t)` sources for 2D mode.
pub fn classify_2d(src: &str) -> Option<Curve2D> {
    let s = src.trim();
    let lower = s.to_ascii_lowercase();
    if lower.starts_with("r=") || lower.starts_with("r =") {
        return Some(Curve2D::Polar);
    }
    if s.starts_with('(') {
        let close = matching_paren(s, 0)?;
        if close + 1 == s.len() {
            let inner = &s[1..s.len() - 1];
            if split_top_bytes(inner, ",").len() == 2 {
                return Some(Curve2D::Parametric);
            }
        }
    }
    None
}

/// Compile `(f(t), g(t))` into two programs.
pub fn compile_2d_parametric(src: &str) -> Result<(Program, Program), String> {
    let s = src.trim();
    if !(s.starts_with('(') && s.ends_with(')')) {
        return Err("2D parametric curve needs (x(t), y(t))".into());
    }
    let inner = &s[1..s.len() - 1];
    let parts = split_top_bytes(inner, ",");
    if parts.len() != 2 {
        return Err("2D parametric curve needs 2 components".into());
    }
    Ok((compile_value(&parts[0])?, compile_value(&parts[1])?))
}

/// Compile `r = f(t)` into the radius program.
pub fn compile_2d_polar(src: &str) -> Result<Program, String> {
    let s = src.trim();
    let lower = s.to_ascii_lowercase();
    let rest = if lower.starts_with("r =") {
        &s[3..]
    } else if lower.starts_with("r=") {
        &s[2..]
    } else {
        return Err("polar curve needs r = f(t)".into());
    };
    compile_value(rest)
}

#[derive(Clone, Debug)]
pub struct Inequality {
    pub left: String,
    pub op: Cmp,
    pub right: String,
}

/// Split a single top-level comparison such as `y < sin(x)`, ignoring a
/// trailing restriction block. Chained comparisons return `None`.
pub fn split_inequality(src: &str) -> Option<Inequality> {
    let (main, _) = split_restriction(src);
    let cmps = find_comparisons(main.trim()).ok()?;
    if cmps.len() != 1 {
        return None;
    }
    let (left, op, right) = cmps.into_iter().next()?;
    Some(Inequality { left, op, right })
}
