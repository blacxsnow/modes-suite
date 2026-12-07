//! Small named-variable expression parser for user-defined systems.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Func {
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Sqrt,
    Exp,
    Ln,
    Log10,
    Abs,
    Floor,
    Ceil,
    Sign,
    Min,
    Max,
}

impl Func {
    fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "sin" => Func::Sin,
            "cos" => Func::Cos,
            "tan" => Func::Tan,
            "asin" => Func::Asin,
            "acos" => Func::Acos,
            "atan" => Func::Atan,
            "sqrt" => Func::Sqrt,
            "exp" => Func::Exp,
            "ln" => Func::Ln,
            "log" => Func::Log10,
            "abs" => Func::Abs,
            "floor" => Func::Floor,
            "ceil" => Func::Ceil,
            "sign" => Func::Sign,
            "min" => Func::Min,
            "max" => Func::Max,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug)]
enum Expr {
    Num(f64),
    Var(String),
    Neg(Box<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
    Call(Func, Vec<Expr>),
}

#[derive(Clone, Debug)]
enum Token {
    Num(f64),
    Ident(String),
    Op(char),
    LParen,
    RParen,
    Comma,
    End,
}

fn lex(src: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || c == '.' {
            let start = i;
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
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i == save + 1 {
                    i = save;
                }
            }
            let text: String = chars[start..i].iter().collect();
            let value: f64 = text
                .parse()
                .map_err(|_| format!("invalid number {text}"))?;
            out.push(Token::Num(value));
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(Token::Ident(chars[start..i].iter().collect()));
            continue;
        }
        match c {
            '(' => out.push(Token::LParen),
            ')' => out.push(Token::RParen),
            ',' => out.push(Token::Comma),
            '+' | '-' | '*' | '/' | '^' => out.push(Token::Op(c)),
            _ => return Err(format!("unexpected character {c:?}")),
        }
        i += 1;
    }
    out.push(Token::End);
    Ok(out)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        self.tokens.get(self.pos).unwrap_or(&Token::End)
    }
    fn next(&mut self) -> Token {
        let t = self.tokens.get(self.pos).cloned().unwrap_or(Token::End);
        self.pos += 1;
        t
    }
    fn expr(&mut self, min_bp: u8) -> Result<Expr, String> {
        let mut lhs = match self.next() {
            Token::Num(n) => Expr::Num(n),
            Token::Ident(name) => {
                if matches!(self.peek(), Token::LParen) {
                    self.next();
                    let f = Func::from_name(&name)
                        .ok_or_else(|| format!("unknown function {name}"))?;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Token::RParen) {
                        loop {
                            args.push(self.expr(0)?);
                            if matches!(self.peek(), Token::Comma) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Token::RParen) {
                        return Err(format!("missing ) after {name}("));
                    }
                    Expr::Call(f, args)
                } else if name == "pi" {
                    Expr::Num(std::f64::consts::PI)
                } else if name == "e" {
                    Expr::Num(std::f64::consts::E)
                } else {
                    Expr::Var(name)
                }
            }
            Token::Op('-') => Expr::Neg(Box::new(self.expr(11)?)),
            Token::Op('+') => self.expr(11)?,
            Token::LParen => {
                let e = self.expr(0)?;
                if !matches!(self.next(), Token::RParen) {
                    return Err("missing )".into());
                }
                e
            }
            t => return Err(format!("unexpected token {t:?}")),
        };
        loop {
            let (op, lbp, rbp) = match self.peek() {
                Token::Op('+') | Token::Op('-') => ('+', 1, 2),
                Token::Op('*') | Token::Op('/') => ('*', 3, 4),
                Token::Op('^') => ('^', 6, 5),
                Token::End | Token::RParen | Token::Comma => break,
                t => return Err(format!("unexpected token {t:?}")),
            };
            if lbp < min_bp {
                break;
            }
            let real = match self.next() {
                Token::Op(c) => c,
                _ => unreachable!(),
            };
            let rhs = self.expr(rbp)?;
            lhs = Expr::Bin(real, Box::new(lhs), Box::new(rhs));
            let _ = op;
        }
        Ok(lhs)
    }
}

#[derive(Clone, Debug)]
enum Compiled {
    Num(f64),
    Var(usize),
    Neg(Box<Compiled>),
    Bin(char, Box<Compiled>, Box<Compiled>),
    Call(Func, Vec<Compiled>),
}

#[derive(Clone, Debug)]
pub struct Expression {
    root: Compiled,
}

impl Expression {
    pub fn compile(src: &str, names: &[String]) -> Result<Self, String> {
        let tokens = lex(src)?;
        let mut parser = Parser { tokens, pos: 0 };
        let ast = parser.expr(0)?;
        if !matches!(parser.peek(), Token::End) {
            return Err("trailing tokens".into());
        }
        fn resolve(e: &Expr, names: &[String]) -> Result<Compiled, String> {
            Ok(match e {
                Expr::Num(n) => Compiled::Num(*n),
                Expr::Var(name) => Compiled::Var(
                    names
                        .iter()
                        .position(|n| n == name)
                        .ok_or_else(|| format!("unknown variable {name}"))?,
                ),
                Expr::Neg(a) => Compiled::Neg(Box::new(resolve(a, names)?)),
                Expr::Bin(op, a, b) => Compiled::Bin(
                    *op,
                    Box::new(resolve(a, names)?),
                    Box::new(resolve(b, names)?),
                ),
                Expr::Call(f, args) => Compiled::Call(
                    *f,
                    args.iter()
                        .map(|a| resolve(a, names))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
            })
        }
        Ok(Self {
            root: resolve(&ast, names)?,
        })
    }

    pub fn eval(&self, values: &[f64]) -> f64 {
        fn go(e: &Compiled, v: &[f64]) -> f64 {
            match e {
                Compiled::Num(n) => *n,
                Compiled::Var(i) => v.get(*i).copied().unwrap_or(f64::NAN),
                Compiled::Neg(a) => -go(a, v),
                Compiled::Bin(op, a, b) => {
                    let a = go(a, v);
                    let b = go(b, v);
                    match op {
                        '+' => a + b,
                        '-' => a - b,
                        '*' => a * b,
                        '/' => a / b,
                        '^' => a.powf(b),
                        _ => f64::NAN,
                    }
                }
                Compiled::Call(f, args) => {
                    let a = |i: usize| go(&args[i], v);
                    match f {
                        Func::Sin => a(0).sin(),
                        Func::Cos => a(0).cos(),
                        Func::Tan => a(0).tan(),
                        Func::Asin => a(0).asin(),
                        Func::Acos => a(0).acos(),
                        Func::Atan => a(0).atan(),
                        Func::Sqrt => a(0).sqrt(),
                        Func::Exp => a(0).exp(),
                        Func::Ln => a(0).ln(),
                        Func::Log10 => a(0).log10(),
                        Func::Abs => a(0).abs(),
                        Func::Floor => a(0).floor(),
                        Func::Ceil => a(0).ceil(),
                        Func::Sign => a(0).signum(),
                        Func::Min => a(0).min(a(1)),
                        Func::Max => a(0).max(a(1)),
                    }
                }
            }
        }
        go(&self.root, values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_named_variables() {
        let names = vec!["theta".to_string(), "omega".to_string(), "g".to_string()];
        let e = Expression::compile("omega + g*sin(theta)", &names).unwrap();
        assert!((e.eval(&[0.5, 2.0, 9.8]) - (2.0 + 9.8 * 0.5_f64.sin())).abs() < 1e-12);
    }

    #[test]
    fn rejects_unknown_variable() {
        let names = vec!["x".to_string()];
        assert!(Expression::compile("x+y", &names).is_err());
    }
}
