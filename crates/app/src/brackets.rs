//! Bracket matching for the raw expression editor.
//!
//! The editor works on character indices (as egui's text cursor does), so the
//! analysis is deliberately based on `char` positions rather than bytes.

fn is_open(c: char) -> bool {
    matches!(c, '(' | '[' | '{')
}

fn is_close(c: char) -> bool {
    matches!(c, ')' | ']' | '}')
}

fn is_bracket(c: char) -> bool {
    is_open(c) || is_close(c)
}

fn closes(open: char, close: char) -> bool {
    matches!(
        (open, close),
        ('(', ')') | ('[', ']') | ('{', '}')
    )
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Analysis {
    /// For each character, the matching partner index when it is a bracket
    /// with a valid partner.
    pub matches: Vec<Option<usize>>,
    /// Brackets without a valid partner, sorted by position.
    pub unmatched: Vec<usize>,
}

/// Match brackets with a stack.
///
/// Mismatched types are reported as unmatched rather than silently paired.
/// LaTeX restriction braces (`\{ ... \}`) and fraction braces take part in the
/// scan like ordinary braces.
pub fn analyze(text: &str) -> Analysis {
    let chars: Vec<char> = text.chars().collect();
    let mut matches = vec![None; chars.len()];
    let mut unmatched = Vec::new();
    let mut stack: Vec<(char, usize)> = Vec::new();

    for (i, &c) in chars.iter().enumerate() {
        if is_open(c) {
            stack.push((c, i));
        } else if is_close(c) {
            match stack.last().copied() {
                Some((open, j)) if closes(open, c) => {
                    stack.pop();
                    matches[i] = Some(j);
                    matches[j] = Some(i);
                }
                _ => unmatched.push(i),
            }
        }
    }
    for (_, i) in stack {
        unmatched.push(i);
    }
    unmatched.sort_unstable();
    Analysis { matches, unmatched }
}

/// The bracket next to the caret: the one after the caret, else the one before.
pub fn caret_bracket(text: &str, caret: usize) -> Option<usize> {
    let chars: Vec<char> = text.chars().collect();
    if caret < chars.len() && is_bracket(chars[caret]) {
        return Some(caret);
    }
    if caret > 0 {
        let before = caret - 1;
        if before < chars.len() && is_bracket(chars[before]) {
            return Some(before);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_nested_brackets() {
        let text = "(a[b]{c})";
        let a = analyze(text);
        assert!(a.unmatched.is_empty());
        for (i, ch) in text.chars().enumerate() {
            if is_bracket(ch) {
                assert!(a.matches[i].is_some(), "bracket {i} unmatched");
            }
        }
    }

    #[test]
    fn flags_extra_closing_bracket() {
        let text = "y = exp(-(e^2)/2/sigma^2/))";
        let a = analyze(text);
        let chars: Vec<char> = text.chars().collect();
        let extra = text.chars().count() - 1;
        assert_eq!(chars[extra], ')');
        assert!(a.unmatched.contains(&extra), "unmatched: {:?}", a.unmatched);
    }

    #[test]
    fn flags_missing_closing_bracket() {
        let text = "sin(x";
        let a = analyze(text);
        assert_eq!(a.unmatched, vec![3]);
    }

    #[test]
    fn flags_mismatched_types() {
        let a = analyze("([)]");
        // The closing ')' cannot pair with '[', and '(' is left open.
        assert!(a.unmatched.contains(&2));
        assert!(a.unmatched.contains(&0));
        assert_eq!(a.matches[1], Some(3));
    }

    #[test]
    fn matches_latex_restriction_braces() {
        let a = analyze(r"z=\sin(x)\{-2<x<2\}");
        assert!(a.unmatched.is_empty(), "unmatched: {:?}", a.unmatched);
    }

    #[test]
    fn flags_extra_parens_in_gaussian() {
        let a = analyze(r"y = \exp(-(x^2)/(2\sigma^2)))");
        assert_eq!(a.unmatched.len(), 1, "unmatched: {:?}", a.unmatched);
    }

    #[test]
    fn display_math_formula_is_balanced() {
        let text = "\\[\nY(x) =\n\\exp\\left(-\n\\frac{x^{2}}{2\\sigma^{2}}\\right)\n\\]";
        let a = analyze(text);
        assert!(a.unmatched.is_empty(), "unmatched: {:?}", a.unmatched);
    }

    #[test]
    fn caret_prefers_bracket_after_cursor() {
        let text = "sin(x)";
        assert_eq!(caret_bracket(text, 3), Some(3)); // before '('
        assert_eq!(caret_bracket(text, 4), Some(3)); // just after '('
        assert_eq!(caret_bracket(text, 0), None);
        assert_eq!(caret_bracket(text, text.chars().count()), Some(5));
    }
}
