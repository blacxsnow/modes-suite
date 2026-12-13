//! Greek-letter parameter aliases.
//!
//! The expression engine has eight single-letter parameters. Greek commands
//! such as `\sigma` are common in formulas, so the app maps each Greek symbol
//! that is not an existing constant or variable onto a free parameter slot.
//! The parameter panel then labels that slot with the Greek symbol, making the
//! mapping visible instead of arbitrary.

use std::collections::BTreeMap;

/// Canonical name, display symbol, accepted command/word aliases.
///
/// `pi` is the existing constant and `tau` is the existing time variable, so
/// they are intentionally not listed here.
const GREEK: &[(&str, char, &[&str])] = &[
    ("alpha", 'α', &["alpha"]),
    ("beta", 'β', &["beta"]),
    ("gamma", 'γ', &["gamma"]),
    ("delta", 'δ', &["delta"]),
    ("epsilon", 'ε', &["epsilon", "varepsilon"]),
    ("zeta", 'ζ', &["zeta"]),
    ("eta", 'η', &["eta"]),
    ("theta", 'θ', &["theta", "vartheta"]),
    ("iota", 'ι', &["iota"]),
    ("kappa", 'κ', &["kappa"]),
    ("lambda", 'λ', &["lambda"]),
    ("mu", 'μ', &["mu"]),
    ("nu", 'ν', &["nu"]),
    ("xi", 'ξ', &["xi"]),
    ("rho", 'ρ', &["rho", "varrho"]),
    ("sigma", 'σ', &["sigma", "varsigma"]),
    ("upsilon", 'υ', &["upsilon"]),
    ("phi", 'φ', &["phi", "varphi"]),
    ("chi", 'χ', &["chi"]),
    ("psi", 'ψ', &["psi"]),
    ("omega", 'ω', &["omega"]),
];

const WORDS: &[&str] = &[
    "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "sqrt", "floor", "ceil",
    "sign", "abs", "exp", "log", "ln", "min", "max", "mod", "pi", "e", "inf", "field",
];

fn lookup(name: &str) -> Option<(&'static str, char)> {
    for &(canonical, symbol, aliases) in GREEK {
        if aliases.contains(&name) {
            return Some((canonical, symbol));
        }
    }
    None
}

fn unicode_lookup(c: char) -> Option<&'static str> {
    GREEK
        .iter()
        .find(|(_, symbol, _)| *symbol == c)
        .map(|(name, _, _)| *name)
}

fn push_unique<'a>(out: &mut Vec<&'a str>, name: &'a str) {
    if !out.contains(&name) {
        out.push(name);
    }
}

/// Greek symbols present in `text`, in first-appearance order.
pub fn symbols_in(text: &str) -> Vec<&'static str> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' {
            i += 1;
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            if start < i {
                let name: String = chars[start..i].iter().collect();
                if let Some((canonical, _)) = lookup(&name) {
                    push_unique(&mut out, canonical);
                }
            }
            continue;
        }
        if let Some(canonical) = unicode_lookup(chars[i]) {
            push_unique(&mut out, canonical);
            i += 1;
            continue;
        }
        if chars[i].is_ascii_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let name: String = chars[start..i].iter().collect();
            if let Some((canonical, _)) = lookup(&name) {
                push_unique(&mut out, canonical);
            }
            continue;
        }
        i += 1;
    }
    out
}

/// Which of the eight parameter letters are used as ordinary parameters.
fn latin_params_in(text: &str, params: &[char; 8]) -> [bool; 8] {
    let mut used = [false; 8];
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' {
            i += 1;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            continue;
        }
        if chars[i].is_ascii_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let name: String = chars[start..i].iter().collect();
            if lookup(&name).is_some() || WORDS.contains(&name.as_str()) {
                continue;
            }
            if name.chars().count() == 1 {
                let ch = name.chars().next().unwrap();
                if let Some(index) = params.iter().position(|p| *p == ch) {
                    used[index] = true;
                }
            }
            continue;
        }
        i += 1;
    }
    used
}

/// Assign each Greek symbol to the lowest-index parameter letter that is not
/// already used as a normal parameter in any source.
pub fn assign(sources: &[&str], params: &[char; 8]) -> BTreeMap<&'static str, char> {
    let mut used = [false; 8];
    for source in sources {
        let mask = latin_params_in(source, params);
        for i in 0..8 {
            used[i] |= mask[i];
        }
    }
    let mut order: Vec<&'static str> = Vec::new();
    for source in sources {
        for name in symbols_in(source) {
            push_unique(&mut order, name);
        }
    }
    let mut aliases = BTreeMap::new();
    for name in order {
        if let Some(index) = (0..params.len()).find(|index| !used[*index]) {
            aliases.insert(name, params[index]);
            used[index] = true;
        }
    }
    aliases
}

/// Replace Greek commands, bare Greek names and Unicode Greek letters with
/// their assigned parameter letters.
pub fn substitute(text: &str, aliases: &BTreeMap<&'static str, char>) -> String {
    if aliases.is_empty() {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '\\' {
            let slash = i;
            i += 1;
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            if start == i {
                out.push(chars[slash]);
                continue;
            }
            let name: String = chars[start..i].iter().collect();
            match lookup(&name).and_then(|(canonical, _)| aliases.get(canonical)) {
                Some(letter) => out.push(*letter),
                None => {
                    out.push('\\');
                    out.push_str(&name);
                }
            }
            continue;
        }
        if let Some(canonical) = unicode_lookup(chars[i]) {
            match aliases.get(canonical) {
                Some(letter) => out.push(*letter),
                None => out.push(chars[i]),
            }
            i += 1;
            continue;
        }
        if chars[i].is_ascii_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                i += 1;
            }
            let name: String = chars[start..i].iter().collect();
            match lookup(&name).and_then(|(canonical, _)| aliases.get(canonical)) {
                Some(letter) => out.push(*letter),
                None => out.push_str(&name),
            }
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Display symbol for a parameter slot, when that slot is a Greek alias.
pub fn symbol_for_slot(aliases: &BTreeMap<&'static str, char>, letter: char) -> Option<char> {
    aliases.iter().find_map(|(name, slot)| {
        if *slot == letter {
            lookup(name).map(|(_, symbol)| symbol)
        } else {
            None
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const PARAMS: [char; 8] = ['a', 'b', 'c', 'd', 'k', 'm', 'n', 'p'];

    #[test]
    fn sigma_gets_a_free_parameter() {
        let src = r"y = \exp(-x^2/(2\sigma^2))";
        let aliases = assign(&[src], &PARAMS);
        assert_eq!(aliases.get("sigma"), Some(&'a'));
        let out = substitute(src, &aliases);
        assert!(out.contains("2a^2"), "{out}");
        assert!(!out.contains("sigma"));
    }

    #[test]
    fn avoids_letters_already_used_as_parameters() {
        let sources = [r"z = a x", r"y = \sigma x"];
        let aliases = assign(&sources, &PARAMS);
        assert_eq!(aliases.get("sigma"), Some(&'b'));
    }

    #[test]
    fn assigns_distinct_slots_in_first_appearance_order() {
        let sources = [r"z = \alpha x + \sigma y"];
        let aliases = assign(&sources, &PARAMS);
        assert_eq!(aliases.get("alpha"), Some(&'a'));
        assert_eq!(aliases.get("sigma"), Some(&'b'));
    }

    #[test]
    fn bare_and_unicode_greek_are_supported() {
        let sources = ["z = sigma x", "y = σ x"];
        let aliases = assign(&sources, &PARAMS);
        assert_eq!(aliases.get("sigma"), Some(&'a'));
        let out = substitute("z = sigma x + σ", &aliases);
        assert_eq!(out, "z = a x + a");
    }

    #[test]
    fn pi_and_tau_are_left_alone() {
        let aliases = assign(&[r"z = \pi + \tau"], &PARAMS);
        assert!(aliases.is_empty());
        let out = substitute(r"z = \pi + \tau", &aliases);
        assert_eq!(out, r"z = \pi + \tau");
    }

    #[test]
    fn symbol_for_slot_reports_the_alias() {
        let aliases = assign(&[r"y = \sigma x"], &PARAMS);
        assert_eq!(symbol_for_slot(&aliases, 'a'), Some('σ'));
        assert_eq!(symbol_for_slot(&aliases, 'b'), None);
    }
}
