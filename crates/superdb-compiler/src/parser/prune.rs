//! Drops the function and operator declarations a program can't reach
//! before it is parsed.  (Not in Go: an optimization of this engine.)
//!
//! A library included with `-I`, or sent ahead of a query, may declare
//! hundreds of functions of which a query calls a few; parsing them all
//! costs most of the time of a small query.  Here each source text is
//! scanned once (strings, comments and brackets only, no grammar) and
//! cut into top-level items: `fn` and `op` declarations whose body is a
//! bracketed `( ... )` ending its line, and everything else.  Everything
//! else is kept and its identifiers are the roots; a declaration is kept
//! if its name is among the identifiers of what is kept, transitively.
//! The text of a dropped declaration is removed but its line breaks are
//! kept, as are comments' line breaks, so every kept line keeps its line
//! number and (outside block comments) its columns.
//!
//! The identifiers of an item are all its words outside comments,
//! strings included, so a name used anywhere in kept code keeps the
//! declarations of that name: pruning can't change what a name refers
//! to.  If the scan finds unbalanced brackets or an unterminated string
//! or comment, nothing is pruned.
//!
//! Syntax errors stay Go's: the caller parses the full text if the pruned
//! text doesn't parse, and prunes only declarations known to parse (see
//! `parser::parse_pruned`, which keeps the hashes of those it has parsed).

use std::collections::{HashMap, HashSet};

/// The texts with the unreachable declarations removed, and the texts of
/// the declarations removed, or `None` if nothing would be removed (or a
/// text couldn't be scanned).
pub fn prune(texts: &[String]) -> Option<(Vec<String>, Vec<&str>)> {
    let scans: Vec<Scan> = texts.iter().map(|t| scan(t)).collect::<Option<_>>()?;
    // The declarations of each name, and the roots.
    let mut by_name: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
    let mut todo: Vec<&str> = Vec::new();
    for (t, s) in scans.iter().enumerate() {
        for (i, item) in s.items.iter().enumerate() {
            match &item.name {
                Some(n) => by_name.entry(n.as_str()).or_default().push((t, i)),
                None => todo.extend(item.idents.iter().map(String::as_str)),
            }
        }
    }
    if by_name.is_empty() {
        return None;
    }
    let mut kept: HashSet<(usize, usize)> = HashSet::new();
    let mut seen: HashSet<&str> = HashSet::new();
    while let Some(id) = todo.pop() {
        if !seen.insert(id) {
            continue;
        }
        for &(t, i) in by_name.get(id).map(Vec::as_slice).unwrap_or(&[]) {
            if kept.insert((t, i)) {
                todo.extend(scans[t].items[i].idents.iter().map(String::as_str));
            }
        }
    }
    let ndecls: usize = by_name.values().map(Vec::len).sum();
    if kept.len() == ndecls {
        return None;
    }
    let mut removed = Vec::new();
    let out = texts
        .iter()
        .zip(&scans)
        .enumerate()
        .map(|(t, (text, s))| {
            // The ranges to cut: the declarations dropped, and the comments
            // elsewhere (block comments leave a space).
            let mut cuts: Vec<(usize, usize, bool)> = Vec::new();
            for (i, item) in s.items.iter().enumerate() {
                if item.name.is_some() && !kept.contains(&(t, i)) {
                    cuts.push((item.start, item.end, false));
                    removed.push(&text[item.start..item.end]);
                }
            }
            let dropped = cuts.clone();
            let mut d = 0;
            for &(a, e) in &s.comments {
                while d < dropped.len() && dropped[d].1 <= a {
                    d += 1;
                }
                if d < dropped.len() && dropped[d].0 <= a {
                    continue;
                }
                cuts.push((a, e, text[a..].starts_with("/*")));
            }
            cuts.sort_unstable();
            let mut out = String::with_capacity(text.len() / 4);
            let mut pos = 0;
            for (a, e, space) in cuts {
                out.push_str(&text[pos..a]);
                push_breaks(&mut out, &text[a..e], space);
                pos = e;
            }
            out.push_str(&text[pos..]);
            out
        })
        .collect();
    Some((out, removed))
}

/// The line breaks of `s` (and a space for a block comment, which may
/// separate two tokens).
fn push_breaks(out: &mut String, s: &str, space: bool) {
    if space {
        out.push(' ');
    }
    for c in s.chars() {
        if c == '\n' {
            out.push('\n');
        }
    }
}

/// A top-level item of a source text: a declaration (with its name) or
/// the text between declarations (no name).
struct Item {
    start: usize,
    end: usize,
    name: Option<String>,
    idents: Vec<String>,
}

struct Scan {
    items: Vec<Item>,
    /// The comments, `[start, end)`, without the line break that ends a
    /// `--` comment.
    comments: Vec<(usize, usize)>,
}

/// Where a declaration being scanned is: before its colon, or in its body.
#[derive(PartialEq)]
enum Decl {
    None,
    BeforeColon,
    AfterColon,
    InBody,
}

fn scan(text: &str) -> Option<Scan> {
    let b = text.as_bytes();
    let n = b.len();
    let mut items = Vec::new();
    let mut comments = Vec::new();
    let mut depth: i64 = 0;
    let mut i = 0;
    let mut line_start = true;
    // The item being scanned.
    let mut start = 0;
    let mut name: Option<String> = None;
    let mut idents: Vec<String> = Vec::new();
    let mut decl = Decl::None;
    let close = |items: &mut Vec<Item>, start: usize, end: usize, name, idents| {
        if end > start {
            items.push(Item {
                start,
                end,
                name,
                idents,
            });
        }
    };
    while i < n {
        let c = b[i];
        if line_start
            && depth == 0
            && decl == Decl::None
            && let Some((nm, after)) = decl_start(text, i)
        {
            close(&mut items, start, i, None, std::mem::take(&mut idents));
            start = i;
            name = Some(nm);
            decl = Decl::BeforeColon;
            i = after;
            line_start = false;
            continue;
        }
        line_start = false;
        match c {
            b'\n' => {
                line_start = true;
                i += 1;
            }
            b'-' if b.get(i + 1) == Some(&b'-') => {
                let e = text[i..].find('\n').map_or(n, |k| i + k);
                comments.push((i, e));
                i = e;
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                let e = text[i + 2..].find("*/").map(|k| i + 2 + k + 2)?;
                comments.push((i, e));
                i = e;
            }
            b'"' | b'\'' | b'`' => {
                let e = string_end(b, i)?;
                words(&text[i + 1..e - 1], &mut idents);
                i = e;
            }
            b'(' | b'[' | b'{' => {
                depth += 1;
                if decl == Decl::AfterColon {
                    decl = if c == b'(' { Decl::InBody } else { Decl::None };
                    if decl == Decl::None {
                        // Not a bracketed body: kept as other text.
                        name = None;
                    }
                }
                i += 1;
            }
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth < 0 {
                    return None;
                }
                i += 1;
                if depth == 0 && decl == Decl::InBody {
                    // The body ends the declaration if nothing but space
                    // and a comment follows on its line, and the next
                    // line that isn't blank doesn't continue it.
                    if !ends_decl(text, i) {
                        name = None;
                    }
                    close(
                        &mut items,
                        start,
                        i,
                        name.take(),
                        std::mem::take(&mut idents),
                    );
                    start = i;
                    decl = Decl::None;
                }
            }
            b':' if depth == 0 && decl == Decl::BeforeColon => {
                decl = Decl::AfterColon;
                i += 1;
            }
            c if is_word(c) => {
                let e = (i..n).find(|&k| !is_word(b[k])).unwrap_or(n);
                if !c.is_ascii_digit() {
                    idents.push(text[i..e].to_string());
                }
                i = e;
            }
            _ => {
                if decl == Decl::AfterColon && !c.is_ascii_whitespace() {
                    // A body that isn't bracketed.
                    name = None;
                    decl = Decl::None;
                }
                i += 1;
            }
        }
    }
    if depth != 0 || decl != Decl::None {
        return None;
    }
    close(&mut items, start, n, None, idents);
    Some(Scan { items, comments })
}

/// Whether a byte is part of an identifier (any byte of a non-ASCII
/// character counts).
fn is_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'$' || c >= 0x80
}

/// The words of a string's text, as identifiers.
fn words(s: &str, out: &mut Vec<String>) {
    for w in s.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$')) {
        if !w.is_empty() && !w.starts_with(|c: char| c.is_ascii_digit()) {
            out.push(w.to_string());
        }
    }
}

/// The end (one past the closing quote) of the string starting at `i`.
fn string_end(b: &[u8], i: usize) -> Option<usize> {
    let q = b[i];
    let mut k = i + 1;
    while k < b.len() {
        match b[k] {
            b'\\' => k += 2,
            c if c == q => return Some(k + 1),
            _ => k += 1,
        }
    }
    None
}

/// `fn NAME` or `op NAME` at `i` (a line's start): the name and where it
/// ends.
fn decl_start(text: &str, i: usize) -> Option<(String, usize)> {
    let rest = &text[i..];
    if !(rest.starts_with("fn ") || rest.starts_with("op ")) {
        return None;
    }
    let kw = 3;
    let b = rest.as_bytes();
    let mut k = kw;
    while k < b.len() && b[k] == b' ' {
        k += 1;
    }
    let s = k;
    while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_' || b[k] == b'$') {
        k += 1;
    }
    if k == s || b[s].is_ascii_digit() {
        return None;
    }
    Some((rest[s..k].to_string(), i + k))
}

/// Whether a declaration whose body closed just before `i` ends there:
/// only spaces and a `--` comment follow on the line, and the next line
/// that isn't blank starts with neither a space nor an operator that
/// would continue the body.
fn ends_decl(text: &str, i: usize) -> bool {
    let rest = &text[i..];
    let line_end = rest.find('\n').unwrap_or(rest.len());
    let tail = rest[..line_end].trim_start_matches([' ', '\t', '\r']);
    if !(tail.is_empty() || tail.starts_with("--")) {
        return false;
    }
    for line in rest[line_end..].split('\n').skip(1) {
        if line.trim().is_empty() {
            continue;
        }
        return !line.starts_with([' ', '\t'])
            && line.starts_with(|c: char| {
                c.is_ascii_alphabetic() || c == '-' && line.starts_with("--") || c == '_'
            });
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(texts: &[&str]) -> Option<Vec<String>> {
        prune(&texts.iter().map(|s| s.to_string()).collect::<Vec<_>>()).map(|(t, _)| t)
    }

    #[test]
    fn drops_unreached() {
        let lib = "-- lib\nfn a(x): ( b(x) )\nfn b(y): ( y + 1 )\nfn c(z): (\n  z\n)\n";
        let out = p(&[lib, "values a(1)"]).unwrap();
        assert_eq!(out[0], "\nfn a(x): ( b(x) )\nfn b(y): ( y + 1 )\n\n\n\n");
        assert_eq!(out[1], "values a(1)");
    }

    #[test]
    fn keeps_names_in_strings_and_refs() {
        let lib = "fn a(): ( 1 )\nfn b(): ( 2 )\nfn c(): ( 3 )\n";
        let out = p(&[lib, "values map([1], &a), f'{b()}'"]).unwrap();
        assert_eq!(out[0], "fn a(): ( 1 )\nfn b(): ( 2 )\n\n");
    }

    #[test]
    fn nothing_to_drop_or_unscannable() {
        assert!(p(&["fn a(): ( 1 )\n", "values a()"]).is_none());
        assert!(p(&["fn a(): ( 1 \n", "values 1"]).is_none());
        // A body that isn't bracketed, or that the next line continues,
        // is kept as other text.
        assert!(p(&["fn a(): 1\nfn b(): ( 2 )\n  + 1\n", "values 1"]).is_none());
    }

    #[test]
    fn consts_and_ops_in_one_text() {
        let text = "const K = 2\nop o(x): ( values x )\nfn f(): ( K )\nfn g(): ( 1 )\nvalues f()\n";
        let out = p(&[text]).unwrap();
        assert_eq!(out[0], "const K = 2\n\nfn f(): ( K )\n\nvalues f()\n");
    }
}
