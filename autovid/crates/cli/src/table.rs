//! Plain-text tables (the Python CLI used rich's): a title, a header row, a rule, then rows;
//! multi-line cells stack, right-aligned columns pad on the left.

pub fn print(title: &str, cols: &[(&str, bool)], rows: &[Vec<String>]) {
    print!("{}", render(title, cols, rows));
}

fn cell_lines(cell: &str) -> Vec<&str> {
    let lines: Vec<&str> = cell.lines().collect();
    if lines.is_empty() { vec![""] } else { lines }
}

pub fn render(title: &str, cols: &[(&str, bool)], rows: &[Vec<String>]) -> String {
    let widths: Vec<usize> = cols
        .iter()
        .enumerate()
        .map(|(c, (head, _))| {
            rows.iter().flat_map(|r| cell_lines(&r[c])).map(|l| l.chars().count()).fold(head.chars().count(), usize::max)
        })
        .collect();
    let line = |cells: &[&str]| {
        let parts: Vec<String> = cells
            .iter()
            .zip(cols)
            .zip(&widths)
            .map(|((text, (_, right)), &w)| if *right { format!("{text:>w$}") } else { format!("{text:<w$}") })
            .collect();
        format!("{}\n", parts.join("  ").trim_end())
    };
    let mut out = format!("{title}\n");
    out += &line(&cols.iter().map(|c| c.0).collect::<Vec<_>>());
    out += &line(&widths.iter().map(|&w| "-".repeat(w)).collect::<Vec<_>>().iter().map(String::as_str).collect::<Vec<_>>());
    for row in rows {
        let cells: Vec<Vec<&str>> = row.iter().map(|c| cell_lines(c)).collect();
        for k in 0..cells.iter().map(Vec::len).max().unwrap_or(1) {
            out += &line(&cells.iter().map(|c| c.get(k).copied().unwrap_or("")).collect::<Vec<_>>());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn aligns_columns_and_stacks_multiline_cells() {
        let rows = vec![vec!["added".to_string(), "2".to_string(), "a.mp4\nb.mp4".to_string()]];
        let text = super::render("Ingest summary", &[("outcome", false), ("count", true), ("files", false)], &rows);
        assert_eq!(
            text,
            "Ingest summary\noutcome  count  files\n-------  -----  -----\nadded        2  a.mp4\n                b.mp4\n"
        );
    }
}
