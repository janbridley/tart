//! Recover embedded TeX from `MathML`, `MathJax` scripts, and equation images.

use dom_query::{Document, Selection};

/// Replace rendered math with its embedded LaTeX source.
pub(super) fn math_to_text(doc: &Document) -> String {
    // Every rule reduces to "swap this element for ` $tex$ ` plain text".
    let swap = |element: &Selection, tex: &str| {
        let text = doc.tree.new_text(format!(" ${tex}$ "));
        element.replace_with_selection(&text.into());
    };
    let annotation = r#"annotation[encoding="application/x-tex"]"#;
    for wrapper in doc
        .select(
            "span.mwe-math-element, span.katex, mjx-container, span.MathJax, span.math-container",
        )
        .iter()
    {
        let tex = wrapper.select(annotation).first();
        let text = tex.text();
        if !text.trim().is_empty() {
            swap(&wrapper, &text);
        }
    }
    for math in doc.select("math").iter() {
        let annotation = math.select(annotation).first();
        let tex = if annotation.is_empty() {
            math.attr("alttext").unwrap_or_default() // LaTeXML: DLMF, ar5iv
        } else {
            annotation.text()
        };
        if !tex.trim().is_empty() {
            swap(&math, &tex);
        }
    }
    doc.select(r#"script[type^="math/tex"]"#)
        .iter()
        .for_each(|script| swap(&script, &script.text()));
    for img in doc.select("img").iter() {
        let alt = img.attr("alt").unwrap_or_default();
        let class = img.attr("class").unwrap_or_default();
        let src = img.attr("src").unwrap_or_default();
        let math_ish = alt.contains('^')
            || alt.contains('\\')
            || class.contains("latex")
            || class.contains("formula")
            || class.contains("equation")
            || src.contains("latex.php");
        if !alt.trim().is_empty() && math_ish {
            swap(&img, alt.trim());
        }
    }
    doc.html().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_markup_surfaces_its_tex() {
        let source = r#"<annotation encoding="application/x-tex">E=mc^2</annotation>"#;
        for (before, after, removed) in [
            (
                r#"<span class="math-container"><span class="katex"><math>"#,
                r#"</math><span class="katex-html"></span></span></span>"#,
                "katex-html",
            ),
            (
                r#"<span class="mwe-math-element"><math>"#,
                r#"</math><img alt="rendered equation"></span>"#,
                "rendered equation",
            ),
            (
                "<mjx-container><mjx-assistive-mml><math>",
                "</math></mjx-assistive-mml></mjx-container>",
                "mjx-container",
            ),
        ] {
            let output = math_to_text(&Document::from(format!("{before}{source}{after}")));
            assert_eq!(output.matches("$E=mc^2$").count(), 1, "{output}");
            assert!(!output.contains(removed), "{output}");
        }
        for (html, tex) in [
            (
                r#"<math class="ltx_Math" alttext="\alpha+\beta">α+β</math>"#,
                r"$\alpha+\beta$",
            ),
            (r#"<script type="math/tex">\phi(x)</script>"#, r"$\phi(x)$"),
            (
                r#"<img src="/equations/eq1.svg" alt="\sum_{i=1}^n i">"#,
                r"$\sum_{i=1}^n i$",
            ),
            (
                r#"<img src="/latex.php?latex=x" class="latex" alt="{x>y}">"#,
                "${x&gt;y}$",
            ),
        ] {
            let output = math_to_text(&Document::from(html));
            assert!(output.contains(tex), "{output}");
        }
    }

    #[test]
    fn markup_without_tex_passes_through() {
        let html = r#"<p>plain prose</p><pre><code>a = b</code></pre>
            <span class="math-container">$\frac{a}{b}$</span>
            <img src="/logo.png" alt="logo"><math><mi>x</mi></math>"#;
        let output = math_to_text(&Document::from(html));
        for content in [
            "plain prose",
            "a = b",
            r"$\frac{a}{b}$",
            r#"alt="logo""#,
            "<mi>x</mi>",
        ] {
            assert!(output.contains(content), "{output}");
        }
        assert_eq!(output.matches('$').count(), 2, "{output}");
    }
}
