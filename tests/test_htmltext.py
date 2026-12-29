"""Policy pins for the shared HTML stripper (spec 33, X7+D10)."""

from __future__ import annotations

from simdref.htmltext import squash, squeeze, strip_html, tidy, unwrap_anchors
from simdref.ingest_catalog import _arm_html_to_text, _arm_live_operation_sections

# The RISC-V description policy: <br> and </p> become newlines, the inline
# markups drop, block containers split lines, everything else drops to a space.
RV_RULES = (
    ("br", (), "\n"),
    ("close", ("p",), "\n\n"),
    ("tags", ("code", "span", "strong", "em"), ""),
    ("tags", ("pre", "div", "section", "article", "ul", "ol", "li"), "\n"),
)


def test_tag_policies_replace_or_drop_by_class():
    assert strip_html("<code>x</code>", RV_RULES, generic=" ", ignorecase=True) == "x"
    assert strip_html("a<br>b", RV_RULES, generic=" ", ignorecase=True) == "a\nb"
    assert strip_html("a</p>b", RV_RULES, generic=" ", ignorecase=True) == "a\n\nb"
    assert strip_html("a<b>b", RV_RULES, generic=" ", ignorecase=True) == "a b"
    assert strip_html("a<B>b", RV_RULES, generic=" ", ignorecase=True) == "a b"
    # A rule names whole tags: <embed> is not <em>.
    assert strip_html("a<embed>b", RV_RULES) == "a<embed>b"
    # A stray < is text, not a tag.
    assert strip_html("a <> b", RV_RULES, generic=" ") == "a <> b"


def test_whitespace_tails_keep_their_site_shapes():
    # tidy: a whitespace run that holds a newline after its first character
    # collapses to one newline, and the tail after that newline stays.
    assert tidy("a \n b") == "a\n b"
    assert tidy("a\n\n\nb") == "a\nb"
    # squeeze keeps two newlines through whitespace noise; only 3+ consecutive
    # newlines collapse.
    assert squeeze("a\n\n \n\nb") == "a\n\n \n\nb"
    assert squeeze("a\n\n\nb") == "a\n\nb"
    assert squash("a\nb") == "a b"


def test_anchor_text_stays_without_the_tag():
    assert unwrap_anchors('x<a href="u">t</a>y') == "xty"


def test_arm_lists_keep_one_line_per_item():
    raw = "<h4>Operation</h4><p>Add:</p><ul><li><code>op1[i]</code></li><li>op2[i]</li></ul><p>Return.</p>"
    section = _arm_live_operation_sections("x", {"x": {"content": raw}})
    assert section == {"ACLE Operation": "Add:\n\nop1[i]\nop2[i]\nReturn."}
    raw = "<p>Given by:</p><dl><dt>rot == 90</dt><dd>r = a;\n</dd><dt>rot == 270</dt><dd>r = b;\n</dd></dl>"
    text = _arm_live_operation_sections("x", {"x": {"content": raw}})["ACLE Operation"]
    assert "rot == 90\nr = a;\n\nrot == 270\nr = b;" in text


def test_arm_placeholders_are_not_tags():
    assert _arm_html_to_text("the lower <imm> bits <i>i</i>") == "the lower <imm> bits i"
    assert _arm_html_to_text("the range [0, <dt>]") == "the range [0, <dt>]"
