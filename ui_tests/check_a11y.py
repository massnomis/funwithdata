#!/usr/bin/env python3
"""Static accessibility / Hebrew-RTL checks for a saved HTML page.

Stdlib only, no network. Designed to drop into ui_tests/ later: import
``check_html`` and feed it ``page.content()`` from Playwright, or run it
against a saved fixture from the command line:

    python3 check_a11y.py fixtures/hub-index.html [--require-live-summary]

Exit code 1 when any error-severity issue is found (warnings alone pass).
This is a floor, not a substitute for a screen-reader / real-phone pass:
it cannot judge contrast of rendered pixels, focus order, or tap feel.
"""
from __future__ import annotations

import argparse
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

HEBREW = re.compile(r"[֐-׿]")
GENERIC_LINK = {"click here", "here", "link", "more", "read more"}
VOID = {"meta", "link", "img", "br", "hr", "input", "source", "wbr", "col"}


class Issue:
    def __init__(self, severity: str, code: str, detail: str):
        self.severity, self.code, self.detail = severity, code, detail

    def __str__(self) -> str:
        return f"{self.severity.upper()} {self.code}: {self.detail}"


class _Parser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.issues: list[Issue] = []
        self.stack: list[tuple[str, dict]] = []  # (tag, attrs)
        self.ids: dict[str, int] = {}
        self.headings: list[int] = []
        self.viewport: str | None = None
        self.html_attrs: dict | None = None
        self._named: list[dict] = []  # open a/button collecting text
        self.labelledby: list[str] = []
        self.live_summary_ok = False
        self.chip_live_itself = False
        self.has_skip_link = False

    # -- helpers ---------------------------------------------------------
    def _err(self, code: str, detail: str) -> None:
        self.issues.append(Issue("error", code, detail))

    def _warn(self, code: str, detail: str) -> None:
        self.issues.append(Issue("warn", code, detail))

    def _effective(self, key: str) -> str | None:
        for _tag, attrs in reversed(self.stack):
            if attrs.get(key):
                return attrs[key].strip().lower()
        return None

    # -- parsing ---------------------------------------------------------
    def handle_starttag(self, tag: str, attrs_list: list) -> None:
        attrs = {k: (v or "") for k, v in attrs_list}
        line = self.getpos()[0]
        if tag == "html":
            self.html_attrs = attrs
            if not attrs.get("lang", "").strip():
                self._err("html-lang", "<html> has no lang attribute")
            if attrs.get("dir", "").strip().lower() not in {"ltr", "rtl", "auto"}:
                self._warn("html-dir", "<html> has no dir attribute (defaults to ltr; "
                                       "state it so an RTL page cannot silently inherit ltr)")
        if tag == "meta" and attrs.get("name", "").lower() == "viewport":
            self.viewport = attrs.get("content", "")
        if attrs.get("id"):
            self.ids[attrs["id"]] = self.ids.get(attrs["id"], 0) + 1
            if self.ids[attrs["id"]] == 2:
                self._err("duplicate-id", f'id "{attrs["id"]}" used more than once (line {line})')
        if re.fullmatch(r"h[1-6]", tag):
            self.headings.append(int(tag[1]))
        if "aria-label" in attrs and not attrs["aria-label"].strip():
            self._err("aria-label-empty", f"<{tag}> line {line} has an empty aria-label")
        if attrs.get("aria-labelledby"):
            self.labelledby += attrs["aria-labelledby"].split()
        # The summary chip contains links and is rewritten on every
        # refresh, so it must not be the live region itself: the pattern
        # is a separate text-only announcer (#chip-live role="status")
        # whose text changes only when the summary actually changes.
        is_live = (attrs.get("aria-live", "").lower() in {"polite", "assertive"}
                   or attrs.get("role", "").lower() in {"status", "alert"})
        if attrs.get("id") == "chip-live" and is_live:
            self.live_summary_ok = True
        if attrs.get("id") == "chip-up" and is_live:
            self.chip_live_itself = True
        if tag == "img" and "alt" not in attrs:
            self._err("img-alt", f"<img> line {line} has no alt attribute "
                                 "(use alt=\"\" only for purely decorative images)")
        if tag == "iframe" and not attrs.get("title", "").strip():
            self._err("iframe-title", f"<iframe> line {line} has no title")
        if tag == "input" and attrs.get("type", "text").lower() not in {
            "hidden", "submit", "button", "reset", "image",
        } and not (attrs.get("aria-label", "").strip() or attrs.get("aria-labelledby")):
            self._warn("input-label", f"<input> line {line} has no aria-label/labelledby "
                                      "(a wrapping or for= <label> also satisfies this; check manually)")
        if tag in {"a", "button"}:
            self._named.append({"tag": tag, "attrs": attrs, "text": "", "line": line})
            if tag == "a" and attrs.get("href", "").startswith("#") and \
                    "skip" in attrs.get("class", "").lower():
                self.has_skip_link = True
        if tag not in VOID:
            self.stack.append((tag, attrs))

    def handle_endtag(self, tag: str) -> None:
        if tag in {"a", "button"} and self._named and self._named[-1]["tag"] == tag:
            item = self._named.pop()
            self._check_named(item)
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break

    def _check_named(self, item: dict) -> None:
        attrs, text = item["attrs"], " ".join(item["text"].split())
        name = attrs.get("aria-label", "").strip() or text
        if not name:
            self._err("accessible-name", f"<{item['tag']}> line {item['line']} has no "
                                         "accessible name (no text, no aria-label)")
        elif item["tag"] == "a" and name.lower() in GENERIC_LINK:
            self._warn("link-text", f'link line {item["line"]} text "{name}" does not '
                                    "say where it goes")
        if item["tag"] == "a" and attrs.get("target", "").lower() == "_blank" and \
                not re.search(r"new (tab|window)", name, re.I):
            self._warn("target-blank", f'link line {item["line"]} ("{name[:40]}") opens a '
                                       "new tab without saying so in its accessible name")

    def handle_data(self, data: str) -> None:
        if {t for t, _ in self.stack} & {"script", "style"}:
            return
        if self._named:
            self._named[-1]["text"] += data
        if HEBREW.search(data):
            lang = self._effective("lang")
            if not (lang and (lang == "he" or lang.startswith("he-") or lang == "iw")):
                self._err("hebrew-lang", f'Hebrew text "{data.strip()[:40]}" is not inside '
                                         f'lang="he" (effective lang={lang!r}); screen readers '
                                         "will pronounce it with the page language")
            tags = {t for t, _ in self.stack}
            if self._effective("dir") != "rtl" and "bdi" not in tags:
                self._warn("hebrew-bidi", f'Hebrew text "{data.strip()[:40]}" has no dir="rtl" '
                                          "ancestor and no <bdi> isolation; numbers/punctuation "
                                          "around it may reorder")


def check_html(html: str, require_live_summary: bool = False) -> list[Issue]:
    p = _Parser()
    p.feed(html)
    p.close()
    for item in p._named:  # unclosed a/button still gets checked
        p._check_named(item)
    if p.html_attrs is None:
        p._err("html-lang", "no <html> element found")
    if p.viewport is None:
        p._err("viewport", "no <meta name=\"viewport\"> (phone layout will be desktop-scaled)")
    else:
        if "width=device-width" not in p.viewport.replace(" ", ""):
            p._warn("viewport", f'viewport "{p.viewport}" lacks width=device-width')
        if re.search(r"user-scalable\s*=\s*(no|0)", p.viewport) or \
                (m := re.search(r"maximum-scale\s*=\s*([\d.]+)", p.viewport)) and float(m.group(1)) < 2:
            p._err("viewport-zoom", "viewport disables pinch zoom (user-scalable/maximum-scale)")
    if p.headings.count(1) != 1:
        p._err("h1-count", f"expected exactly one <h1>, found {p.headings.count(1)}")
    for prev, cur in zip(p.headings, p.headings[1:]):
        if cur > prev + 1:
            p._warn("heading-order", f"heading level jumps h{prev} -> h{cur}")
    for ref in p.labelledby:
        if ref not in p.ids:
            p._err("aria-labelledby", f'aria-labelledby references missing id "{ref}"')
    if not p.has_skip_link:
        p._warn("skip-link", "no skip link (a.skip / class containing 'skip' to a fragment)")
    if require_live_summary and not p.live_summary_ok:
        if p.chip_live_itself:
            p._warn("live-summary", "#chip-up is itself the live region, but it "
                                    "contains links and is rewritten every refresh; "
                                    "mirror a stable text summary into a separate "
                                    "#chip-live role=\"status\" announcer instead")
        else:
            p._warn("live-summary", "no live status announcer (#chip-live "
                                    "role=\"status\"); status changes are never "
                                    "announced to screen-reader users")
    return p.issues


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--require-live-summary", action="store_true",
                    help="also require the hub #chip-up summary to be a live region")
    args = ap.parse_args(argv)
    failed = False
    for path in args.files:
        issues = check_html(path.read_text(encoding="utf-8", errors="replace"),
                            require_live_summary=args.require_live_summary)
        print(f"== {path}")
        for issue in issues:
            print(" ", issue)
        errors = sum(i.severity == "error" for i in issues)
        print(f"  {errors} error(s), {len(issues) - errors} warning(s)")
        failed = failed or errors > 0
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
