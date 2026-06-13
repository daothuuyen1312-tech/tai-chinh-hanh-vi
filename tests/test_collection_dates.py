from __future__ import annotations

import unittest

import pandas as pd

from src.collectors.collect_articles import html_to_text, parse_google_news
from src.preprocess.prepare_articles import infer_cafef_date, parse_published_at


class CollectionDateTests(unittest.TestCase):
    def test_parse_vietnamese_forum_date(self) -> None:
        values = pd.Series(["20/01/2016 luc 11:04 20/01/2016", "2026-06-10T14:33:00Z"])
        parsed = parse_published_at(values)
        self.assertEqual(str(parsed.iloc[0].date()), "2016-01-20")
        self.assertEqual(str(parsed.iloc[1].date()), "2026-06-10")

    def test_google_news_rejects_rows_outside_2016_2026(self) -> None:
        xml = b"""<?xml version="1.0"?><rss><channel>
        <item><title>HSG in range - Example</title><link>https://example.com/1</link>
        <description>Hoa Sen Group reports results</description>
        <pubDate>Fri, 10 Jun 2022 10:00:00 GMT</pubDate><source>Example</source></item>
        <item><title>HSG too old - Example</title><link>https://example.com/2</link>
        <description>Hoa Sen Group archive</description>
        <pubDate>Fri, 10 Jun 2015 10:00:00 GMT</pubDate><source>Example</source></item>
        </channel></rss>"""
        rows = parse_google_news(xml, "HSG", "2026-06-13T00:00:00+00:00")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["published_at"][:10], "2022-06-10")

    def test_html_to_text(self) -> None:
        self.assertEqual(html_to_text("<p>Hoa <b>Sen</b></p>"), "Hoa Sen")

    def test_infer_cafef_date(self) -> None:
        self.assertEqual(
            infer_cafef_date("https://cafef.vn/example-188251223113014313.chn"),
            "20251223",
        )
        self.assertEqual(
            infer_cafef_date("https://cafef.vn/example-2016090809310387.chn"),
            "20160908",
        )


if __name__ == "__main__":
    unittest.main()
