import signal
import unittest

from process_docs import chunk_text, strip_html


def words(count):
    return [f"word{i}" for i in range(count)]


class ChunkTextTest(unittest.TestCase):
    def test_chunks_overlap_and_lose_no_words(self):
        source = words(700)
        chunks = [c.split() for c in chunk_text(" ".join(source))]
        self.assertEqual([len(c) for c in chunks], [300, 300, 200])
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous[-50:], current[:50])
        self.assertEqual(chunks[0] + chunks[1][50:] + chunks[2][50:], source)

    def test_exactly_one_chunk_of_words_gives_one_chunk(self):
        self.assertEqual(len(chunk_text(" ".join(words(300)))), 1)

    def test_empty_text_gives_no_chunks(self):
        self.assertEqual(chunk_text("   "), [])

    def test_overlap_not_smaller_than_chunk_size_is_rejected(self):
        def timed_out(*_):
            raise TimeoutError("chunk_text did not return")

        previous = signal.signal(signal.SIGALRM, timed_out)
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        try:
            with self.assertRaises(ValueError):
                chunk_text(" ".join(words(20)), chunk_size=5, overlap=5)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


class StripHtmlTest(unittest.TestCase):
    def test_tags_are_removed_and_whitespace_collapsed(self):
        self.assertEqual(strip_html("<html><body><p>Net</p>\n\n<p>sales</p></body></html>"), "Net sales")

    def test_empty_input(self):
        self.assertEqual(strip_html(""), "")

    def test_curly_apostrophes_survive(self):
        cleaned = strip_html("<html><body>Apple’s net sales</body></html>")
        self.assertIn(cleaned, ("Apple's net sales", "Apple’s net sales"))


if __name__ == "__main__":
    unittest.main()
