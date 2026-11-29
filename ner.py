"""CPU inference with model weights bundled in the installed Natasha package."""
from functools import lru_cache
from threading import Lock

from natasha import Doc, NewsEmbedding, NewsNERTagger, Segmenter

_LOCK = Lock()


@lru_cache(maxsize=1)
def pipeline():
    # These constructors read package-local files, not remote model repositories.
    return Segmenter(), NewsNERTagger(NewsEmbedding())


def extract_ner(text):
    # Serialize access to the shared inference pipeline. Documents remain local
    # to each request; no text or detection results are cached by this module.
    with _LOCK:
        segmenter, tagger = pipeline()
        doc = Doc(text)
        doc.segment(segmenter)
        doc.tag_ner(tagger)
        return [{'text': span.text, 'type': 'PERSON' if span.type == 'PER' else 'ORG'}
                for span in doc.spans if span.type in ('PER', 'ORG')]
