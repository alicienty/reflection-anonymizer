import socket
import unittest
from unittest.mock import patch

from anonymizer import detect, LocalModelError
from ner import extract_ner, pipeline


class NerTests(unittest.TestCase):
    def test_independent_model_finds_declensions_and_organizations(self):
        text = 'На встрече с Александром Ивановым обсудили работу в Сбербанке и учёбу в МГУ. Он живёт в Москве.'
        entities = extract_ner(text)
        self.assertIn({'text': 'Александром Ивановым', 'type': 'PERSON'}, entities)
        self.assertIn({'text': 'Сбербанке', 'type': 'ORG'}, entities)
        self.assertIn({'text': 'МГУ', 'type': 'ORG'}, entities)
        self.assertNotIn('Москве', [e['text'] for e in entities])

    def test_ner_survives_empty_llm(self):
        text = 'Клиент: Елена Кузнецова. Елена говорит о переживаниях Елены.'
        with patch('anonymizer.verify_model'), patch('anonymizer.extract_entities', return_value=[]):
            spans = detect(text)
        self.assertEqual([s['text'] for s in spans], ['Елена Кузнецова', 'Елена', 'Елены'])

    def test_no_network_even_on_cold_model_initialization(self):
        pipeline.cache_clear()
        with patch.object(socket.socket, 'connect', side_effect=AssertionError('Network forbidden')):
            entities = extract_ner('Ольга работает в МГУ.')
        self.assertTrue(any(e['text'] == 'Ольга' for e in entities))

    def test_family_roles_and_reflection_are_not_entities(self):
        self.assertEqual(extract_ner('Мама позвонила сыну. Клиентка почувствовала печаль и одиночество.'), [])

    def test_foreign_and_hyphenated_names(self):
        entities = extract_ner('Джон Смит позвонил Анне-Марии.')
        self.assertEqual([e['text'] for e in entities], ['Джон Смит', 'Анне-Марии'])

    def test_llm_and_ner_union_and_duplicate_removal(self):
        with patch('anonymizer.verify_model'), patch('anonymizer.extract_ner', return_value=[{'text':'Анна','type':'PERSON'}]), patch('anonymizer.extract_entities', return_value=[{'text':'Анна','type':'PERSON'}, {'text':'Вектор','type':'ORG'}]):
            spans = detect('Анна работает в Вектор.')
        self.assertEqual([s['text'] for s in spans], ['Анна', 'Вектор'])

    def test_failed_ner_never_returns_silent_llm_only_success(self):
        with patch('anonymizer.verify_model'), patch('anonymizer.extract_ner', side_effect=RuntimeError()), patch('anonymizer.extract_entities') as llm:
            with self.assertRaises(LocalModelError): detect('Анна')
            llm.assert_not_called()


if __name__ == '__main__': unittest.main()
