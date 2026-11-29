import unittest
from unittest.mock import patch
import app as server
from anonymizer import make_spans, verify_model, LocalModelError

class PrivacyTests(unittest.TestCase):
    def test_exact_spans_and_unicode(self):
        text = '🌿 Анна работает в «Маяке». Анна, 32 года, Москва. +7 (999) 123-45-67'
        spans = make_spans(text, [{'text':'Анна','type':'PERSON'}, {'text':'Маяке','type':'ORG'}, {'text':'несуществующее','type':'PERSON'}])
        self.assertEqual(len(spans), 4)
        self.assertEqual(spans[0]['start'], 3)
        self.assertEqual(spans[0]['replacement'], spans[2]['replacement'])
        source = text.encode('utf-16-le')
        for span in spans:
            self.assertEqual(source[span['start']*2:span['end']*2].decode('utf-16-le'),span['text'])
        self.assertFalse(any(s['text'] in ('32','Москва') for s in spans))

    def test_declined_name_found_without_model_suggestion(self):
        spans = make_spans('Встреча с Анной Петровой. Мы говорили о переживаниях Анны.', [
            {'text': 'Анна Петрова', 'type': 'PERSON'}])
        self.assertEqual([s['text'] for s in spans], ['Анной', 'Петровой', 'Анны'])

    def test_quoted_work_and_study_names(self):
        spans = make_spans('Работает в компании «Маяк», учится в университете «Горизонт».', [])
        self.assertEqual([s['text'] for s in spans], ['Маяк', 'Горизонт'])
        self.assertTrue(all(s['type'] == 'ORG' for s in spans))

    def test_phone_takes_priority_over_model(self):
        spans = make_spans('+7 (999) 123-45-67', [{'text': '+7 (999) 123-45-67', 'type': 'PERSON'}])
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0]['type'], 'PHONE')

    def test_boundaries_and_overlap(self):
        spans = make_spans('Анна Петрова и Аннабель', [{'text':'Анна','type':'PERSON'}, {'text':'Анна Петрова','type':'PERSON'}])
        self.assertEqual([s['text'] for s in spans], ['Анна Петрова'])

    def test_cloud_and_missing_tensors_rejected(self):
        for metadata in ({'remote_host':'example','tensors':[{}]}, {}, {'tensors':[]}):
            with patch('anonymizer.api',return_value=metadata):
                with self.assertRaises(LocalModelError):verify_model()

    def test_source_never_sent_to_unverified_model(self):
        from anonymizer import detect
        with patch('anonymizer.api',return_value={'remote_model':'cloud'}) as api:
            with self.assertRaises(LocalModelError):detect('СЕКРЕТ')
            self.assertEqual(api.call_count,1)
            self.assertNotIn('СЕКРЕТ',str(api.call_args))

    def test_truncated_response_retries_both_halves(self):
        from anonymizer import detect
        text = 'Анна. ' + 'Рефлексия о встрече. ' * 30 + 'Мария.'
        def reply(path, payload=None, **kwargs):
            if path == '/api/show':
                return {'tensors': [{}]}
            part = payload['messages'][-1]['content']
            if part == text:
                return {'done_reason': 'length', 'message': {'content': '{'}}
            import json
            entities = [{'text': name, 'type': 'PERSON'} for name in ('Анна', 'Мария') if name in part]
            return {'message': {'content': json.dumps({'entities': entities})}}
        with patch('anonymizer.api', side_effect=reply) as api:
            spans = detect(text)
        self.assertEqual([s['text'] for s in spans], ['Анна', 'Мария'])
        self.assertEqual(api.call_count, 4)

    def test_chunking_preserves_source_and_repeated_offsets(self):
        from anonymizer import detect, split_text
        text = '🌿 Анна. ' + 'Размышление. ' * 200 + 'Анна.'
        self.assertEqual(''.join(split_text(text)), text)
        with patch('anonymizer.verify_model'), patch('anonymizer.api', return_value={'message': {'content': '{"entities":[{"text":"Анна","type":"PERSON"}]}'}}) as api:
            spans = detect(text)
        self.assertGreater(api.call_count, 1)
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0]['replacement'], spans[1]['replacement'])
        self.assertEqual(spans[-1]['start'], len(text[:-5].encode('utf-16-le')) // 2)

    def test_persistent_truncation_does_not_return_partial_success(self):
        from anonymizer import detect
        with patch('anonymizer.verify_model'), patch('anonymizer.api', return_value={'done_reason': 'length'}):
            with self.assertRaises(LocalModelError):
                detect('Рефлексия. ' * 60)

    def test_origin_token_and_host(self):
        client=server.app.test_client()
        url='http://127.0.0.1:5055'
        self.assertEqual(client.post('/api/detect',base_url=url,json={'text':'Анна'}).status_code,403)
        headers={'Origin':url,'X-Local-Token':server.TOKEN}
        with patch('app.detect',return_value=[]):
            self.assertEqual(client.post('/api/detect',base_url=url,headers=headers,json={'text':'Анна'}).status_code,200)
        self.assertEqual(client.get('/',base_url='http://evil.example:5055').status_code,403)
        response=client.get('/',base_url=url)
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.headers['Cache-Control'],'no-store')
        self.assertIn("connect-src 'self'",response.headers['Content-Security-Policy'])
        self.assertEqual(client.post('/api/detect',base_url=url,headers=headers,json={'text':'a'*6001}).status_code,400)

if __name__ == '__main__':unittest.main()
