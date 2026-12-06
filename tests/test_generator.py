"""Generation contract checks; no network, model or API key required."""
import unittest
from dataclasses import dataclass
from tempfile import TemporaryDirectory
from pathlib import Path
from src.generator import answer, Answer, NO_GUIDANCE, LLMError
from src.validator import validate
from src.orchestrator import Orchestrator


@dataclass
class Chunk:
    chunk_id: str = 'faq::p1::c0'
    doc_id: str = 'faq'
    title: str = 'Parivahan FAQ'
    section: str = 'Renewal'
    text: str = 'Apply online. The fee is 200 rupees.'
    score: float = 0.9


class Client:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = 0

    def chat(self, messages, max_new_tokens):
        self.calls += 1
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        return reply


class GeneratorTests(unittest.TestCase):
    def test_empty(self):
        client = Client()
        self.assertFalse(answer('fee?', [], client).grounded)
        self.assertEqual(client.calls, 0)

    def test_object_and_dict_chunks(self):
        for chunk in (Chunk(), vars(Chunk())):
            result = validate(answer('fee?', [chunk], Client('The fee is 200 rupees. [S1]')), [chunk])
            self.assertTrue(result.grounded)
            self.assertEqual(result.cited_ids, ['faq::p1::c0'])
            self.assertIn('[faq::p1::c0]', result.text)

    def test_retry(self):
        client = Client('Apply online. [S9]', 'Apply online. [S1]')
        self.assertTrue(answer('apply?', [Chunk()], client).grounded)
        self.assertEqual(client.calls, 2)

    def test_invalid_output_declines(self):
        for output in ('Apply online.', 'Apply online. [S9]'):
            result = answer('apply?', [Chunk()], Client(output, output))
            self.assertFalse(result.grounded)
            self.assertEqual(result.text, NO_GUIDANCE)

    def test_backend_failure(self):
        self.assertFalse(answer('fee?', [Chunk()], Client(LLMError('offline'))).grounded)

    def test_unsupported_number(self):
        self.assertFalse(answer('fee?', [Chunk()], Client('The fee is 999 rupees. [S1]')).grounded)

    def test_refusal(self):
        self.assertFalse(answer('fee?', [Chunk()], Client(NO_GUIDANCE)).grounded)

    def test_validator_rejects_unknown_marker(self):
        self.assertFalse(validate(Answer('Apply [unknown]', ['faq::p1::c0'], True), [Chunk()]).grounded)

    def test_orchestrator_integration(self):
        with TemporaryDirectory() as tmp:
            orch = Orchestrator(
                retrieve=lambda *args, **kwargs: [Chunk()],
                generate=lambda question, chunks: answer(question, chunks, Client('Apply online. [S1]')),
                validate=validate, log_path=Path(tmp) / 'turns.jsonl')
            reply = orch.handle('test', 'How do I renew my driving licence?')
            self.assertEqual(reply.action, 'answer')
            self.assertEqual(reply.sources, ['faq::p1::c0'])


if __name__ == '__main__':
    unittest.main()
