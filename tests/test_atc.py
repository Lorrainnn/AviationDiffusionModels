import unittest
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from DataLoaders.atc import Transcript, TranscriptIndex
from DataLoaders.ADSBdataset import TrajectoryDataset
from models.atc_dit import ATCTrajectoryDiT, FrozenBertConditioner
from models.cfm import euler_sample


class TinyTokenizer:
    def __call__(self, texts, **kwargs):
        rows = [[1] + [ord(c) % 31 + 2 for c in text][-14:] for text in texts]
        ids = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
        return {"input_ids": ids, "attention_mask": ids.ne(0).long()}


class TinyBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.embedding = nn.Embedding(40, 12)
        self.dropout = nn.Dropout(0.9)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.dropout(self.embedding(input_ids)))


class ATCTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.conditioner = FrozenBertConditioner(bert=TinyBert(), tokenizer=TinyTokenizer())
        self.model = ATCTrajectoryDiT(conditioner=self.conditioner, obs_len=2, fut_len=2,
                                      n_layers=1, dropout=0)
        # Real checkpoints have learned AdaLN weights; zero-init would hide text effects.
        nn.init.normal_(self.model.blocks[0].adaLN[-1].weight, std=0.02)
        self.obs = torch.randn(1, 2, 6)
        self.x = torch.randn(1, 2, 6)
        self.t = torch.tensor([0.5])
        self.trel = torch.arange(4).float()[None]
        self.past = Transcript("abc", "climb", 8, 9)

    def velocity(self, index, cutoff=10):
        self.model.eval()
        return self.model.predict_velocity(self.obs, self.x, self.t, self.trel,
                                           index, ["abc"], [cutoff])

    def test_cutoff_latency_identity_and_boundary(self):
        rows = [self.past, Transcript("abc", "late transcription", 7, 11),
                Transcript("abc", "boundary", 9, 10),
                Transcript("abc", "future", 12, 13),
                Transcript("other", "turn", 3, 4)]
        index = TranscriptIndex(rows)
        self.assertEqual(index.context("abc", 10), "climb")
        self.assertIn("late transcription", index.context("abc", 12))
        self.assertEqual(index.context("abc", 8), "")
        self.assertEqual(index.context("missing", 20), "")
        with self.assertRaises(ValueError):
            Transcript("abc", "bad", 10, 9)
        with self.assertRaises(ValueError):
            index.context("abc", float("nan"))

    def test_future_text_cannot_change_earlier_velocity(self):
        baseline = TranscriptIndex([self.past])
        future = TranscriptIndex([self.past, Transcript("abc", "descend now", 11, 12)])
        torch.testing.assert_close(self.velocity(baseline), self.velocity(future), rtol=0, atol=0)
        self.assertFalse(torch.equal(self.velocity(baseline, 13), self.velocity(future, 13)))
        # A later forecast must not mutate/cached-contaminate the earlier context.
        torch.testing.assert_close(self.velocity(baseline), self.velocity(future), rtol=0, atol=0)

    def test_frozen_encoder_and_trainable_projection(self):
        self.model.train()
        self.assertFalse(self.conditioner.bert.training)
        first = self.conditioner(["climb"])
        torch.testing.assert_close(first, self.conditioner(["climb"]), rtol=0, atol=0)
        self.velocity(TranscriptIndex([self.past])).square().mean().backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad
                            for p in self.conditioner.bert.parameters()))
        self.assertGreater(self.conditioner.projection.weight.grad.abs().sum().item(), 0)
        torch.testing.assert_close(self.conditioner([""]), torch.zeros(1, 256))

    def test_sampling_keeps_context_fixed_and_orders_samples(self):
        # Use the production 43-step dimensions required by the existing Euler sampler.
        self.model = ATCTrajectoryDiT(conditioner=self.conditioner, n_layers=1, dropout=0)
        nn.init.normal_(self.model.blocks[0].adaLN[-1].weight, std=0.02)
        obs = torch.randn(2, 43, 6)
        trel = torch.zeros(2, 86)
        def sample(rows):
            self.model.eval()
            context = self.model.prepare_context(TranscriptIndex(rows), ["abc", "other"], [10, 10])
            torch.manual_seed(23)
            return euler_sample(self.model, obs, trel, n_samples=2, n_steps=2,
                                device="cpu", text_condition=context)
        a = sample([self.past])
        b = sample([self.past, Transcript("abc", "future", 11, 12)])
        self.assertEqual(a.shape, (2, 2, 43, 6))
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_future_adsb_timestamps_do_not_affect_context(self):
        stats = dict(feature_mean=np.zeros(6), feature_std=np.ones(6),
                     t_rel_mean=0, t_rel_std=1)
        def item(ts):
            return TrajectoryDataset(np.zeros((1, 4, 6)), np.array([ts]), [0], stats,
                                     obs_len=2, aircraft_ids=["abc"], causal_timestamps=True)[0]
        a, b = item([7, 10, 13, 16]), item([7, 10, 1000, 9000])
        self.assertEqual(a["cutoff"], 10)
        torch.testing.assert_close(a["t_rel"], b["t_rel"], rtol=0, atol=0)

    def test_real_bert_freezing_and_backward(self):
        from transformers import BertConfig, BertModel
        bert = BertModel(BertConfig(vocab_size=40, hidden_size=16, num_hidden_layers=1,
                                    num_attention_heads=2, intermediate_size=32))
        encoder = FrozenBertConditioner(bert=bert, tokenizer=TinyTokenizer()).train()
        result = encoder(["climb", ""])
        self.assertEqual(result.shape, (2, 256))
        result.sum().backward()
        self.assertTrue(all(p.grad is None for p in bert.parameters()))
        self.assertIsNotNone(encoder.projection.weight.grad)
        self.assertFalse(bert.training)

    def test_safe_forecast_api_future_invariance(self):
        model = ATCTrajectoryDiT(conditioner=self.conditioner, n_layers=1, dropout=0)
        nn.init.normal_(model.blocks[0].adaLN[-1].weight, std=0.02)
        obs = torch.randn(1, 43, 6)
        timestamps = torch.arange(43)[None].double() + 100
        stats = dict(t_rel_mean=0, t_rel_std=1)
        past = Transcript("abc", "climb", 130, 135)
        def predict(rows):
            torch.manual_seed(22)
            return model.sample(obs, timestamps, stats, TranscriptIndex(rows), ["abc"],
                                n_samples=2, n_steps=2)
        torch.testing.assert_close(predict([past]), predict([
            past, Transcript("abc", "turn now", 144, 145)]), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
