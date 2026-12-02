"""BERT -> trainable 256D projection -> AdaLN; optional encoder fine-tuning."""
import torch
from torch import nn
from models.dit import TrajectoryDiT


class FrozenBertConditioner(nn.Module):
    def __init__(self, model_name="bert-base-uncased", *, bert=None, tokenizer=None,
                 fine_tune=False, max_length=128):
        super().__init__()
        if bert is None or tokenizer is None:
            from transformers import BertModel, BertTokenizerFast
            bert = BertModel.from_pretrained(model_name)
            tokenizer = BertTokenizerFast.from_pretrained(model_name)
        self.fine_tune = fine_tune
        self.max_length = max_length
        self.bert = bert.requires_grad_(fine_tune)
        if not fine_tune:
            self.bert.eval()
        self.tokenizer = tokenizer
        # Keep the most recent eligible instructions when history exceeds BERT's limit.
        self.tokenizer.truncation_side = "left"
        self.projection = nn.Linear(bert.config.hidden_size, 256)

    def train(self, mode=True):
        super().train(mode)
        if not self.fine_tune:
            self.bert.eval()
        return self

    def forward(self, texts):
        device = self.projection.weight.device
        encoded = self.tokenizer(list(texts), padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt")
        encoded = {k: v.to(device) for k, v in encoded.items()}
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.fine_tune):
            hidden = self.bert(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        projected = self.projection(pooled)
        present = torch.tensor([bool(text.strip()) for text in texts], device=device)
        return projected * present[:, None]  # no ATC => exactly zero, including bias


class ATCTrajectoryDiT(TrajectoryDiT):
    def __init__(self, *, bert_model="bert-base-uncased", conditioner=None,
                 fine_tune_bert=False, max_text_length=128, **kwargs):
        if kwargs.get("d_model", 256) != 256:
            raise ValueError("ATC AdaLN fusion requires d_model=256")
        super().__init__(**kwargs)
        self.text_encoder = conditioner if conditioner is not None else FrozenBertConditioner(
            bert_model, fine_tune=fine_tune_bert, max_length=max_text_length)

    def prepare_context(self, transcript_index, aircraft_ids, cutoffs):
        """Rebuild independently for EVERY forecast cutoff, including sliding windows."""
        if len(aircraft_ids) != len(cutoffs):
            raise ValueError("One aircraft identity and cutoff required per sample")
        texts = [transcript_index.context(aircraft, float(cutoff))
                 for aircraft, cutoff in zip(aircraft_ids, cutoffs)]
        return self.text_encoder(texts)

    def predict_velocity(self, obs, x_t, t, t_rel, transcript_index, aircraft_ids, cutoffs):
        context = self.prepare_context(transcript_index, aircraft_ids, cutoffs)
        return self(obs, x_t, t, t_rel, text_condition=context)

    @torch.no_grad()
    def sample(self, obs, observed_timestamps, stats, transcript_index, aircraft_ids,
               n_samples=20, n_steps=20):
        """Forecast from observed data only; never refresh ATC inside a rollout."""
        from models.cfm import euler_sample
        self.eval()
        ts = torch.as_tensor(observed_timestamps, dtype=torch.float64, device=obs.device)
        if ts.shape != obs.shape[:2] or ts.shape[1] < 2:
            raise ValueError("Supply one absolute timestamp per observed trajectory point")
        gaps = ts.diff(dim=1)
        if not torch.isfinite(ts).all() or not (gaps > 0).all():
            raise ValueError("Observed timestamps must be finite and strictly increasing")
        cutoffs = ts[:, -1]
        # Match numpy.median used in the dataset, including even-length histories.
        cadence = torch.quantile(gaps, 0.5, dim=1)
        future_ts = cutoffs[:, None] + cadence[:, None] * torch.arange(
            1, self.fut_len + 1, device=obs.device)
        relative = torch.cat([ts, future_ts], dim=1) - ts[:, :1]
        t_rel = ((relative - stats["t_rel_mean"]) / (stats["t_rel_std"] + 1e-8)).float()
        context = self.prepare_context(transcript_index, aircraft_ids, cutoffs)
        return euler_sample(self, obs, t_rel, n_samples=n_samples, n_steps=n_steps,
                            device=obs.device, text_condition=context)
