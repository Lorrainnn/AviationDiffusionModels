"""Point-in-time ATC context. All timestamps are UTC Unix seconds."""
from bisect import bisect_left
from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class Transcript:
    icao24: str
    text: str
    end_time: float
    available_at: float

    def __post_init__(self):
        if not self.icao24 or not isinstance(self.text, str):
            raise ValueError("Transcripts require an aircraft identity and text")
        if not all(math.isfinite(t) for t in (self.end_time, self.available_at)):
            raise ValueError("Transcript timestamps must be finite UTC Unix seconds")
        if self.available_at < self.end_time:
            raise ValueError("available_at cannot precede utterance end_time")


class TranscriptIndex:
    def __init__(self, records, lookback_seconds=None):
        self.lookback_seconds = lookback_seconds
        self.records = {}
        for record in records:
            self.records.setdefault(record.icao24, []).append(record)
        self.times = {}
        for aircraft, rows in self.records.items():
            rows.sort(key=lambda r: (r.available_at, r.end_time, r.text))
            self.times[aircraft] = [r.available_at for r in rows]

    @classmethod
    def from_jsonl(cls, path, lookback_seconds=None):
        with open(path, encoding="utf-8") as stream:
            return cls((Transcript(**json.loads(line)) for line in stream if line.strip()),
                       lookback_seconds=lookback_seconds)

    def context(self, icao24, cutoff):
        if not math.isfinite(cutoff):
            raise ValueError("cutoff must be a finite UTC Unix timestamp")
        rows = self.records.get(icao24, [])
        stop = bisect_left(self.times.get(icao24, []), cutoff)
        # Filter BEFORE tokenization/BERT: a padding/attention mask afterwards is unsafe.
        eligible = sorted((r for r in rows[:stop] if r.end_time < cutoff and
                           (self.lookback_seconds is None or r.end_time >= cutoff-self.lookback_seconds)),
                          key=lambda r: (r.end_time, r.available_at, r.text))
        return " [SEP] ".join(r.text for r in eligible)
