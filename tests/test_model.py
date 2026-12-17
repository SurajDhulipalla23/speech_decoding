import numpy as np
import pytest
import torch

from calib_bci.data.batching import collate, smooth
from calib_bci.models import Decoder, Streamer
from calib_bci.models.encoder import count


def make(tiny, encoder="transformer", window=7):
    store, _, cfg = tiny
    torch.manual_seed(0)
    mc = dict(cfg["model"], encoder=encoder)
    mc["transformer"] = dict(mc["transformer"], window=window)
    model = Decoder(mc)
    for s in store.sessions:
        model.add_session(store, s)
    return store, cfg["data"], model.eval()


@pytest.mark.parametrize("encoder", ["transformer", "gru"])
def test_output_ignores_the_future_and_padding(tiny, encoder):
    store, data, model = make(tiny, encoder)
    ts = sorted(next(iter(store.sessions.values())).trials, key=lambda t: t.n_bins)
    short = collate(store, [ts[0]], data)
    both = collate(store, [ts[0], ts[-1]], data)
    with torch.inference_mode():
        a, n = model(short)
        b, _ = model(both)
        torch.testing.assert_close(a[0, : n[0]], b[0, : n[0]], atol=1e-5, rtol=1e-4)
        cut = 20
        short.x[:, cut * model.stride :] += 100
        c, _ = model(short)
    torch.testing.assert_close(a[0, :cut], c[0, :cut], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("encoder", ["transformer", "gru"])
def test_streaming_matches_offline(tiny, encoder):
    store, data, model = make(tiny, encoder)
    session = next(iter(store.sessions.values()))
    t = max(session.trials, key=lambda t: t.n_bins)
    with torch.inference_mode():
        offline, n = model(collate(store, [t], data))
    s, x = Streamer(model, session.name, data["smooth_std"]), store.features(t)
    chunk = 2 * model.stride
    online = torch.cat([s.push(x[i : i + chunk]) for i in range(0, len(x) - chunk + 1, chunk)])
    assert len(online) > 10  # longer than the attention window
    torch.testing.assert_close(online, offline[0, : len(online)], atol=1e-4, rtol=1e-3)


def test_causal_smoothing_uses_past_only():
    x = np.zeros((20, 1), dtype=np.float32)
    x[10] = 1
    y = smooth(x, 2.0)
    assert (y[:10] == 0).all() and y[10:].sum() > 0.9
    sym = smooth(x, 2.0, causal=False)
    np.testing.assert_allclose(sym[9], sym[11])


def test_gru_is_size_matched(tiny):
    _, _, a = make(tiny, "transformer")
    _, _, b = make(tiny, "gru")
    assert abs(count(a.encoder) / count(b.encoder) - 1) < 0.35  # coarse at this tiny size


def test_lora_starts_as_identity_and_trains_only_itself(tiny):
    store, data, model = make(tiny)
    s = next(iter(store.sessions))
    copy = model.for_session(store, s, s).eval()
    batch = collate(store, store[s].trials[:2], data)
    before = copy(batch)[0]
    params = copy.add_lora(4, 8)
    torch.testing.assert_close(before, copy(batch)[0])
    assert len(params) == 2 * 4 * len(copy.encoder.blocks)


def test_sessions_of_one_person_start_from_the_same_map(tiny):
    store, _, model = make(tiny)
    a, b, *_ = [s for s in store.sessions if s.startswith("syn1")]
    torch.testing.assert_close(model.adapter(a).weight, model.adapter(b).weight)
