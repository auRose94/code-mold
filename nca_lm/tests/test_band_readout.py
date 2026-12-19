"""A readout per band: depth chooses the policy through its own readout."""

import pytest
import torch

from nca_lm.model_2d_attn import NCA2DAttn_LM, bands_from_config
from nca_lm.model_2d_attn_jev import NCA2DAttnJev_LM
from train import grow_bands

SHAPE = dict(vocab_size=32, d_model=8, hidden=16, grid_width=4)


def _model(**kw):
    torch.manual_seed(0)
    return NCA2DAttn_LM(n_steps=8, **SHAPE, **kw)


def test_without_bands_one_readout_reads_every_depth():
    m = _model()
    assert m.band_depths == () and not hasattr(m, "w_band")
    assert bands_from_config({"multi_depth": "8,16"}) == ()


def test_each_band_is_read_through_its_own_readout():
    m = _model(band_depths=[16, 8])
    assert m.band_depths == (8, 16)
    assert tuple(m.w_band.shape) == (2, 32, 8)
    x = torch.randint(0, 32, (2, 12))
    with torch.no_grad():
        shallow, deep = m(x, steps=8).clone(), m(x, steps=16).clone()
        # the shared readout is not consulted
        m.w_out.normal_()
        assert torch.equal(m(x, steps=8), shallow)
        assert torch.equal(m(x, steps=16), deep)
        # and one band's readout is its own
        m.w_band[0].normal_()
        eight = m(x, steps=8)
        assert not torch.equal(eight, shallow) and torch.equal(m(x, steps=16), deep)
        # a depth between two bands goes to the nearer one
        between = m(x, steps=13).clone()
        m.w_band[1].normal_()
        assert not torch.equal(m(x, steps=13), between)
        assert torch.equal(m(x, steps=8), eight)


def test_generation_reads_the_band_it_settled_to():
    m = _model(band_depths=[8, 16])
    x = torch.randint(0, 32, (1, 6))
    for depth in (8, 16):
        out = m.generate(x, max_new_tokens=6, temperature=0.0, steps=depth)
        ids = x
        for k in range(6):
            nxt = m(ids, steps=depth)[0, -1].argmax().reshape(1, 1)
            assert out[0, 6 + k] == nxt[0, 0]
            ids = torch.cat([ids, nxt], dim=1)


def test_a_readout_per_band_needs_two_bands():
    with pytest.raises(ValueError):
        _model(band_depths=[8])


def test_the_headed_field_reads_bands_too():
    torch.manual_seed(0)
    headed = NCA2DAttnJev_LM(n_steps=8, **SHAPE, band_depths=[8, 16])
    x = torch.randint(0, 32, (1, 8))
    logits, _ = headed.forward_states(x, steps=16)
    assert torch.equal(logits, headed(x, steps=16))
    with torch.no_grad():
        before = logits.clone()
        headed.w_band[0].normal_()
    assert torch.equal(headed(x, steps=16), before)


def test_a_checkpoint_config_names_its_bands():
    assert bands_from_config({"band_readout": True, "multi_depth": "8,16,32"}) == (8, 16, 32)
    assert bands_from_config({"band_readout": False, "multi_depth": "8,16,32"}) == ()
    assert bands_from_config({"multi_depth": "8,16,32"}) == ()


def test_a_banded_checkpoint_round_trips(tmp_path):
    import generate
    import tsweep
    m = _model(band_depths=[8, 16])
    cfg = {"arch": "field2d-attn", "d_model": 8, "hidden": 16, "grid_width": 4,
           "steps": 8, "seed": 0, "band_readout": True, "multi_depth": "8,16",
           "vocab": 32}
    path = str(tmp_path / "banded.pt")
    torch.save({"config": cfg, "vocab_size": 32, "state_dict": m.state_dict()}, path)
    from nca_lm.data import train_tokenizer
    tokenizer = str(tmp_path / "tok.json")
    train_tokenizer("some text to tokenise", vocab_size=280, path=tokenizer)
    model, _ = generate.load_model(path, device="cpu", tokenizer_path=tokenizer)
    assert model.band_depths == (8, 16)
    swept = tsweep.build_model("field2d-attn", cfg | {"vocab": 32}, 16)
    assert swept.band_depths == (8, 16)
    x = torch.randint(0, 32, (1, 8))
    with torch.no_grad():
        assert torch.equal(model(x, steps=16), swept(x, steps=16))
        assert torch.equal(model(x, steps=16), m(x, steps=16))


def test_a_fine_tune_onto_bands_begins_where_the_shared_readout_ended():
    one, three = _model(), _model(band_depths=[8, 16, 32]).eval()
    one.eval()
    three.load_state_dict(grow_bands(one.state_dict(), three.band_depths))
    x = torch.randint(0, 32, (2, 12))
    with torch.no_grad():
        for depth in (8, 16, 32):
            assert torch.allclose(three(x, steps=depth), one(x, steps=depth))


def test_a_fine_tune_onto_deeper_bands_begins_at_the_nearest_readout():
    three = _model(band_depths=[8, 16, 32])
    five = _model(band_depths=[8, 16, 32, 64, 128])
    taught = three.w_band.detach().clone()
    with torch.no_grad():
        taught[2] += 1.0  # what the deepest taught band learned
    grown = grow_bands({**three.state_dict(), "w_band": taught},
                       five.band_depths, three.band_depths)
    five.load_state_dict(grown)
    assert torch.equal(grown["w_band"][:3], taught)
    # both new bands start from the band nearest them, the deepest taught
    assert torch.equal(grown["w_band"][3], taught[2])
    assert torch.equal(grown["w_band"][4], taught[2])
    # the rest of the checkpoint is passed on untouched
    assert all(torch.equal(grown[k], v) for k, v in three.state_dict().items()
               if k != "w_band")


def test_bands_that_match_are_left_alone_and_dropping_them_is_refused():
    state = _model().state_dict()
    assert grow_bands(state, ()) is state
    three = _model(band_depths=[8, 16, 32]).state_dict()
    assert grow_bands(three, (8, 16, 32), (8, 16, 32)) is three
    with pytest.raises(SystemExit, match="band-readout"):
        grow_bands(three, (), (8, 16, 32))
    with pytest.raises(SystemExit, match="names bands"):
        grow_bands(three, (8, 16, 32, 64), (8, 16))
