"""harnet10 encoder and projection heads (needs third_party/ssl-wearables)."""

import pytest
import torch

import encoders as E

pytestmark = pytest.mark.skipif(
    not (E.SSL_DIR / "sslearning" / "models" / "accNet.py").exists(),
    reason="third_party/ssl-wearables not present",
)


def test_output_shape_and_size():
    model = E.load_harnet10(seed=0).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 300))
    assert out.shape == (2, E.FEATURE_DIM)
    assert E.n_parameters(model) == E.N_ENCODER_PARAMS


def test_wrong_input_shape_is_refused():
    model = E.load_harnet10(seed=0)
    with pytest.raises(ValueError):
        model(torch.randn(2, 300, 3))


def test_seed_fixes_initialisation_and_leaves_global_state():
    torch.manual_seed(123)
    before = torch.rand(1)
    torch.manual_seed(123)
    a = E.load_harnet10(seed=7)
    after = torch.rand(1)
    b = E.load_harnet10(seed=7)
    c = E.load_harnet10(seed=8)
    assert torch.equal(before, after)
    for (_, pa), (_, pb), (_, pc) in zip(a.named_parameters(), b.named_parameters(), c.named_parameters()):
        assert torch.equal(pa, pb)
    assert not all(torch.equal(pa, pc) for pa, pc in zip(a.parameters(), c.parameters()))


@pytest.mark.skipif(not E.PRETRAINED_CHECKPOINT.exists(), reason="checkpoint absent")
def test_pretrained_weights_load_completely():
    random = E.load_harnet10(seed=0)
    pretrained = E.load_harnet10(pretrained=True, seed=0)
    state = E.load_pretrained_state()
    assert set(state) == {k for k in pretrained.state_dict()}
    first = "feature_extractor.layer1.0.weight"
    assert torch.equal(pretrained.state_dict()[first], state[first])
    assert not torch.equal(random.state_dict()[first], state[first])


@pytest.mark.skipif(not E.PRETRAINED_CHECKPOINT.exists(), reason="checkpoint absent")
def test_checkpoint_with_other_hash_is_refused():
    with pytest.raises(ValueError):
        E.load_pretrained_state(expected_sha256="0" * 64)


def test_heads_give_unit_vectors_in_shared_space():
    s, t = E.sensor_head(), E.text_head()
    zs = s(torch.randn(5, E.FEATURE_DIM))
    zt = t(torch.randn(5, E.TEXT_DIM))
    assert zs.shape == zt.shape == (5, E.SHARED_DIM)
    assert torch.allclose(zs.norm(dim=-1), torch.ones(5), atol=1e-5)
    assert torch.allclose(zt.norm(dim=-1), torch.ones(5), atol=1e-5)


def test_two_training_steps_lower_a_loss_on_cpu():
    torch.manual_seed(0)
    model, head = E.load_harnet10(seed=0), E.sensor_head()
    opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()), lr=1e-3)
    x = torch.randn(8, 3, 300)
    target = torch.nn.functional.normalize(torch.randn(8, E.SHARED_DIM), dim=-1)
    losses = []
    for _ in range(3):
        loss = 1 - (head(model(x)) * target).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]
