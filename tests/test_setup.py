import torch

def test_autograd_works():
    x = torch.tensor(2.0, requires_grad=True)
    (x ** 2).backward()
    assert x.grad.item() == 4.0
