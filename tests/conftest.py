import torch


def pytest_sessionstart(session):
    # Keep tiny, serial correctness checks independent of machine thread count.
    torch.set_num_threads(1)
