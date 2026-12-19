"""
Интерфейс RAQ для квантования и обучения.
"""

from rtwq import RTWQModel as RAQModel, train_rtwq as train_raq

__all__ = ["RAQModel", "train_raq"]
