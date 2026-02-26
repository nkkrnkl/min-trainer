import pytest
import pandas as pd
import numpy as np
from transformers import AutoTokenizer


@pytest.fixture
def sample_categories():
    return ['alt.atheism', 'comp.graphics', 'sci.space']


@pytest.fixture
def sample_train_df():
    return pd.DataFrame({
        'text': [
            'This is about religion and belief systems',
            'Graphics rendering with OpenGL shaders',
            'NASA launches new space telescope mission',
            'Atheism and philosophical arguments discussed',
            'Computer graphics and 3D modeling techniques',
            'Space exploration and Mars rover updates',
        ],
        'labels': [0, 1, 2, 0, 1, 2]
    })


class MockTokenizer:
    """A fast, offline mock of an HF Tokenizer for testing dataset mapping."""
    def __init__(self, model_max_length=512):
        self.model_max_length = model_max_length

    def __call__(self, text, truncation=True, **kwargs):
        # Handle single strings or lists of strings
        if isinstance(text, str):
            texts = [text]
        else:
            texts = text
            
        # Mock tokenization by just splitting on spaces
        # and optionally truncating to model_max_length
        input_ids = []
        attention_mask = []
        
        for t in texts:
            tokens = [101] + [abs(hash(w)) % 30000 for w in t.split()] + [102]
            if truncation and len(tokens) > self.model_max_length:
                tokens = tokens[:self.model_max_length]
                tokens[-1] = 102 # ensure ends with sep token
                
            input_ids.append(tokens)
            attention_mask.append([1] * len(tokens))
            
        # The map function expects dict of lists when batched=True
        return {"input_ids": input_ids, "attention_mask": attention_mask}


@pytest.fixture
def tokenizer():
    return MockTokenizer()
