import pytest
import pandas as pd
import numpy as np
from mintrainer._utils import (
    get_id2label_and_label2id,
    dataframe_to_tokenized_dataset,
    compute_metrics,
)


# ──────────────────────────────────────────────
# Test 1: get_id2label_and_label2id
# ──────────────────────────────────────────────

class TestGetId2LabelAndLabel2Id:
    def test_basic_mapping(self, sample_categories):
        id2label, label2id = get_id2label_and_label2id(sample_categories)

        assert id2label == {0: 'alt.atheism', 1: 'comp.graphics', 2: 'sci.space'}
        assert label2id == {'alt.atheism': 0, 'comp.graphics': 1, 'sci.space': 2}

    def test_mappings_are_invertible(self, sample_categories):
        id2label, label2id = get_id2label_and_label2id(sample_categories)

        # Every id maps to a label that maps back to the same id
        for id_, label in id2label.items():
            assert label2id[label] == id_

    def test_single_category(self):
        id2label, label2id = get_id2label_and_label2id(['only_one'])

        assert id2label == {0: 'only_one'}
        assert label2id == {'only_one': 0}

    def test_empty_list(self):
        id2label, label2id = get_id2label_and_label2id([])

        assert id2label == {}
        assert label2id == {}

    def test_preserves_order(self):
        categories = ['z_last', 'a_first', 'm_middle']
        id2label, _ = get_id2label_and_label2id(categories)

        assert id2label[0] == 'z_last'
        assert id2label[1] == 'a_first'
        assert id2label[2] == 'm_middle'


# ──────────────────────────────────────────────
# Test 2: dataframe_to_tokenized_dataset — input validation
# ──────────────────────────────────────────────

class TestDataframeToTokenizedDatasetValidation:
    def test_rejects_wrong_columns(self, tokenizer):
        bad_df = pd.DataFrame({'text': ['hello'], 'label': [0]})  # 'label' not 'labels'

        with pytest.raises(ValueError, match="must have exactly two columns"):
            dataframe_to_tokenized_dataset(bad_df, tokenizer)

    def test_rejects_extra_columns(self, tokenizer):
        bad_df = pd.DataFrame({'text': ['hello'], 'labels': [0], 'extra': [1]})

        with pytest.raises(ValueError, match="must have exactly two columns"):
            dataframe_to_tokenized_dataset(bad_df, tokenizer)

    def test_rejects_single_column(self, tokenizer):
        bad_df = pd.DataFrame({'text': ['hello']})

        with pytest.raises(ValueError, match="must have exactly two columns"):
            dataframe_to_tokenized_dataset(bad_df, tokenizer)


# ──────────────────────────────────────────────
# Test 3: dataframe_to_tokenized_dataset — output shape
# ──────────────────────────────────────────────

class TestDataframeToTokenizedDatasetOutput:
    def test_correct_num_rows(self, sample_train_df, tokenizer):
        dataset = dataframe_to_tokenized_dataset(sample_train_df, tokenizer)

        assert len(dataset) == len(sample_train_df)

    def test_has_expected_columns(self, sample_train_df, tokenizer):
        dataset = dataframe_to_tokenized_dataset(sample_train_df, tokenizer)
        columns = set(dataset.column_names)

        assert 'input_ids' in columns
        assert 'attention_mask' in columns
        assert 'labels' in columns

    def test_text_column_removed(self, sample_train_df, tokenizer):
        dataset = dataframe_to_tokenized_dataset(sample_train_df, tokenizer)

        assert 'text' not in dataset.column_names

    def test_labels_preserved(self, sample_train_df, tokenizer):
        dataset = dataframe_to_tokenized_dataset(sample_train_df, tokenizer)

        assert list(dataset['labels']) == list(sample_train_df['labels'])

    def test_works_with_small_dataset(self, tokenizer):
        """Verify batch_size=1000 doesn't break when dataset has fewer than 1000 rows."""
        small_df = pd.DataFrame({'text': ['hello world'], 'labels': [0]})
        dataset = dataframe_to_tokenized_dataset(small_df, tokenizer)

        assert len(dataset) == 1
        assert 'input_ids' in dataset.column_names

    def test_truncation(self, tokenizer):
        """Verify long text is truncated to model_max_length."""
        long_string = "word " * 1000  # 1000 words
        df = pd.DataFrame({'text': [long_string], 'labels': [1]})
        
        dataset = dataframe_to_tokenized_dataset(df, tokenizer)
        
        # MockTokenizer splits by spaces, so 1000 words = 1000 tokens + CLS + SEP = 1002
        # It should truncate to tokenizer.model_max_length (default 512)
        assert len(dataset[0]['input_ids']) == tokenizer.model_max_length
        assert dataset[0]['input_ids'][-1] == 102  # ends with SEP token


# ──────────────────────────────────────────────
# Test 4: compute_metrics
# ──────────────────────────────────────────────

class TestComputeMetrics:
    def test_perfect_predictions(self):
        """When predictions exactly match labels, all metrics should be 1.0."""
        logits = np.array([
            [10.0, 0.0, 0.0],  # predicts class 0
            [0.0, 10.0, 0.0],  # predicts class 1
            [0.0, 0.0, 10.0],  # predicts class 2
        ])
        labels = np.array([0, 1, 2])

        result = compute_metrics((logits, labels))

        assert result['accuracy'] == 1.0
        assert result['f1'] == 1.0
        assert result['precision'] == 1.0
        assert result['recall'] == 1.0

    def test_all_wrong_predictions(self):
        """When all predictions are wrong, accuracy should be 0.0."""
        logits = np.array([
            [0.0, 10.0, 0.0],  # predicts class 1, actual 0
            [0.0, 0.0, 10.0],  # predicts class 2, actual 1
            [10.0, 0.0, 0.0],  # predicts class 0, actual 2
        ])
        labels = np.array([0, 1, 2])

        result = compute_metrics((logits, labels))

        assert result['accuracy'] == 0.0

    def test_partial_predictions(self):
        """When some predictions are correct, accuracy should be between 0 and 1."""
        logits = np.array([
            [10.0, 0.0],  # predicts class 0 ✓
            [10.0, 0.0],  # predicts class 0 ✗ (actual 1)
        ])
        labels = np.array([0, 1])

        result = compute_metrics((logits, labels))

        assert result['accuracy'] == 0.5

    def test_returns_all_expected_keys(self):
        logits = np.array([[10.0, 0.0], [0.0, 10.0]])
        labels = np.array([0, 1])

        result = compute_metrics((logits, labels))

        assert set(result.keys()) == {'f1', 'accuracy', 'precision', 'recall'}

    def test_metrics_are_floats(self):
        logits = np.array([[10.0, 0.0], [0.0, 10.0]])
        labels = np.array([0, 1])

        result = compute_metrics((logits, labels))

        for key, value in result.items():
            assert isinstance(value, float), f"{key} should be a float, got {type(value)}"

    def test_eval_prediction_tuple(self):
        """Mimic the exact EvalPrediction namedtuple shape passed by Trainer."""
        from collections import namedtuple
        EvalPrediction = namedtuple('EvalPrediction', ['predictions', 'label_ids'])
        
        logits = np.array([[10.0, 0.0], [10.0, 0.0]])
        labels = np.array([0, 1])
        eval_pred = EvalPrediction(predictions=logits, label_ids=labels)
        
        result = compute_metrics(eval_pred)
        
        assert result['accuracy'] == 0.5
        # With zero_division=0 added to compute_metrics, precision for the 
        # missing class 1 will be 0 without warnings.
        assert 'precision' in result
