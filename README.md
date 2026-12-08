# Nepali Hate Speech Detection using PyTorch RNN

A simple text classification project demonstrating how to implement a Recurrent Neural Network (RNN) in PyTorch for multi-class text classification.

The model classifies Nepali text into four categories:

- Toxic
- Offensive
- Neutral
- Hate

## Implementation Overview

The project demonstrates a basic RNN-based text classification pipeline:

1. **Text Preprocessing:** Lowercasing, censored word normalization using a custom lexicon, punctuation removal, and whitespace cleaning.
2. **Tokenization:** Splitting sentences into individual words.
3. **Vocabulary Building:** Creating a word-to-index mapping using the training data, with `<PAD>` and `<UNK>` tokens.
4. **Encoding:** Converting text into numerical sequences using vocabulary indices.
5. **Padding:** Using `pad_sequence` to handle variable-length sequences within batches.
6. **Embedding:** Mapping token IDs into dense vector representations using `nn.Embedding`.
7. **Sequence Processing:** Using `nn.RNN` with `pack_padded_sequence` to efficiently process variable-length sequences without processing padding tokens.
8. **Classification:** Passing the final hidden state through fully connected layers to generate class predictions.
9. **Training:** Training the model using the Adam optimizer and CrossEntropyLoss.

## Model Architecture

The model consists of an embedding layer, a vanilla RNN, and two fully connected layers.

```text
Input Text
|
v
Tokenization & Encoding
|
v
Embedding Layer (16 dimensions)
|
v
Packed Sequence
|
v
RNN (Hidden Size: 32)
|
v
Final Hidden State
|
v
Fully Connected Layer (32 -> 16)
|
v
Fully Connected Layer (16 -> 4)
|
v
Class Prediction
```

## Training Configuration

| Hyperparameter | Value |
|---|---:|
| Embedding Dimension | 16 |
| Hidden Size | 32 |
| Number of Classes | 4 |
| Batch Size | 16 |
| Learning Rate | 0.01 |
| Optimizer | Adam |
| Loss Function | CrossEntropyLoss |
| Epochs | 10 |

## Results

The model was trained for 10 epochs.

| Metric | Result |
|---|---:|
| Final Training Accuracy | 96.25% |
| Best Validation Accuracy | 76.67% |
| Test Accuracy | 75% |

The model achieves 75% accuracy on the held-out test dataset.

The difference between training and validation performance suggests that the model experiences overfitting.

## Limitations

- Vanilla RNNs have difficulty capturing long-term dependencies in longer sequences.
- The model uses randomly initialized embeddings rather than pretrained word embeddings.
- The relatively small dataset may affect the model's generalization ability.
- Spelling variations, slang, and code-mixed Nepali text can affect predictions.
- The model shows signs of overfitting.
- No extensive hyperparameter tuning or model optimization has been performed.
- Accuracy alone does not provide a complete picture of classification performance.

## Future Improvements

- Experiment with LSTM and GRU architectures.
- Use pretrained word embeddings.
- Implement bidirectional RNNs.
- Apply dropout and weight decay to reduce overfitting.
- Experiment with learning rate scheduling and early stopping.
- Evaluate using precision, recall, F1-score, and a confusion matrix.
- Explore transformer-based architectures for Nepali text classification.

## Purpose

This project is primarily an educational implementation demonstrating the fundamentals of building, training, and evaluating an RNN-based text classification model using PyTorch.

It provides a general introduction to handling text data, building vocabularies, processing variable-length sequences, implementing RNN architectures, and performing multi-class classification in PyTorch.