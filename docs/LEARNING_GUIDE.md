# Learning guide: how this project works (simple English)

## 1. The problem
We read a Korean movie review and decide: is it **positive** or **negative**?
This is *binary text classification*. Companies use the same idea for product reviews,
app-store comments, customer-support tickets and social media monitoring.

## 2. The data: NSMC
- 200,000 Naver movie reviews, each labelled 0 (negative) or 1 (positive).
- 150,000 train / 50,000 test, about 50/50 balanced, so **accuracy is a fair metric**.
- We clean it: drop empty reviews, remove duplicate reviews from train, collapse spaces.
- We keep "ㅋㅋ", "ㅠㅠ", "!!" because they carry emotion.
- We split 10% of train into a **validation set**. We choose settings on validation and
  look at the test set only at the end. Using test data for decisions = data leakage.

## 3. Model A: TF-IDF + Logistic Regression (the baseline)
**Why build a baseline?** It tells you if the complex model is really worth it.
Recruiters love seeing this because it shows engineering judgment.

- **TF-IDF** turns text into numbers. Each feature is a small piece of text
  (here: 1–4 character chunks and 1–2 word chunks). The value is high when the piece is
  frequent in this review but rare in all reviews.
- **Why characters for Korean?** Korean words are made of a stem + endings
  (재밌 + 었 + 어요). Character chunks catch "재밌" in every form without a morphological analyser.
- **Logistic Regression** learns one weight per feature. Positive weight → pushes towards
  "positive". Output = sigmoid(sum of weights) = probability.
- Look at `src/ksent/baseline.py`: `FeatureUnion` joins char and word features, `Pipeline`
  keeps vectoriser + classifier together so the same preprocessing is used in training and in the API.

## 4. Model B: Transformer (BERT-style)
1. **Tokenizer**: we train a WordPiece tokenizer (16k vocabulary) on training reviews.
   Frequent words stay whole ("좋았어요"), rarer ones are split into sub-words. Real output
   of our tokenizer: "감동스러웠습니다" → ["감동", "##스러", "##웠습니다"], "꿀잼이었음" → ["꿀잼", "##이었음"].
   ("##" means "this piece continues the previous one".)
2. **Embeddings**: each token id becomes a 256-number vector, plus a position vector.
3. **Self-attention** (4 layers, 4 heads): every token looks at every other token and decides
   which ones matter. This is how "안 재밌다" (not fun) can be understood differently from "재밌다".
4. **[CLS] token**: a special first token whose final vector summarises the sentence.
   A small linear layer maps it to 2 scores → softmax → probabilities.
5. **Training loop** (`train_transformer.py`): forward pass → cross-entropy loss →
   `loss.backward()` computes gradients → AdamW updates weights. We use
   **warm-up + cosine learning-rate schedule** and **gradient clipping** for stable training,
   and we keep the epoch with the best validation F1 (a simple form of early stopping).

**Pretrained vs from scratch.** Our transformer starts from random weights and only learns
from 130k reviews. A pretrained model like KcELECTRA has already read millions of Korean
sentences, so it starts out "knowing Korean". That is why fine-tuning usually wins.
See `FINETUNE_PRETRAINED.md`.

## 5. Evaluation metrics
- **Accuracy**: % correct.
- **Precision**: of reviews we called positive, how many really were?
- **Recall**: of the truly positive reviews, how many did we find?
- **F1**: balance of precision and recall.
- **ROC-AUC**: how well the probability ranks positives above negatives (1.0 = perfect, 0.5 = random).
- **Confusion matrix**: table of [true neg, false pos], [false neg, true pos].
- **Latency**: how long one prediction takes. Matters in production.

## 6. Serving: FastAPI + Docker
- `api.py` loads the model **once** at start-up (lifespan), not on every request.
- **Pydantic** validates input: empty text or >1000 characters → HTTP 422.
- If the model crashes → clean HTTP 500 with no stack trace leaked to the user.
- `create_app(model)` is an **app factory**: tests inject a fake model, so API tests run in
  milliseconds without real weights. This is *dependency injection*.
- **Docker** packages Python + libraries + model into one image that runs the same everywhere.
  We run as a non-root user and add a health check.

## 7. Testing and CI
- `tests/test_data.py`: cleaning and splitting.
- `tests/test_models.py`: trains both models on a tiny dataset end-to-end (smoke test).
- `tests/test_api.py`: endpoints, validation errors, failure handling.
- GitHub Actions runs lint (ruff) + tests on every push.

## 8. Ideas to improve
1. Fine-tune KcELECTRA on a free Colab GPU (biggest expected gain).
2. Ensemble: average baseline and transformer probabilities (see `reports/comparison.json`).
3. Calibrate probabilities so "0.9" really means 90% confidence.
4. Export the model to ONNX for faster CPU inference.
5. Track experiments with MLflow (learning rate, epochs, metrics).
6. Handle neutral reviews (3-class) or aspect-based sentiment (acting vs story).
