# Interview questions and practice exercises

Try to answer each one out loud in under 2 minutes, using this project as your example.

## Project and design
1. Walk me through this project end to end. What was the hardest decision?
2. Why did you build a TF-IDF baseline before the transformer? What did it tell you?
3. Your from-scratch transformer (85.4%) lost to the TF-IDF baseline (87.0%). Why, and what would you do next?
4. Why character n-grams for Korean instead of word tokens? What is the trade-off?
5. How did you prevent data leakage? (Hint: tokenizer trained on train only; test set used only at the end.)
6. Why keep a separate validation set if you already have a test set?

## Transformers and deep learning
7. Explain self-attention to a non-engineer. Then explain the Q, K, V matrices.
8. What does the [CLS] token do in BERT classification?
9. What is WordPiece? Why sub-words instead of whole words?
10. Why use learning-rate warm-up? Why AdamW instead of Adam?
11. What does gradient clipping protect against?
12. Pretraining vs fine-tuning vs training from scratch: when would you choose each?
13. ELECTRA vs BERT: how is ELECTRA's pretraining different (replaced-token detection)?

## Evaluation
14. Accuracy is fine on NSMC. When would accuracy be misleading?
15. Precision vs recall: for flagging angry customer messages, which matters more?
16. What does ROC-AUC measure that accuracy does not?
17. The ensemble beat the baseline by 0.18% on 50k examples, but McNemar p = 0.08. What does that mean? How else would you check?
18. What kinds of reviews do both models get wrong (see `reports/error_analysis.md`)? How would you fix them?

## Engineering and MLOps
19. Why load the model in the FastAPI lifespan instead of inside the endpoint?
20. How did you test the API without loading a real model?
21. How would you serve 1,000 requests per second? (batching, multiple workers, ONNX, GPU, autoscaling)
22. How do you version models and data? Where would MLflow fit?
23. Your model's accuracy drops in production after 6 months. What happened and how do you detect it? (data drift)
24. Why not commit model weights to git?

## Practical exercises
1. **Ensemble**: add `MODEL_KIND=ensemble` that averages both models' probabilities. Add a test.
2. **Fine-tune**: follow `FINETUNE_PRETRAINED.md` on Colab and put your real result in the README.
3. **MLflow**: log params and metrics in `train_transformer.py` with `mlflow.log_params` / `mlflow.log_metrics`.
4. **Explainability**: for the baseline, print the 20 features with the largest positive and negative weights.
5. **Calibration**: plot a reliability diagram and try `CalibratedClassifierCV`.
6. **ONNX**: export the transformer with `torch.onnx.export` and compare latency.
7. **Load test**: use `locust` or `hey` against the Docker container and report requests/second.
