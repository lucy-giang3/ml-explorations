# ML Explorations

A collection of machine learning experiments I built to explore different techniques, concepts, and real world applications. Each project documents the problem, data, modeling choices, evaluation, and limitations. The collection covers classical machine learning, natural language processing, neural networks, and language model fine-tuning.

## Projects

| Project | What I explored | Demo |
| --- | --- | --- |
| [English–Korean Translation](english_korean_translation/README.md) | Fine-tuned Qwen3-4B with QLoRA on parallel text, evaluated translations with BLEU and chrF, and built an Electron interface backed by a local Python service. | [Electron demo and setup](english_korean_translation/demo/README.md) |
| [Computer Vision Classifier](computer_vision_classifier/README.md) | Fine-tuned MobileNetV3 Small to recognize rock, paper, and scissors from webcam frames and built a local browser game around the classifier. | [Web game setup](computer_vision_classifier/README.md#run-the-game) |
| [Subtitle Plugin](subtitle-plugin/README.md) | Transcribed video speech with faster-whisper, translated SRT dialogue with Gemini, and built a Chromium extension for synchronized subtitle overlays. | [Browser extension setup](subtitle-plugin/README.md#load-the-extension) |
| [Reddit Sarcasm Detection](reddit_sarcasm_detection/README.md) | Compared TF-IDF logistic regression with fine-tuned BERT, including experiments on parent-comment context, inference latency, and error patterns. | — |
| [Amazon Review Sentiment Analysis](reviews_sentiment_analysis/README.md) | Compared classical text classifiers using cross-validation and held-out evaluation, inspected influential phrases and errors, and exported a reusable sentiment pipeline. | [Streamlit app](reviews_sentiment_analysis/app.py) |
| [Spam Email Classification](spam_email_classification/README.md) | Combined email text and metadata in a tuned logistic regression pipeline, then examined feature coefficients and precision and recall at different thresholds. | [Streamlit app](spam_email_classification/spam_demo.py) |
| [Neural Memory Summarization](summarization/README.md) | Implemented a multi-hop key-value memory network in PyTorch to rank source chunks for extractive summarization, with training, ROUGE evaluation, and inference scripts. | — |
| [Heart Disease Prediction](heart_disease_prediction/README.md) | Compared logistic regression and random forest on a small multi-site dataset, tuned the selected pipeline, and reviewed missing data and held-out performance. Intended for education. | — |
| [Letter Recognition](alphabet_letter_recognition/README.md) | Compared a random forest, RBF support vector classifier, and multilayer perceptron on 26 uppercase letters using engineered image descriptors. Analyzed class-level errors. | — |

## Getting started

Open a project README for its dataset source, dependencies, setup commands, results, and limitations. Projects use separate environments and may require dataset or model downloads. The translation demo also requires the adapter linked in its project README.

## About

I use these projects to practice the full experiment workflow, from preparing data and selecting models to evaluating errors and building small interfaces. The results reflect the datasets and settings described in each project.


